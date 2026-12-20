"""Perception pipeline (run from Perception/ with the host .venv; settings in configs/pipeline.yaml). One command for everything:

  .venv/bin/python -P scripts/pipeline.py run --set NAME [--out DIR] [--fits NAME,...]     # every stage below, one after the other

and one command per stage, to repeat a stage after a review:

  .venv/bin/python -P scripts/pipeline.py propose data/collection232/run16 [--out DIR]    # proposed selection of a hand-throw recording (SAM2, GPU lock)
  .venv/bin/python -P scripts/pipeline.py prepare --set NAME [--clips a,b]                 # rows, images, depth, SAM2 masks (GPU)
  .venv/bin/python -P scripts/pipeline.py correct --set NAME [--clips a,b]                 # the depth-colour gap measured, then the gap-corrected depth
  .venv/bin/python -P scripts/pipeline.py poses --set NAME [--clips a,b]                   # FoundationPose register, every row, both cameras (GPU container)
  .venv/bin/python -P scripts/pipeline.py analyse [--out DIR] [--sets a,b]                 # plausibility, velocities, symmetry, depth correction, pose report
  .venv/bin/python -P scripts/pipeline.py friction [--out DIR] [--analysis DIR] [--sets a,b] [--steps plan,fit,predict,report] [--fits NAME,...]

A clip set NAME is an entry of clip_sets in the config, or the name of a recording, collectionNNN_runN, which needs no entry: its selection is
<paths.selections>/NAME.json and its clips are in <paths.clips>/NAME (the default object, the butter box).

`run` of a set without a selection file proposes it first (`propose` of the recording the name says); then prepare, correct, poses, analyse and
friction of that set alone, into <paths.runs>/NAME/analysis and .../friction (or DIR/analysis, DIR/friction). It stops at the first stage that
fails. Every stage leaves something to look at before going on, and a stage can be repeated on its own after a change:

  propose   the selection JSON (its `exceptions` list first) and one image per throw in the folder next to it
  prepare   prepare/mask_check.jpg, prepare/depth_check.jpg in every clip folder
  correct   <set folder>/lag_NAME.json (the gap measured on this set) and prepare/stage_check_{view}.jpg, lag_check_{view}.jpg
  poses     poses/pose_check.jpg
  analyse   analysis/analysis_check.png in every clip folder, depth_correction.json and pose_quality_report.html
  friction  plan.json, the fits, fits/predictions.json, fits/series/ and friction_report.html

Results layout (paths in the config): the stage commands analyse and friction write into paths.analysis, paths.pose_report and paths.friction
unless --out says otherwise, so a run of them without --out REPLACES the stored outputs there. A selection file is never overwritten.

Every stage ends with a block of check lines (OK / WARNING, measured value, expectation, what to open; thresholds in the checks section of the
config). A WARNING never stops a stage and never changes a result.
"""
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the pipeline modules, also under python -P
from common import CFG, clip_file, object_of, path, print_checks, rel, write_json


def records_for(sets):
    from clips import all_clips
    return all_clips(sets.split(',') if sets else None)


def propose(recording, out=None):
    """The proposed selection of a recording: by default the selection file of the clip set named like the recording."""
    import propose as P
    source = str(recording).rsplit('data/', 1)[-1].strip('/')
    f = path(out) / f"{source.replace('/', '_')}_proposed.json" if out else path(CFG['paths']['selections']) / f"{source.replace('/', '_')}.json"
    print_checks('propose', P.propose_checks(P.propose(path(recording), f)))
    return f


def prepare(set_name, only=None):
    import clips
    from common import gpu_lock
    with gpu_lock():   # SAM2 runs on the GPU in this process
        clips.prepare(set_name, only)
    recs = [r for r in clips.clip_index(set_name) if (not only or r['clip'] in only) and clip_file(path(r['folder']), 'record').exists()]
    print_checks('prepare', [c for r in recs for c in clips.prepare_checks(r)])


def correct(set_name, only=None):
    import depth_lag
    from clips import clip_index
    notes = depth_lag.correct(set_name, only)
    print_checks('correct', [c for r in clip_index(set_name) if r['clip'] in notes for c in depth_lag.correct_checks(r)])


def poses(set_name, only=None):
    """Returns the exit code of the pose estimation (0 = every clip done)."""
    import poses as PO, depth_lag
    from clips import clip_index
    obj = object_of(set_name)
    dirs = [path(r['folder']) for r in clip_index(set_name) if not only or r['clip'] in only]
    rc = PO.estimate(dirs, obj['mesh'])
    for d in dirs:
        if all(clip_file(d, 'poses', v).exists() for v in CFG['poses']['views']):
            print('poses drawn in', rel(PO.pose_check(d)), flush=True)
        if clip_file(d, 'depth_lag').exists():   # the correction's check images now show the registered object too
            print('check images refreshed:', ', '.join(rel(f) for f in depth_lag.check_images(d)), flush=True)
    print_checks('poses', [c for d in dirs if all(clip_file(d, 'poses', v).exists() for v in CFG['poses']['views']) for c in PO.pose_checks(d, obj['mesh_extents_m'])])
    return rc


def analyse(sets, out, report_out):
    import series, reports
    clips_, dd, checks = series.analyse_all(records_for(sets))
    write_json(out / 'depth_correction.json', series.depth_record(dd, checks))
    print(f'ANALYSED {len(clips_)} clips; depth shifts (mm) {dict(sorted(dd["shifts_mm"].items()))}; summary in {rel(out / "depth_correction.json")}')
    for C in clips_:
        print('time series drawn in', rel(reports.analysis_plot(C, dd['shifts_mm'])), flush=True)
    report_out.mkdir(parents=True, exist_ok=True)
    reports.pose_report(clips_, dd, checks, report_out)
    print('pose report in', rel(report_out / 'pose_quality_report.html'), flush=True)
    print_checks('analyse', series.analyse_checks(clips_, dd, checks))


def friction(sets, out, analysis, steps, fits=None):
    """Returns 0, or the exit code of the predictions when they failed."""
    import friction as FR, series, reports
    rc = 0
    if 'plan' in steps:
        FR.plan(series.analyse_all(records_for(sets), write=False)[0], out)
    if 'fit' in steps:
        FR.run_fits(out, fits.split(',') if fits else FR.default_fits(out))
    if 'predict' in steps:
        rc = FR.in_simple(f'python scripts/friction.py predict {rel(out)}', CFG['friction']['fit_timeout_s'])
        if rc == 0:
            files = reports.prediction_series(out)
            print(f'PREDICTIONS in {rel(out / "fits" / "predictions.json")}; {len(files)} per-throw figures in {rel(out / "fits" / "series")}', flush=True)
        else:
            print(f'PREDICT failed in the SIMPLE container (exit {rc})', flush=True)
    if 'report' in steps and rc == 0:
        reports.friction_report(out, out, analysis)
        print('friction report in', rel(out / 'friction_report.html'), flush=True)
    if 'fit' in steps or 'predict' in steps:
        print_checks('friction', FR.fit_checks(out))
    return rc


def run(set_name, out=None, fits=None):
    """Every stage for one clip set, stopping at the first that fails."""
    from clips import clip_set
    cs = clip_set(set_name)
    out = path(out) if out else path(CFG['paths']['runs']) / set_name
    stage = lambda name: print(f'\n===== {name}: {set_name} =====', flush=True)
    if not path(cs['selection']).exists():
        m = re.fullmatch(r'(collection\d+)_(run\d+)', set_name)
        if not m or path(cs['selection']) != path(CFG['paths']['selections']) / f'{set_name}.json':
            raise SystemExit(f'run: {rel(path(cs["selection"]))} does not exist, and only the selection of a set named like its recording '
                             f'(collectionNNN_runN, in paths.selections) is proposed automatically')
        stage('propose')
        propose(path(CFG['paths']['data']) / m[1] / m[2])
    stage('prepare'); prepare(set_name)
    stage('correct'); correct(set_name)
    stage('poses')
    rc = poses(set_name)
    if rc:
        raise SystemExit(f'run: the pose stage ended with exit code {rc}; repeat `poses --set {set_name}` (it resumes), then `run` again')
    stage('analyse'); analyse(set_name, out / 'analysis', out / 'analysis')
    stage('friction')
    rc = friction(set_name, out / 'friction', out / 'analysis', ['plan', 'fit', 'predict', 'report'], fits)
    print(f'\nRUN of {set_name} finished{"" if rc == 0 else f" (predictions failed, exit {rc})"}: {rel(out)}', flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['run', 'propose', 'prepare', 'correct', 'poses', 'analyse', 'friction'])
    ap.add_argument('what', nargs='?', help='propose: recording folder')
    ap.add_argument('--set', help='run/prepare/correct/poses: clip set name')
    ap.add_argument('--sets', help='analyse/friction: comma list of clip sets (default: all of the config)')
    ap.add_argument('--clips', help='prepare/correct/poses: only these clips')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--analysis', type=Path, help='friction: the folder holding depth_correction.json (default paths.analysis)')
    ap.add_argument('--steps', default='plan,fit,predict,report', help='friction: plan, fit, predict (stop prediction, mid-slide test, per-throw figures), report')
    ap.add_argument('--fits', help='run/friction fit step: config names, a subset of the fits plan.json lists (the default: the EKI fits, friction.fit_optimizers; a CEM fit runs only when named, <fit>_cem)')
    a = ap.parse_args()
    P = CFG['paths']
    if a.stage in ('run', 'prepare', 'correct', 'poses') and not a.set:
        raise SystemExit(f'{a.stage}: name the clip set (--set NAME); clip sets in the config: {", ".join(CFG["clip_sets"])}')
    only = a.clips.split(',') if a.clips else None
    if a.stage == 'run':
        sys.exit(run(a.set, a.out, a.fits))
    elif a.stage == 'propose':
        if not a.what:
            raise SystemExit('propose: name the recording folder (for example data/collection232/run16)')
        propose(a.what, a.out)
    elif a.stage == 'prepare':
        prepare(a.set, only)
    elif a.stage == 'correct':
        correct(a.set, only)
    elif a.stage == 'poses':
        sys.exit(poses(a.set, only))
    elif a.stage == 'analyse':
        analyse(a.sets, path(a.out or P['analysis']), path(a.out or P['pose_report']))
    elif a.stage == 'friction':
        sys.exit(friction(a.sets, path(a.out or P['friction']), path(a.analysis or P['analysis']), a.steps.split(','), a.fits))


if __name__ == '__main__':
    main()
