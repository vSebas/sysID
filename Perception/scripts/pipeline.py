"""Perception pipeline, one command per stage (run from Perception/ with the host .venv; settings in configs/pipeline.yaml):

  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 [--out DIR]             # timing summary, review video, contact sheet
  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 --seed T [--out DIR]    # only the gridded frames at time T, to read a box prompt from
  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 --propose [--out DIR]   # proposed selection of a hand-throw recording (SAM2, GPU lock)
  .venv/bin/python -P scripts/pipeline.py prepare --set NAME [--clips a,b] [--mask-check] [--depth-check]   # rows, images, depth, SAM2 masks (GPU)
  .venv/bin/python -P scripts/pipeline.py lag --sets NAME [--out DIR]                       # the depth-colour gap per run and camera (prints depth_lag.values)
  .venv/bin/python -P scripts/pipeline.py correct --set NAME [--clips a,b]                  # gap-corrected depth prepare/depth_lag.npz + check images
  .venv/bin/python -P scripts/pipeline.py poses --set NAME [--clips a,b] [--pose-check]     # FoundationPose register, every row, both cameras (GPU container)
  .venv/bin/python -P scripts/pipeline.py analyse [--out DIR] [--sets a,b] [--plot]        # plausibility, velocities, symmetry, depth correction
  .venv/bin/python -P scripts/pipeline.py friction [--out DIR] [--sets a,b] [--steps plan,fit,predict] [--fits NAME,...]   # fits, stop prediction, mid-slide test; add trays for tray clips
  .venv/bin/python -P scripts/pipeline.py report pose [--out DIR] [--sets a,b]
  .venv/bin/python -P scripts/pipeline.py report friction [--friction DIR] [--analysis DIR] [--out DIR]
  .venv/bin/python -P scripts/pipeline.py report tray [--friction DIR] [--reference DIR] [--out DIR]   # tray clips: tray poses, slip onsets, free slides

Results layout (configs/pipeline.yaml paths): results/inputs (selections, capture settings), results/clips/<set>/<clip>, results/analysis,
results/friction, results/pose_report. --out defaults to those folders (overview: results/overview), so a run without --out REPLACES the stored
outputs there.

A clip set (configs/pipeline.yaml clip_sets) = a reviewed selection JSON + the folder of its clip folders (+ the object it films, default the
butter box); the capture settings of every recording are in paths.capture_settings. A clip folder (layout: common.CLIP_FILES) holds the record
input.json and one subfolder per stage: prepare/ (images, depth, SAM2 masks, the gap-corrected depth and the check images), poses/
(FoundationPose per camera), analysis/ (symmetry-resolved and depth-corrected series; tray clips also the tray floor planes). A tray clip (name
tray... robot-held, dust... held by hand) keeps its recorded depth and registers on it (common.TRAY_KEYS). `analyse` writes analysis/ and
DIR/depth_correction.json (DIR = paths.analysis); `friction` needs the series, report friction also reads depth_correction.json. Reports only read.

Every stage except report ends with a block of check lines (OK / WARNING, measured value, expectation, what to open; thresholds in the checks
section of the config). A WARNING never stops a stage and never changes a result.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the pipeline modules, also under python -P
from common import CFG, CLIP_FILES, VIEWS, clip_file, is_tray, object_of, path, print_checks, rel, write_json


def records_for(sets):
    from clips import all_clips
    return all_clips(sets.split(',') if sets else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['overview', 'prepare', 'lag', 'correct', 'poses', 'analyse', 'friction', 'report'])
    ap.add_argument('what', nargs='?', help='overview: recording folder; report: pose | friction | tray')
    ap.add_argument('--set', help='prepare/correct/poses: clip set name')
    ap.add_argument('--sets', help='analyse/lag/friction/report pose: comma list of clip sets (default: all)')
    ap.add_argument('--clips', help='prepare/correct/poses: only these clips')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--friction', type=Path, help='report friction / tray: the friction folder')
    ap.add_argument('--analysis', type=Path, help='report friction: the folder holding depth_correction.json (default paths.analysis)')
    ap.add_argument('--reference', type=Path, help='report tray: a stored friction folder (read only) whose tray and table fits are quoted for comparison')
    ap.add_argument('--steps', default='plan,fit,predict', help='friction: plan, trays (tray clips; not by default), fit, predict (stop prediction, mid-slide test, per-throw figures)')
    ap.add_argument('--fits', help='friction fit step: config names, a subset of the fits plan.json lists and the tray fits the current staged.json staged (the default: all of them; '
                                   'others are refused)')
    ap.add_argument('--mask-check', action='store_true', help=f'prepare: also draw the SAM2 masks over the frames ({CLIP_FILES["mask_check"]} in each clip folder)')
    ap.add_argument('--depth-check', action='store_true', help=f'prepare: also draw the depth under the masks as height above the table ({CLIP_FILES["depth_check"]})')
    ap.add_argument('--pose-check', action='store_true', help=f'poses: also draw the estimated box over the frames ({CLIP_FILES["pose_check"]} in each clip folder)')
    ap.add_argument('--seed', type=float, help='overview: write only the gridded frames of this step_start time, to read the box prompt from')
    ap.add_argument('--plot', action='store_true', help=f'analyse: also plot the time series before and after the analysis ({CLIP_FILES["analysis_check"]} in each clip folder)')
    ap.add_argument('--propose', action='store_true', help='overview: only the proposed selection of a hand-throw recording (DIR/<collection>_<run>_proposed.json, never overwritten)')
    a = ap.parse_args()
    P = CFG['paths']   # results layout: stages that write reports use the configured folders unless --out / --friction / --analysis say otherwise
    if a.out is None and a.stage in ('overview', 'analyse', 'lag', 'friction', 'report'):
        a.out = path(P['overview'] if a.stage == 'overview' else P['analysis'] if a.stage in ('analyse', 'lag') else
                     P['pose_report'] if (a.stage, a.what) == ('report', 'pose') else P['friction'])
    if a.friction is None and a.stage == 'report':
        a.friction = path(P['friction'])
    if a.analysis is None and a.stage == 'report':
        a.analysis = path(P['analysis'])
    if a.stage in ('prepare', 'correct', 'poses') and not a.set:
        raise SystemExit(f'{a.stage}: name the clip set (--set NAME); clip sets in the config: {", ".join(CFG["clip_sets"])}')
    only = a.clips.split(',') if a.clips else None
    if a.stage == 'overview' and a.propose:
        import propose
        print_checks('overview --propose', propose.propose_checks(propose.propose(path(a.what), a.out)))
    elif a.stage == 'overview':
        import clips
        print(clips.seed_frames(path(a.what), a.out, a.seed) if a.seed is not None else clips.overview(path(a.what), a.out))
        if a.seed is None:
            print_checks('overview', clips.overview_checks(path(a.what)))
    elif a.stage == 'prepare':
        import clips
        from common import gpu_lock
        with gpu_lock():   # SAM2 runs on the GPU in this process
            clips.prepare(a.set, only, a.mask_check, a.depth_check)
        recs = [r for r in clips.clip_index(a.set) if (not only or r['clip'] in only) and clip_file(path(r['folder']), 'record').exists()]
        print_checks('prepare', [c for r in recs for c in clips.prepare_checks(r)])
    elif a.stage == 'lag':
        import depth_lag
        if not a.sets:
            raise SystemExit('lag: name the clip sets to measure (--sets a,b)')
        depth_lag.measure(a.sets.split(','), a.out)
    elif a.stage == 'correct':
        import depth_lag
        from clips import clip_index
        notes = depth_lag.correct(a.set, only)
        print_checks('correct', [c for r in clip_index(a.set) if r['clip'] in notes for c in depth_lag.correct_checks(r)])
    elif a.stage == 'poses':
        import poses
        from clips import clip_index
        obj = object_of(a.set)
        dirs = [path(r['folder']) for r in clip_index(a.set) if not only or r['clip'] in only]
        rc = poses.estimate(dirs, obj['mesh'])
        for d in dirs:
            if a.pose_check:
                print('poses drawn in', rel(poses.pose_check(d)), flush=True)
            if not is_tray(d) and clip_file(d, 'depth_lag').exists():   # the correction's check images now show the registered object too
                import depth_lag
                print('check images refreshed:', ', '.join(rel(f) for f in depth_lag.check_images(d)), flush=True)
        print_checks('poses', [c for d in dirs if all(clip_file(d, 'poses', v).exists() for v in CFG['poses']['views']) for c in poses.pose_checks(d, obj['mesh_extents_m'])])
        sys.exit(rc)
    elif a.stage == 'analyse':
        import series
        clips_, dd, checks = series.analyse_all(records_for(a.sets))
        write_json(a.out / 'depth_correction.json', series.depth_record(dd, checks))
        print(f'ANALYSED {len(clips_)} clips; depth shifts (mm) {dict(sorted(dd["shifts_mm"].items()))}; summary in {rel(a.out / "depth_correction.json")}')
        if a.plot:
            import reports
            for C in clips_:
                print('time series drawn in', rel(reports.analysis_plot(C, series.clip_shifts(C, dd))), flush=True)
                if 'tray_planes' in C:
                    print('tray drawn in', rel(reports.tray_check(C)), flush=True)
        print_checks('analyse', series.analyse_checks(clips_, dd, checks))
    elif a.stage == 'friction':
        import friction, series
        out = path(a.out)
        steps = a.steps.split(',')
        if 'plan' in steps or 'trays' in steps:
            clips_ = series.analyse_all(records_for(a.sets), write=False)[0]
            if 'plan' in steps:
                friction.plan([C for C in clips_ if C['rec']['motion'] == 'hand throw'], out)
            if 'trays' in steps:
                friction.tray_stage([C for C in clips_ if C['rec']['motion'] != 'hand throw'], out)
                print_checks('friction trays', friction.tray_checks(out))
        if 'fit' in steps:
            friction.run_fits(out, a.fits.split(',') if a.fits else friction.fit_names(out))
        if 'predict' in steps:
            rc = friction.in_simple(f'python scripts/friction.py predict {rel(out)}', CFG['friction']['fit_timeout_s'])
            if rc == 0:
                import reports
                files = reports.prediction_series(out)
                print(f'PREDICTIONS in {rel(out / "fits" / "predictions.json")}; {len(files)} per-throw figures in {rel(out / "fits" / "series")}', flush=True)
            else:
                print(f'PREDICT failed in the SIMPLE container (exit {rc})', flush=True)
        if 'fit' in steps or 'predict' in steps:
            print_checks('friction', friction.fit_checks(out))
    elif a.stage == 'report':
        import reports, series
        a.out.mkdir(parents=True, exist_ok=True)
        if a.what == 'pose':
            reports.pose_report(*series.analyse_all(records_for(a.sets), write=False), a.out)
        elif a.what == 'friction':
            reports.friction_report(path(a.friction), a.out, path(a.analysis))
        elif a.what == 'tray':
            reports.tray_report(path(a.friction), a.out, a.reference and path(a.reference))
        else:
            raise SystemExit('report: pose | friction | tray')


if __name__ == '__main__':
    main()
