"""Perception pipeline, one command per stage (run from Perception/ with the host .venv; settings in configs/pipeline.yaml):

  .venv/bin/python -P scripts/pipeline.py overview data/collection226/run1 [--out DIR] [--gaps] [--gap-ms MS]   # timing summary, review video, contact sheet
  .venv/bin/python -P scripts/pipeline.py overview data/collection226/run1 --seed T [--out DIR]   # only the gridded frames at time T, to read the box prompt from
  .venv/bin/python -P scripts/pipeline.py prepare --set NAME [--clips a,b] [--mask-check]   # rows, images, depth, SAM2 masks (GPU) into the set folder
  .venv/bin/python -P scripts/pipeline.py poses --set NAME [--clips a,b] [--pose-check]     # FoundationPose register, every row, both cameras (GPU container)
  .venv/bin/python -P scripts/pipeline.py analyse [--out DIR] [--sets a,b] [--plot]   # plausibility, velocities, symmetry, depth correction
  .venv/bin/python -P scripts/pipeline.py friction [--out DIR] [--steps plan,trays,fit,forecast] [--fits NAME,...]
  .venv/bin/python -P scripts/pipeline.py report pose [--out DIR] [--sets a,b]
  .venv/bin/python -P scripts/pipeline.py report friction [--friction DIR] [--analysis DIR] [--out DIR]

Results layout (configs/pipeline.yaml paths): results/inputs (selections, capture settings), results/clips/<set>/<clip>, results/analysis,
results/friction, results/pose_report. --out defaults to those folders (overview: results/overview), so a run without --out REPLACES the stored
outputs there.

A clip set (configs/pipeline.yaml clip_sets) = a reviewed selection JSON + capture-settings records + the folder of its clip folders. A clip
folder (layout: common.CLIP_FILES) holds the record input.json and one subfolder per stage: prepare/ (images, depth, SAM2 masks), poses/
(FoundationPose per camera), analysis/ (symmetry-resolved and depth-corrected series). `analyse` writes analysis/ and DIR/depth_correction.json
(DIR = paths.analysis); `friction` needs the series, report friction also reads depth_correction.json. Reports only read.

Every stage except report ends with a block of check lines (OK / WARNING, measured value, expectation, what to open; thresholds in the checks
section of the config). A WARNING never stops a stage and never changes a result.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the pipeline modules, also under python -P
from common import CFG, CLIP_FILES, clip_file, path, print_checks, rel, write_json


def records_for(sets, clips=None):
    from clips import clip_index, all_clips
    recs = all_clips(sets.split(',') if sets else None)
    return [r for r in recs if not clips or r['clip'] in clips.split(',')]


def analysis(sets, write):
    """Clip series of the given sets with the analysis applied (written into each clip's analysis/ when `write`)."""
    import series
    recs = records_for(sets)
    if write:
        return series.analyse_all(recs)
    clips = series.analyse([c for c in (series.load_clip(r) for r in recs) if c is not None])
    for C in clips:
        series.postprocess(C)
    dd = series.depth_diagnosis(clips)
    hand = [C for C in clips if C['rec']['motion'] == 'hand throw']
    corrected = {C['rec']['clip']: series.correct_depth(C, dd['shifts_mm'], write=False) for C in hand}
    return clips, dd, series.correction_checks(hand, corrected, dd['planes'])


def depth_record(dd, checks):
    """depth_correction.json: the correction, what it changes, and the robot check without and with it."""
    import series
    raw, cor = series.robot_check(), series.robot_check(dd['shifts_mm'])
    return dict(model=dict(kind=CFG['depth_correction']['kind'], shifts_mm={f'{c} {v}': s for (c, v), s in sorted(dd['shifts_mm'].items())}),
                by_day_camera=dd['by_day_camera'], planes=dd['planes'], **checks, collection224=dict(before=raw, after=cor, tcp_rise_since_grasp_mm=raw.get('tcp_rise_since_grasp_mm')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['overview', 'prepare', 'poses', 'analyse', 'friction', 'report'])
    ap.add_argument('what', nargs='?', help='overview: recording folder; report: pose | friction')
    ap.add_argument('--set', help='prepare/poses: clip set name')
    ap.add_argument('--sets', help='analyse/report pose: comma list of clip sets (default: all throw and tray sets)')
    ap.add_argument('--clips', help='prepare/poses: only these clips')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--friction', type=Path, help='report friction: the friction folder')
    ap.add_argument('--analysis', type=Path, help='report friction: the folder holding depth_correction.json (default paths.analysis)')
    ap.add_argument('--steps', default='plan,trays,fit,forecast')
    ap.add_argument('--fits', help='friction fit step: config names (default: every config in DIR/configs except the held-out ones)')
    ap.add_argument('--mask-check', action='store_true', help=f'prepare: also draw the SAM2 masks over the frames ({CLIP_FILES["mask_check"]} in each clip folder)')
    ap.add_argument('--pose-check', action='store_true', help=f'poses: also draw the estimated box over the frames ({CLIP_FILES["pose_check"]} in each clip folder)')
    ap.add_argument('--seed', type=float, help='overview: write only the gridded frames of this step_start time, to read the box prompt from')
    ap.add_argument('--plot', action='store_true', help=f'analyse: also plot the time series before and after the analysis ({CLIP_FILES["analysis_check"]} in each clip folder)')
    ap.add_argument('--gaps', action='store_true', help='overview: also list every capture gap above --gap-ms with its time')
    ap.add_argument('--gap-ms', type=float, default=60.0, help='overview: capture gap threshold of the timing summary (ms)')
    ap.add_argument('--period', type=float, default=1.0)
    a = ap.parse_args()
    P = CFG['paths']   # results layout: stages that write reports use the configured folders unless --out / --friction / --analysis say otherwise
    if a.out is None and a.stage in ('overview', 'analyse', 'friction', 'report'):
        a.out = path(P['overview'] if a.stage == 'overview' else P['analysis'] if a.stage == 'analyse' else
                     P['pose_report'] if (a.stage, a.what) == ('report', 'pose') else P['friction'])
    if a.friction is None and a.stage == 'report':
        a.friction = path(P['friction'])
    if a.analysis is None and a.stage == 'report':
        a.analysis = path(P['analysis'])
    if a.stage == 'overview':
        import clips
        print(clips.seed_frames(path(a.what), a.out, a.seed) if a.seed is not None else clips.overview(path(a.what), a.out, a.period, a.gap_ms, a.gaps))
        if a.seed is None:
            print_checks('overview', clips.overview_checks(path(a.what)))
    elif a.stage == 'prepare':
        import clips
        from common import gpu_lock
        with gpu_lock():   # SAM2 runs on the GPU in this process
            clips.prepare(a.set, a.clips.split(',') if a.clips else None, a.mask_check)
        recs = [r for r in clips.clip_index(a.set) if (not a.clips or r['clip'] in a.clips.split(',')) and clip_file(path(r['folder']), 'record').exists()]
        print_checks('prepare', [c for r in recs for c in clips.prepare_checks(r)])
    elif a.stage == 'poses':
        import poses
        from clips import clip_index
        dirs = [path(r['folder']) for r in clip_index(a.set) if not a.clips or r['clip'] in a.clips.split(',')]
        rc = poses.estimate(dirs)
        if a.pose_check:
            for d in dirs:
                print('poses drawn in', rel(poses.pose_check(d)), flush=True)
        print_checks('poses', [c for d in dirs if all(clip_file(d, 'poses', v).exists() for v in ('left', 'right')) for c in poses.pose_checks(d)])
        sys.exit(rc)
    elif a.stage == 'analyse':
        import series
        clips_, dd, checks = analysis(a.sets, write=True)
        write_json(a.out / 'depth_correction.json', depth_record(dd, checks))
        print(f'ANALYSED {len(clips_)} clips; depth shifts (mm) {dict(sorted(dd["shifts_mm"].items()))}; summary in {rel(a.out / "depth_correction.json")}')
        if a.plot:
            import reports
            for C in clips_:
                print('time series drawn in', rel(reports.analysis_plot(C, dd['shifts_mm'])), flush=True)
        print_checks('analyse', series.analyse_checks(clips_, dd, checks))
    elif a.stage == 'friction':
        import friction, series
        out = path(a.out)
        steps = a.steps.split(',')
        if 'plan' in steps or 'trays' in steps:
            clips_ = series.analyse([c for c in (series.load_clip(r) for r in records_for(a.sets)) if c is not None])
            for C in clips_:
                series.postprocess(C)
            if 'plan' in steps:
                friction.plan([C for C in clips_ if C['rec']['motion'] == 'hand throw'], out)
            if 'trays' in steps:
                friction.tray_stage([C for C in clips_ if C['rec']['motion'] in ('robot tray', 'hand-held dustpan')], out)
        if 'fit' in steps:
            names = a.fits.split(',') if a.fits else sorted(p.stem for p in (out / 'configs').glob('*.yaml') if not p.stem.startswith('holdout_'))
            friction.run_fits(out, names)
        if 'forecast' in steps:
            friction.in_simple(f'python scripts/friction.py forecast {rel(out)}', CFG['friction']['fit_timeout_s'])
        if 'fit' in steps:
            print_checks('friction', friction.fit_checks(out))
    elif a.stage == 'report':
        import reports, series
        a.out.mkdir(parents=True, exist_ok=True)
        if a.what == 'pose':
            clips_, dd, checks = analysis(a.sets, write=False)
            reports.pose_report(clips_, dd, checks, series.robot_check(), series.robot_check(dd['shifts_mm']), a.out)
        else:
            reports.friction_report(path(a.friction), a.out, path(a.analysis))


if __name__ == '__main__':
    main()
