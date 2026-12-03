"""Perception pipeline, one command per stage (run from Perception/ with the host .venv; settings in configs/pipeline.yaml):

  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 [--out DIR] [--gaps] [--gap-ms MS]   # timing summary, review video, contact sheet
  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 --seed T [--out DIR]   # only the gridded frames at time T, to read the box prompt from
  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 --window T0 T1 [--period P] [--out DIR]   # only an extra contact sheet of T0-T1
  .venv/bin/python -P scripts/pipeline.py overview data/collection232/run16 --propose [--window T0 T1] [--out DIR]   # proposed selection of a hand-throw recording (SAM2, GPU lock)
  .venv/bin/python -P scripts/pipeline.py prepare --set NAME [--clips a,b] [--mask-check] [--depth-check]   # rows, images, depth, SAM2 masks (GPU)
  .venv/bin/python -P scripts/pipeline.py lag --sets NAME [--out DIR]                       # the depth-colour gap per run and camera (prints depth_lag.values)
  .venv/bin/python -P scripts/pipeline.py correct --set NAME [--clips a,b]                  # gap-corrected depth prepare/depth_lag.npz + check images
  .venv/bin/python -P scripts/pipeline.py poses --set NAME [--clips a,b] [--pose-check]     # FoundationPose register, every row, both cameras (GPU container)
  .venv/bin/python -P scripts/pipeline.py analyse [--out DIR] [--sets a,b] [--plot]   # plausibility, velocities, symmetry, depth correction
  .venv/bin/python -P scripts/pipeline.py friction [--out DIR] [--sets a,b] [--steps plan,fit,predict] [--fits NAME,...]   # fits, stop prediction, mid-slide test; add trays for tray clips
  .venv/bin/python -P scripts/pipeline.py report pose [--out DIR] [--sets a,b]
  .venv/bin/python -P scripts/pipeline.py report friction [--friction DIR] [--analysis DIR] [--out DIR]
  .venv/bin/python -P scripts/pipeline.py report tray [--friction DIR] [--reference DIR] [--out DIR]   # tray clips: tray poses, slip onsets, free slides

Results layout (configs/pipeline.yaml paths): results/inputs (selections, capture settings), results/clips/<set>/<clip>, results/analysis,
results/friction, results/pose_report. --out defaults to those folders (overview: results/overview), so a run without --out REPLACES the stored
outputs there.

A clip set (configs/pipeline.yaml clip_sets) = a reviewed selection JSON + capture-settings records + the folder of its clip folders (+ the
object it films, default the butter box). A clip folder (layout: common.CLIP_FILES) holds the record input.json and one subfolder per stage:
prepare/ (images, depth, SAM2 masks, the gap-corrected depth and the check images), poses/ (FoundationPose per camera), analysis/
(symmetry-resolved and depth-corrected series). `analyse` writes analysis/ and DIR/depth_correction.json (DIR = paths.analysis); `friction`
needs the series, report friction also reads depth_correction.json. Reports only read.

The depth-colour gap correction (config depth_lag, on by default; scripts/depth_lag.py): `lag` measures the gap per recording, `correct` writes
the corrected depth next to the recorded one (every hand throw needs measured values or the explicit opt-out in depth_lag.values), `poses`
registers on it into poses/<view>_lag.npz (rows whose depth did not change keep their as-recorded pose) and analyse / friction read those poses;
every output records which depth and poses it used.

Every stage except report ends with a block of check lines (OK / WARNING, measured value, expectation, what to open; thresholds in the checks
section of the config). A WARNING never stops a stage and never changes a result.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the pipeline modules, also under python -P
from common import CFG, CLIP_FILES, clip_file, object_of, path, print_checks, rel, write_json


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
    dd = series.stored_shifts(series.depth_diagnosis(clips))
    hand = [C for C in clips if C['rec']['motion'] == 'hand throw']
    corrected = {C['rec']['clip']: series.correct_depth(C, dd['shifts_mm'], write=False) for C in hand}
    return clips, dd, series.correction_checks(hand, corrected, dd['planes'])


def depth_record(dd, checks):
    """depth_correction.json: the correction, what it changes, and the robot check without and with it."""
    import series
    raw, cor = series.robot_check(), series.robot_check(dd['shifts_mm'])
    from common import CLIP_FILES, depth_key, lag_on, poses_key
    return dict(model=dict(kind=CFG['depth_correction']['kind'], shifts_mm={f'{c} {v}': s for (c, v), s in sorted(dd['shifts_mm'].items())},
                           shifts_from=dd.get('shifts_from', 'this analysis (depth diagnosis of its hand throws)')),
                inputs=dict(depth=CLIP_FILES[depth_key()], poses=CLIP_FILES[poses_key()], depth_lag=dict(enabled=True, values=CFG['depth_lag'].get('values')) if lag_on() else dict(enabled=False)),
                by_day_camera=dd['by_day_camera'], planes=dd['planes'], **checks, collection224=dict(before=raw, after=cor, tcp_rise_since_grasp_mm=raw.get('tcp_rise_since_grasp_mm')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['overview', 'prepare', 'lag', 'correct', 'poses', 'analyse', 'friction', 'report'])
    ap.add_argument('what', nargs='?', help='overview: recording folder; report: pose | friction | tray')
    ap.add_argument('--set', help='prepare/correct/poses: clip set name')
    ap.add_argument('--sets', help='analyse/lag/friction/report pose: comma list of clip sets (default: all throw and tray sets)')
    ap.add_argument('--clips', help='prepare/correct/poses: only these clips')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--friction', type=Path, help='report friction: the friction folder')
    ap.add_argument('--analysis', type=Path, help='report friction: the folder holding depth_correction.json (default paths.analysis)')
    ap.add_argument('--reference', type=Path, help='report tray: a stored friction folder (read only) whose tray and table fits are quoted for comparison')
    ap.add_argument('--steps', default='plan,fit,predict', help='friction: plan, trays (tray clips; not by default), fit, predict (stop prediction, mid-slide test, held-out throws, per-throw figures)')
    ap.add_argument('--fits', help='friction fit step: config names, a subset of the fits plan.json lists and the tray fits the current staged.json staged (the default: all of them; others are refused)')
    ap.add_argument('--mask-check', action='store_true', help=f'prepare: also draw the SAM2 masks over the frames ({CLIP_FILES["mask_check"]} in each clip folder)')
    ap.add_argument('--depth-check', action='store_true', help=f'prepare: also draw the depth under the masks as height above the table ({CLIP_FILES["depth_check"]})')
    ap.add_argument('--pose-check', action='store_true', help=f'poses: also draw the estimated box over the frames ({CLIP_FILES["pose_check"]} in each clip folder)')
    ap.add_argument('--seed', type=float, help='overview: write only the gridded frames of this step_start time, to read the box prompt from')
    ap.add_argument('--plot', action='store_true', help=f'analyse: also plot the time series before and after the analysis ({CLIP_FILES["analysis_check"]} in each clip folder)')
    ap.add_argument('--gaps', action='store_true', help='overview: also list every capture gap above --gap-ms with its time')
    ap.add_argument('--gap-ms', type=float, default=60.0, help='overview: capture gap threshold of the timing summary (ms)')
    ap.add_argument('--period', type=float, default=1.0, help='overview: seconds between the tiles of the contact sheet')
    ap.add_argument('--window', type=float, nargs=2, metavar=('T0', 'T1'), help='overview: only an extra contact sheet of this stretch (step_start s), no video')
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
    if a.stage == 'overview' and a.propose:
        import propose
        print_checks('overview --propose', propose.propose_checks(propose.propose(path(a.what), a.out, tuple(a.window) if a.window else None)))
    elif a.stage == 'overview':
        import clips
        print(clips.seed_frames(path(a.what), a.out, a.seed) if a.seed is not None else
              clips.overview(path(a.what), a.out, a.period, a.gap_ms, a.gaps, tuple(a.window) if a.window else None))
        if a.seed is None and a.window is None:
            print_checks('overview', clips.overview_checks(path(a.what)))
    elif a.stage == 'prepare':
        import clips
        from common import gpu_lock
        with gpu_lock():   # SAM2 runs on the GPU in this process
            clips.prepare(a.set, a.clips.split(',') if a.clips else None, a.mask_check, a.depth_check)
        recs = [r for r in clips.clip_index(a.set) if (not a.clips or r['clip'] in a.clips.split(',')) and clip_file(path(r['folder']), 'record').exists()]
        print_checks('prepare', [c for r in recs for c in clips.prepare_checks(r)])
    elif a.stage == 'lag':
        import depth_lag
        if not a.sets:
            raise SystemExit('lag: name the clip sets to measure (--sets a,b)')
        depth_lag.measure(a.sets.split(','), a.out)
    elif a.stage == 'correct':
        import depth_lag
        from clips import clip_index
        notes = depth_lag.correct(a.set, a.clips.split(',') if a.clips else None)
        recs = [r for r in clip_index(a.set) if r['clip'] in notes]
        print_checks('correct', [c for r in recs for c in depth_lag.correct_checks(r)])
    elif a.stage == 'poses':
        import poses
        from clips import clip_index
        obj = object_of(a.set)
        dirs = [path(r['folder']) for r in clip_index(a.set) if not a.clips or r['clip'] in a.clips.split(',')]
        rc = poses.estimate(dirs, obj['mesh'])
        for d in dirs:
            if a.pose_check:
                print('poses drawn in', rel(poses.pose_check(d)), flush=True)
            if clip_file(d, 'depth_lag').exists():   # the correction's check images now show the registered object too
                import depth_lag
                print('check images refreshed:', ', '.join(rel(f) for f in depth_lag.check_images(d)), flush=True)
        from common import poses_key
        print_checks('poses', [c for d in dirs if all(clip_file(d, poses_key(), v).exists() for v in CFG['poses']['views']) for c in poses.pose_checks(d, obj['mesh_extents_m'])])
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
                if 'tray_planes' in C:
                    print('tray drawn in', rel(reports.tray_check(C)), flush=True)
        print_checks('analyse', series.analyse_checks(clips_, dd, checks))
    elif a.stage == 'friction':
        import friction, series
        out = path(a.out)
        steps = [s if s != 'forecast' else 'predict' for s in a.steps.split(',')]
        if 'plan' in steps or 'trays' in steps:
            clips_ = series.analyse([c for c in (series.load_clip(r) for r in records_for(a.sets)) if c is not None])
            for C in clips_:
                series.postprocess(C)
            if 'plan' in steps:
                friction.plan([C for C in clips_ if C['rec']['motion'] == 'hand throw'], out)
            if 'trays' in steps:
                friction.tray_stage([C for C in clips_ if C['rec']['motion'] in ('robot tray', 'hand-held dustpan')], out)
                print_checks('friction trays', friction.tray_checks(out))
        if 'fit' in steps:
            names = a.fits.split(',') if a.fits else friction.fit_names(out)
            friction.run_fits(out, names)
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
            clips_, dd, checks = analysis(a.sets, write=False)
            reports.pose_report(clips_, dd, checks, series.robot_check(), series.robot_check(dd['shifts_mm']), a.out)
        elif a.what == 'tray':
            reports.tray_report(path(a.friction), a.out, a.reference and path(a.reference))
        else:
            reports.friction_report(path(a.friction), a.out, path(a.analysis))


if __name__ == '__main__':
    main()
