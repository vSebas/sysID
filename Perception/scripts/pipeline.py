"""Perception pipeline, one command per stage (run from Perception/ with the host .venv; settings in configs/pipeline.yaml):

  .venv/bin/python -P scripts/pipeline.py continuity data/collection226/run1          # capture gaps of one recording (read-only)
  .venv/bin/python -P scripts/pipeline.py overview data/collection226/run1 --out DIR   # contact sheet to choose clips and write the selection JSON
  .venv/bin/python -P scripts/pipeline.py prepare --set NAME [--clips a,b]            # rows, images, depth, SAM2 masks (GPU) into the set folder
  .venv/bin/python -P scripts/pipeline.py poses --set NAME [--clips a,b]              # FoundationPose register, every row, both cameras (GPU container)
  .venv/bin/python -P scripts/pipeline.py analyse --out DIR [--sets a,b]              # plausibility, velocities, symmetry, depth correction
  .venv/bin/python -P scripts/pipeline.py friction --out DIR [--steps plan,trays,fit,forecast] [--fits NAME,...]
  .venv/bin/python -P scripts/pipeline.py report pose --out DIR [--sets a,b]
  .venv/bin/python -P scripts/pipeline.py report friction --friction DIR --out DIR

A clip set (configs/pipeline.yaml clip_sets) = a reviewed selection JSON + capture-settings records + the folder of its clip folders. `analyse`
writes the symmetry-resolved and depth-corrected series next to each clip's FoundationPose output and DIR/depth_correction.json; `friction` needs
them. Reports only read.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the pipeline modules, also under python -P
from common import CFG, path, rel, write_json


def records_for(sets, clips=None):
    from clips import clip_index, all_clips
    recs = all_clips(sets.split(',') if sets else None)
    return [r for r in recs if not clips or r['clip'] in clips.split(',')]


def analysis(sets, write):
    """Clip series of the given sets with the analysis applied (written next to the clip outputs when `write`)."""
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
    ap.add_argument('stage', choices=['continuity', 'overview', 'prepare', 'poses', 'analyse', 'friction', 'report'])
    ap.add_argument('what', nargs='?', help='continuity/overview: recording folder; report: pose | friction')
    ap.add_argument('--set', help='prepare/poses: clip set name')
    ap.add_argument('--sets', help='analyse/report pose: comma list of clip sets (default: all throw and tray sets)')
    ap.add_argument('--clips', help='prepare/poses: only these clips')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--friction', type=Path, help='report friction: the friction folder')
    ap.add_argument('--steps', default='plan,trays,fit,forecast')
    ap.add_argument('--fits', help='friction fit step: config names (default: every config in DIR/configs except the held-out ones)')
    ap.add_argument('--gap-ms', type=float, default=60.0)
    ap.add_argument('--period', type=float, default=1.0)
    a = ap.parse_args()
    if a.stage == 'continuity':
        import clips
        print('\n'.join(clips.continuity(path(a.what), a.gap_ms)))
    elif a.stage == 'overview':
        import clips
        print(clips.overview(path(a.what), a.out, a.period))
    elif a.stage == 'prepare':
        import clips
        from common import gpu_lock
        with gpu_lock():   # SAM2 runs on the GPU in this process
            clips.prepare(a.set, a.clips.split(',') if a.clips else None)
    elif a.stage == 'poses':
        import poses
        from clips import clip_index
        dirs = [path(r['folder']) for r in clip_index(a.set) if not a.clips or r['clip'] in a.clips.split(',')]
        sys.exit(poses.estimate(dirs))
    elif a.stage == 'analyse':
        clips_, dd, checks = analysis(a.sets, write=True)
        write_json(a.out / 'depth_correction.json', depth_record(dd, checks))
        print(f'ANALYSED {len(clips_)} clips; depth shifts (mm) {dict(sorted(dd["shifts_mm"].items()))}')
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
    elif a.stage == 'report':
        import reports, series
        a.out.mkdir(parents=True, exist_ok=True)
        if a.what == 'pose':
            clips_, dd, checks = analysis(a.sets, write=False)
            reports.pose_report(clips_, dd, checks, series.robot_check(), series.robot_check(dd['shifts_mm']), a.out)
        else:
            reports.friction_report(path(a.friction), a.out)


if __name__ == '__main__':
    main()
