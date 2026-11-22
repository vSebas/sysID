"""Reports: pose quality of the analysed clip series, and the friction fit. One HTML (figures embedded) plus one JSON of the numbers each.

Pose quality (from the clip series, nothing written into the clip folders): per phase and camera the estimated and implausible samples, rest
flatness and jitter, left/right agreement, raw table depth against the calibrated board plane per calibration and camera (= the depth
correction), what the correction changes, and the robot accuracy check (collection224). Friction (from a friction folder, scripts/friction.py):
pooled first pass EKI / CEM, per recording group, deceleration check, held-out forecasts, series variants, the tray held by the robot.
Units: mm, deg, s, friction coefficient; world = robot base.
"""
import io, base64, json, re
from pathlib import Path
import numpy as np
from common import CFG, VIEWS, path, rel, write_json, summary, clip_file

FR = CFG['friction']
GROUP_COLOURS = {'collection226': '#1f77b4', 'collection227': '#ff7f0e', 'collection223/run16': '#2ca02c', 'collection223/run5': '#9467bd', 'collection223/run6': '#8c564b',
                 'collection223/run11': '#e377c2', 'collection223/run12': '#7f7f7f', 'collection223/run14': '#bcbd22', 'collection221': '#17becf'}
CSS = ('<style>body{font-family:sans-serif;max-width:1250px;margin:auto;font-size:14px;line-height:1.4}table.t{border-collapse:collapse;font-size:12px;margin:6px 0}'
       'table.t td,table.t th{border:1px solid #bbb;padding:2px 6px;text-align:left}table.t th{background:#eee}h2{border-bottom:2px solid #444;margin-top:28px}'
       '.m{color:#063}.r{color:#555;font-style:italic}.box{background:#f4f7fb;border:1px solid #9ab;padding:8px 14px}img{max-width:100%}.small{font-size:12px;color:#444}</style>')


def b64(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=72)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def table(rows, cols):
    esc = lambda x: str(x).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return ('<table class="t"><tr>' + ''.join(f'<th>{esc(c)}</th>' for c in cols) + '</tr>'
            + ''.join('<tr>' + ''.join(f'<td>{esc("" if r.get(c) is None else r.get(c))}</td>' for c in cols) + '</tr>' for r in rows) + '</table>')


def f3(x, p=3):
    return '-' if x is None else f'{x:.{p}f}'


def page(title, body):
    return f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>{CSS}</head><body>{body}</body></html>'


# --------------------------------------------------------------------------------------------------------------------- pose quality
def pose_numbers(clips, dd, checks, robot_raw, robot_corr):
    """Counts and statistics behind the pose-quality report."""
    phases, flat, jitter = {}, {}, {}
    for C in clips:
        for name, m in C['methods'].items():
            I = C['impl'][name]
            for k in range(C['n']):
                d = phases.setdefault(f'{name}|{C["phase"][k]}', dict(rows=0, evaluated=0, below=0, jump=0, implausible=0))
                d['rows'] += 1
                if m['ok'][k]:
                    d['evaluated'] += 1
                    d['below'] += int(I['below'][k])
                    d['jump'] += int(I['jump'][k])
                    d['implausible'] += int(I['below'][k] or I['jump'][k])
            st = C['rest'].get(name)
            if st:
                f = flat.setdefault(name, [0, 0])
                f[0] += st['tilt_within_tol']
                f[1] += st['n']
                jitter.setdefault(name, []).append(st['pos_std_mm'])
    pooled = {}
    for key, v in phases.items():
        q = pooled.setdefault(key.split('|')[1], dict(rows=0, evaluated=0, below=0, jump=0, implausible=0))
        for k in q:
            q[k] += v[k]
    lr = {ph: summary([x['dist_mm'] for C in clips for x in C['lr'] if x['phase'] == ph]) for ph in ('pre_release', 'flight', 'slide', 'rest')}
    settings = {}
    for C in clips:
        if C['rec']['motion'] != 'hand throw':
            continue
        s = settings.setdefault(C['rec']['setting'], dict(throws=0, days=set(), **{ph: [0, 0] for ph in ('pre_release', 'flight', 'slide', 'rest')}))
        s['throws'] += 1
        s['days'].add(C['rec']['date'])
        for name, m in C['methods'].items():
            for k in range(C['n']):
                ph = C['phase'][k]
                if ph in s and m['ok'][k]:
                    s[ph][1] += 1
                    s[ph][0] += int(C['impl'][name]['below'][k] or C['impl'][name]['jump'][k])
    d2 = {s: dict(accepted=sum(C['d2'][s]['accepted'] for C in clips if s in C['d2']), flips_resolved=sum(C['d2'][s]['flips_resolved'] for C in clips if s in C['d2']),
                  clips_with_flips=sum(1 for C in clips if s in C['d2'] and C['d2'][s]['flips_resolved'] > 0)) for s in ('L', 'R')}
    vel = {}
    for C in clips:
        for m in C['methods'].values():
            for k in range(C['n']):
                if C['phase'][k] in ('flight', 'slide') and m['acc'][k]:
                    v = vel.setdefault(C['phase'][k], dict(accepted=0, w5o2=0, w3o1=0, none=0))
                    v['accepted'] += 1
                    v[m['vfit_kind'][k] or 'none'] += 1
    return dict(clips=len(clips), phases=phases, phases_pooled=pooled, rest_flat=flat, rest_jitter_mm={k: summary(v) for k, v in jitter.items()}, lr_distance_mm=lr,
                settings={k: dict(v, days=sorted(v['days'])) for k, v in settings.items()}, d2=d2, velocity_fits=vel, depth=dd['by_day_camera'],
                shifts_mm={f'{c} {v}': s for (c, v), s in dd['shifts_mm'].items()}, planes=dd['planes'], correction=checks, robot=dict(raw=robot_raw, corrected=robot_corr))


def analysis_plot(C, shifts, file=None):
    """The analysis check image of a clip (CLIP_FILES analysis_check, in analysis/): time series of both cameras before the analysis (left column: every estimated raw pose in the world
    frame) and after it (right column: accepted samples only, symmetry-resolved and depth-corrected). Rows: box centre x, y, z (mm), heading of
    the box long axis in the table plane (deg, drawn continuous; a 180 degree flip shows as a step of 180) and speed (before: difference of neighbouring raw samples;
    after: the local velocity fit). Phases shaded; in the left column the samples the analysis rejects are crossed out."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import series
    shade = {'pre_release': '#e4e4f7', 'flight': '#ffd8d8', 'slide': '#fff2c0', 'rest': '#ddf2dd', 'moving': '#eeeeee', 'motion_unsplit': '#eeeeee'}
    corrected = series.correct_depth(C, shifts, write=False)
    def heading(T, use):   # continuous over the plotted samples (no jump where the angle passes +-180), last sample within +-180
        h = np.full(len(T), np.nan)
        if use.any():
            u = np.degrees(np.unwrap(np.arctan2(T[use, 1, 0], T[use, 0, 0])))
            h[use] = u - 360 * np.round(u[-1] / 360)
        return h
    fig, ax = plt.subplots(5, 2, figsize=(12, 11), sharex=True, sharey='row')
    t0 = C['tL'][0]
    for a in ax.ravel():
        for k in range(C['n']):
            lo = C['tL'][k] - t0 - (0.017 if k == 0 else (C['tL'][k] - C['tL'][k - 1]) / 2)
            hi = C['tL'][k] - t0 + (0.017 if k == C['n'] - 1 else (C['tL'][k + 1] - C['tL'][k]) / 2)
            a.axvspan(lo, hi, color=shade.get(C['phase'][k], 'white'), lw=0)
        a.grid(alpha=.3)
        a.tick_params(labelsize=8)
    for name, m in C['methods'].items():
        v, col = m['cam'], ('tab:blue' if m['cam'] == 'left' else 'tab:red')
        t, ok, acc = m['t'] - t0, m['ok'], m['acc']
        raw, bad = m['T'], m['ok'] & ~m['acc']
        speed_raw = np.r_[np.nan, np.linalg.norm(np.diff(raw[:, :3, 3], axis=0), axis=1) / np.diff(m['t'])]
        before = [raw[:, 0, 3] * 1e3, raw[:, 1, 3] * 1e3, raw[:, 2, 3] * 1e3, heading(raw, ok), speed_raw]
        for i, y in enumerate(before):
            ax[i, 0].plot(t[ok], y[ok], 'o-', ms=3.5, lw=.8, color=col, label=f'{v} camera')
            ax[i, 0].plot(t[bad], y[bad], 'x', ms=9, mew=1.6, color='k', label='rejected by the analysis' if v == 'left' else None)
        if v in corrected:
            T = corrected[v][0]
            after = [T[:, 0, 3] * 1e3, T[:, 1, 3] * 1e3, T[:, 2, 3] * 1e3, heading(T, acc), np.linalg.norm(m['vvel'], axis=1)]
            for i, y in enumerate(after):
                ax[i, 1].plot(t[acc], y[acc], 'o-', ms=3.5, lw=.8, color=col, label=f'{v} camera, shifted {corrected[v][2]:.1f} mm toward it')
    for i, lab in enumerate(('x (mm)', 'y (mm)', 'z, up (mm)', 'heading of the long axis (deg)', 'speed (m/s)')):
        ax[i, 0].set_ylabel(lab, fontsize=9)
    ax[0, 0].set_title('before: raw FoundationPose poses in the robot frame', fontsize=10)
    ax[0, 1].set_title('after: accepted, flips resolved, depth corrected (speed = velocity fit)', fontsize=10)
    for j in (0, 1):
        ax[4, j].set_xlabel('s since the first frame of the clip (each camera at its own capture time)', fontsize=9)
        ax[0, j].legend(fontsize=7, loc='best')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for p, c in shade.items() if p in set(C['phase'])]
    fig.legend(handles, [p for p in shade if p in set(C['phase'])], loc='lower center', ncol=6, fontsize=8, title='phase', title_fontsize=8)
    fig.suptitle(f"{C['rec']['clip']} ({C['rec']['source']}, {C['rec']['setting']})", fontsize=11)
    fig.tight_layout(rect=(0, 0.045, 1, 0.98))
    file = Path(file) if file else clip_file(C['o'], 'analysis_check', make=True)
    fig.savefig(file, dpi=100)
    plt.close(fig)
    return file


def plot_clip(C):
    """Box centre (world x, y, z) of both cameras over time with the phases shaded; rejected samples as crosses."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shade = {'flight': '#ffd8d8', 'slide': '#fff2c0', 'rest': '#ddf2dd', 'moving': '#eeeeee', 'motion_unsplit': '#eeeeee'}
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.4), sharex=True)
    t0 = C['tL'][0]
    for k in range(C['n'] - 1):
        if C['phase'][k] in shade:
            for a in ax:
                a.axvspan(C['tL'][k] - t0, C['tL'][k + 1] - t0, color=shade[C['phase'][k]], lw=0)
    for name, m in C['methods'].items():
        p = m['T'][:, :3, 3] * 1000
        col = 'tab:blue' if name == 'FP-L' else 'tab:orange'
        for i in range(3):
            ax[i].plot(m['t'][m['acc']] - t0, p[m['acc'], i], 'o-', ms=2.5, lw=.7, color=col, label=name if i == 0 else None)
            bad = m['ok'] & ~m['acc']
            ax[i].plot(m['t'][bad] - t0, p[bad, i], 'x', ms=5, color=col)
    for i, a in enumerate(ax):
        a.set_title(f'world {"xyz"[i]} (mm)', fontsize=8)
        a.tick_params(labelsize=7)
        a.set_xlabel('s since the clip start', fontsize=7)
    ax[0].legend(fontsize=6)
    fig.suptitle(f"{C['rec']['clip']} ({C['rec']['source']}, {C['rec']['setting']}, {C['rec']['motion']}); crosses = implausible", fontsize=8)
    fig.tight_layout()
    return b64(fig)


def pose_report(clips, dd, checks, robot_raw, robot_corr, out):
    """pose_quality_report.{html,json} in `out`."""
    N = pose_numbers(clips, dd, checks, robot_raw, robot_corr)
    write_json(Path(out) / 'pose_quality_report.json', N)
    pp, ph = N['phases_pooled'], N['phases']
    pc = lambda d: f"{d['evaluated'] - d['implausible']}/{d['evaluated']} ({(d['evaluated'] - d['implausible']) / max(d['evaluated'], 1):.0%})"
    imp = lambda name, p: f"{ph.get(f'{name}|{p}', {}).get('implausible', 0)}/{ph.get(f'{name}|{p}', {}).get('evaluated', 0)}"
    fl = N['rest_flat']
    rr = robot_raw.get('series', {})
    S = ['<h1>Pose quality of the dense FoundationPose series</h1>',
         f'<p class="small">{N["clips"]} clips; FoundationPose register on every row, both cameras; world = robot base; generated by scripts/reports.py from the clip series '
         '(stored poses unchanged).</p><div class="box"><ul>']
    S.append(f"<li class='m'>Plausible samples (both cameras): slide {pc(pp.get('slide', dict(evaluated=0, implausible=0)))}, rest {pc(pp.get('rest', dict(evaluated=0, implausible=0)))}, "
             f"flight {pc(pp.get('flight', dict(evaluated=0, implausible=0)))}, before release {pc(pp.get('pre_release', dict(evaluated=0, implausible=0)))}. "
             f"Flat at rest (within {CFG['analysis']['flat_tilt_deg']:.1f} deg): {sum(v[0] for v in fl.values())}/{sum(v[1] for v in fl.values())}.</li>")
    S.append('<li class="m">Implausible, left vs right camera: ' + ', '.join(f'{p} {imp("FP-L", p)} vs {imp("FP-R", p)}' for p in ('pre_release', 'flight', 'slide', 'rest'))
             + '. Rest jitter (position std, median): ' + ', '.join(f'{k} {v["median"]} mm' for k, v in N['rest_jitter_mm'].items() if v) + '.</li>')
    if rr:
        S.append('<li class="m">Against the robot (collection224, box in the gripper, every row): relative motion error ' + ', '.join(
            f'{k} {v["relative_translation_err_mm"]["median"]:.1f} mm / {v["relative_rotation_err_deg"]["median"]:.1f} deg' for k, v in rr.items()) + '.</li>')
    sh = N['shifts_mm']
    S.append('<li class="m">Raw table depth reads farther than the calibrated board plane (range error, median): ' + ', '.join(f'{k} {v:.1f} mm' for k, v in sorted(sh.items()))
             + f'. Correcting each camera by its value: left/right gap at rest {checks["lr_gap"]["before_mm"]["median"]:.1f} -> {checks["lr_gap"]["after_mm"]["median"]:.1f} mm, '
             f'resting centre above the board plane (left) {checks["rest_height_summary"]["left"]["before_mm"]["median"]:.1f} -> {checks["rest_height_summary"]["left"]["after_mm"]["median"]:.1f} mm.</li></ul></div>')
    S.append('<h2>Samples per phase and camera</h2>' + table([dict(series=k.split('|')[0], phase=k.split('|')[1], **v) for k, v in sorted(ph.items())],
                                                            ['series', 'phase', 'rows', 'evaluated', 'below', 'jump', 'implausible']))
    S.append('<h2>Per setting (hand throws)</h2>' + table([dict(setting=k, throws=v['throws'], days=', '.join(v['days']), **{p: f'{v[p][0]}/{v[p][1]}' for p in ('pre_release', 'flight', 'slide', 'rest')})
                                                         for k, v in N['settings'].items()], ['setting', 'throws', 'days', 'pre_release', 'flight', 'slide', 'rest']))
    S.append('<h2>Left vs right camera (distance, mm)</h2>' + table([dict(phase=k, **(v or {})) for k, v in N['lr_distance_mm'].items()], ['phase', 'n', 'median', 'p10', 'p90']))
    S.append('<h2>Raw depth against the calibrated board plane</h2>' + table(N['depth'], ['date', 'calibration', 'camera', 'clips', 'pixels', 'depth_err_median_mm',
                                                                                          'range_err_median_mm', 'fit_mm_at_1m', 'fit_mm_per_m', 'clip_median_range_mm']))
    S.append('<h2>Robot accuracy check (collection224)</h2>' + table([dict(series=k, correction=c, poses=v['poses'], relative_mm=v['relative_translation_err_mm']['median'],
                                                                           relative_deg=v['relative_rotation_err_deg']['median'], consecutive_mm=v['consecutive_translation_err_mm']['median'],
                                                                           fit_rms_mm=v['fit_rms_mm'], height_mm=v['height_above_board_plane_hold_mm'])
                                                                      for c, R in (('none', robot_raw), ('depth', robot_corr)) for k, v in R.get('series', {}).items()],
                                                                     ['series', 'correction', 'poses', 'relative_mm', 'relative_deg', 'consecutive_mm', 'fit_rms_mm', 'height_mm']))
    S.append(f'<p class="small">TCP rise since the grasp {robot_raw.get("tcp_rise_since_grasp_mm")} mm; left vs right {(robot_raw.get("left_vs_right_mm") or {}).get("median")} mm '
             f'(corrected {(robot_corr.get("left_vs_right_mm") or {}).get("median")} mm).</p>')
    S.append('<h2>Clips</h2>' + ''.join(f'<p><img src="data:image/png;base64,{plot_clip(C)}"></p>' for C in clips))
    Path(out, 'pose_quality_report.html').write_text(page('Pose quality', '\n'.join(S)))
    return N


# --------------------------------------------------------------------------------------------------------------------- friction
def fit_info(fdir, name, opt):
    """summary.json of one fit + the friction spread of the optimizer's final population (EKI: last evaluated ensemble; CEM: elites of the last
    complete generation); these spreads are not confidence intervals."""
    d = Path(fdir) / 'fits' / name / opt
    if not (d / 'summary.json').exists():
        return None
    s = json.loads((d / 'summary.json').read_text())
    h = np.load(d / 'fit.npz')
    X, c, pop = h['history_x'], h['history_cost'], int(s.get('population_size') or 0)
    if opt == 'eki':
        mu = X[-(pop + 1):-1, 0] if len(X) > pop + 1 else X[:, 0]
    else:
        full = (len(X) - 1) // (pop - 1)
        lo, hi = 1 + (full - 1) * (pop - 1), 1 + full * (pop - 1)
        best = int(np.argmin(c[:hi]))
        gx, gc = np.vstack([X[best], X[lo:hi]]), np.r_[c[best], c[lo:hi]]
        mu = gx[np.argsort(gc, kind='stable')[:max(2, int(np.ceil(pop * 0.25)))], 0]
    per = {t['name']: dict(rms_mm=round(t['rms_position_m'] * 1000, 2), max_mm=round(t['max_position_m'] * 1000, 2), rms_deg=round(t['rms_rotation_deg'], 2), rows=t['rows'])
           for t in s['throws']}
    return dict(friction=round(float(s['friction']), 4), spread_p5=round(float(np.percentile(mu, 5)), 4), spread_p95=round(float(np.percentile(mu, 95)), 4),
                cost=round(float(s['cost']), 2), evaluations=int(s['evaluations']), seconds=round(float(s['seconds']), 1), population=pop, throws=len(per), per_throw=per,
                median_rms_mm=round(float(np.median([v['rms_mm'] for v in per.values()])), 2), median_rms_deg=round(float(np.median([v['rms_deg'] for v in per.values()])), 2))


def throw_figure(obs_t, obs_p, sims, title):
    """Measured (dots) against simulated (lines) box centre over time, table frame, relative to the first measured sample."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt, textwrap
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    p0 = obs_p[0]
    for i, (c, lab) in enumerate((('#1f77b4', 'x'), ('#d62728', 'y'))):
        ax[0].plot(obs_t, (obs_p[:, i] - p0[i]) * 1000, 'o', ms=3, color=c, label=f'measured {lab}')
    ax[1].plot(obs_t, obs_p[:, 2] * 1000, 'o', ms=3, color='k', label='measured')
    for (lab, ls), (t, p) in sims.items():
        for i, c in enumerate(('#1f77b4', '#d62728')):
            ax[0].plot(t, (p[:, i] - p0[i]) * 1000, ls, lw=1, color=c, label=lab if i == 0 else None)
        ax[1].plot(t, p[:, 2] * 1000, ls, lw=1, color='k', label=lab)
    ax[0].set_ylabel('mm from first sample'); ax[1].set_ylabel('height of centre, mm')
    for a in ax:
        a.set_xlabel('s since the start sample'); a.grid(alpha=.3); a.tick_params(labelsize=7); a.set_xlim(-0.02, float(obs_t[-1]) + 0.15)
    ax[0].legend(fontsize=6, ncol=2); ax[1].set_ylim(min(0, ax[1].get_ylim()[0]), max(30, ax[1].get_ylim()[1]))
    fig.suptitle('\n'.join(textwrap.wrap(title, 120)), fontsize=7)
    fig.tight_layout()
    return b64(fig)


def friction_numbers(fdir, adir=None):
    """Everything the friction report states, from the saved files of one friction folder and the analysis summary (adir/depth_correction.json,
    adir default paths.analysis)."""
    fdir, adir = Path(fdir), Path(adir) if adir else path(CFG['paths']['analysis'])
    plan = json.loads((fdir / 'plan.json').read_text())
    pred = json.loads((fdir / 'fits' / 'predictions.json').read_text()) if (fdir / 'fits' / 'predictions.json').exists() else {}
    th = {t['clip']: t for t in plan['variants']['corr_left']['throws']}
    fp = plan['plan']['first_pass']
    names = sorted({p.parent.parent.name for p in (fdir / 'fits').glob('*/*/summary.json')}, key=lambda n: (not n.startswith('first_pass'), n.startswith('first_pass_'), n))
    fits = {n: {o: fit_info(fdir, n, o) for o in ('eki', 'cem')} for n in names}
    pairs = {n: dict(eki=v['eki']['friction'], cem=v['cem']['friction'], difference=round(abs(v['eki']['friction'] - v['cem']['friction']), 4),
                     agree=abs(v['eki']['friction'] - v['cem']['friction']) <= 0.03, lower_cost='EKI' if v['eki']['cost'] < v['cem']['cost'] else 'CEM',
                     cost_ratio_cem_over_eki=round(v['cem']['cost'] / v['eki']['cost'], 2)) for n, v in fits.items() if v.get('eki') and v.get('cem')}
    ag = lambda clips: (lambda v: dict(n=len(v), median=round(float(np.median(v)), 3), mean=round(float(np.mean(v)), 3), p25=round(float(np.percentile(v, 25)), 3), p75=round(float(np.percentile(v, 75)), 3),
                                       min=round(float(min(v)), 3), max=round(float(max(v)), 3), sd=round(float(np.std(v, ddof=1)), 3),
                                       se_of_mean=round(float(np.std(v, ddof=1) / np.sqrt(len(v))), 3)) if len(v) > 1 else None)(
        [th[c]['decel_mu'] for c in clips if th[c].get('decel_mu') is not None])
    usable = [c for c in th if th[c]['usable']]
    groups = []
    for g in GROUP_COLOURS:
        us = [th[c] for c in usable if th[c]['source'].startswith(g)]
        fn = 'first_pass' if any(t['clip'] in fp['train'] for t in us) else 'second_' + g.replace('/', '_')
        own = fits.get(fn) or {}
        groups.append(dict(group=g, setting=us[0]['setting'] if us else None, date=us[0]['date'] if us else None, usable=len(us), fit=fn,
                           eki=(own.get('eki') or {}).get('friction'), cem=(own.get('cem') or {}).get('friction'), a_over_g=ag([t['clip'] for t in us]),
                           slide_mm=round(float(np.median([t['slide_length_mm'] for t in us])), 1) if us else None,
                           slide_s=round(float(np.median([t['slide_duration_s'] for t in us])), 3) if us else None,
                           slide_samples=float(np.median([t['slide_plausible'] for t in us])) if us else None))
    x, y = [], []
    for t in th.values():
        m = re.match(r'(\d+(?:\.\d+)?) ms / gain', t['setting'])
        if t['usable'] and m and t.get('decel_mu') is not None:
            x.append(float(m.group(1))); y.append(t['decel_mu'])
    exposure = None   # a/g against exposure: needs at least 3 throws at 2 or more exposures (the practice set has one throw)
    if len(x) >= 3 and len(set(x)) >= 2:
        A = np.c_[x, np.ones(len(x))]
        cc = np.linalg.lstsq(A, y, rcond=None)[0]
        se = float(np.sqrt(np.sum((np.array(y) - A @ cc) ** 2) / (len(x) - 2) * np.linalg.inv(A.T @ A)[0, 0]))
        exposure = dict(throws=len(x), exposures_ms=sorted(set(x)), slope_per_ms=round(float(cc[0]), 4), slope_se=round(se, 4))
    trays = json.loads((fdir / 'trays.json').read_text()) if (fdir / 'trays.json').exists() else {}
    staged = json.loads((fdir / 'tray_fit' / 'staged.json').read_text()) if (fdir / 'tray_fit' / 'staged.json').exists() else []
    tray_fits = {}
    for r in staged:
        if r.get('status') == 'staged':
            nm = f"{r['clip']}_slide{r['slide']}"
            tray_fits[nm] = {o: (lambda s: dict(friction=round(float(s['friction']), 4), cost=round(float(s['cost']), 3), rms_mm=round(s['throws'][0]['rms_position_m'] * 1000, 2),
                                                 rms_deg=round(s['throws'][0]['rms_rotation_deg'], 2)))(json.loads(f.read_text()))
                             for o in ('eki', 'cem') if (f := fdir / 'tray_fit' / nm / o / 'summary.json').exists()}
    dc = json.loads((adir / 'depth_correction.json').read_text()) if (adir / 'depth_correction.json').exists() else None
    return dict(plan=plan['plan'], throws=list(th.values()), fits=fits, pairs=pairs, decel_first_pass=ag(fp['train']), groups=groups,
                exposure=exposure, predictions=pred, trays=trays, tray_staged=staged, tray_fits=tray_fits, depth_correction=dc)


def friction_report(fdir, out, adir=None):
    """friction_report.{html,json} in `out` from the friction folder `fdir` and the analysis summary in `adir` (default paths.analysis)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fdir, out = Path(fdir), Path(out)
    N = friction_numbers(fdir, adir)
    write_json(out / 'friction_report.json', N)
    th = {t['clip']: t for t in N['throws']}
    fp, F1, pr = N['plan']['first_pass'], N['fits'].get('first_pass', {}), N['predictions'].get('corr_left') or {}
    e, c, ag = F1.get('eki'), F1.get('cem'), N['decel_first_pass']
    S = ['<h1>Friction of the butter box</h1>', f'<p class="small">Friction folder {rel(fdir)}; SIMPLE through scripts/video_sysid.py; box mass {FR["mass_kg"]} kg '
         '(it cancels for Coulomb sliding). <span class="m">Green = measured</span>, <span class="r">grey italics = reasoning</span>. Nothing is adopted into a configuration.</p>',
         '<div class="box"><ul>']
    if e and c:
        S.append(f'<li class="m"><b>Pooled first pass</b> ({e["throws"]} throws): <b>EKI {e["friction"]:.3f}, CEM {c["friction"]:.3f}</b> (difference '
                 f'{abs(e["friction"] - c["friction"]):.3f}; CEM/EKI cost {c["cost"] / e["cost"]:.1f}). Fit residuals median {e["median_rms_mm"]:.1f} mm / {e["median_rms_deg"]:.1f} deg (EKI), '
                 f'{c["median_rms_mm"]:.1f} mm / {c["median_rms_deg"]:.1f} deg (CEM).' + (f' Deceleration check (a/g per throw): median {ag["median"]:.2f}, middle half {ag["p25"]:.2f}-{ag["p75"]:.2f}.'
                                                                                          if ag else '') + '</li>')
    ex = N['exposure']
    if ex:
        S.append(f'<li class="m"><b>Exposure</b>: per-throw a/g changes by {ex["slope_per_ms"]:+.3f} +- {ex["slope_se"]:.3f} per ms over {ex["throws"]} throws at '
                 f'{", ".join(f"{v:g}" for v in ex["exposures_ms"])} ms.</li>')
    if pr.get('holdout'):
        H = pr['holdout']
        S.append('<li class="m"><b>Held-out throws</b> (forecast from the measured start, EKI friction): ' + '; '.join(
            f'{k}: {H[k]["eki"]["rms_position_mm"]:.0f} mm RMS, stop {H[k]["eki"]["stop_position_error_mm"]:.0f} mm / {H[k]["eki"]["stop_time_error_s"]:+.2f} s' for k in H) + '.</li>')
    dc = N['depth_correction']
    if dc:
        S.append(f'<li class="m"><b>Depth correction</b>: left/right gap at rest {dc["lr_gap"]["before_mm"]["median"]:.1f} -> {dc["lr_gap"]["after_mm"]["median"]:.1f} mm; resting centre '
                 f'above the board plane (left) {dc["rest_height_summary"]["left"]["before_mm"]["median"]:.1f} -> {dc["rest_height_summary"]["left"]["after_mm"]["median"]:.1f} mm.</li>')
    if N['tray_fits']:
        S.append('<li class="m"><b>Tray held by the robot</b>: ' + '; '.join(f'{nm}: EKI {f3(v.get("eki", {}).get("friction"))}, CEM {f3(v.get("cem", {}).get("friction"))}'
                                                                           for nm, v in N['tray_fits'].items())
                 + f' ({sum(r.get("status") == "staged" for r in N["tray_staged"])} slides fitted, {sum(r.get("status") != "staged" for r in N["tray_staged"])} not evaluated).</li>')
    S.append('</ul></div>')
    # per recording group, fits, pairs
    S.append('<h2>Per recording group</h2>' + table([dict(g, a_over_g=f'{g["a_over_g"]["median"]:.2f} (n {g["a_over_g"]["n"]})' if g['a_over_g'] else None) for g in N['groups']],
                                                    ['group', 'setting', 'date', 'usable', 'fit', 'eki', 'cem', 'a_over_g', 'slide_mm', 'slide_s', 'slide_samples']))
    S.append('<p class="r">Fits of 2 to 5 throws are unstable: slides are short, so each throw\'s friction trades off against its uncertain start velocity.</p>')
    cols = ('throws', 'friction', 'spread_p5', 'spread_p95', 'cost', 'evaluations', 'seconds', 'median_rms_mm', 'median_rms_deg')
    S.append('<h2>Fits</h2>' + table([dict(fit=n, optimizer=o.upper(), **({k: v[o][k] for k in cols} if v.get(o) else dict(friction='not evaluated')))
                                      for n, v in N['fits'].items() for o in ('eki', 'cem')],
                                     ['fit', 'optimizer', 'throws', 'friction', 'spread_p5', 'spread_p95', 'cost', 'evaluations', 'seconds', 'median_rms_mm', 'median_rms_deg']))
    S.append(table([dict(fit=n, **v) for n, v in N['pairs'].items()], ['fit', 'eki', 'cem', 'difference', 'agree', 'lower_cost', 'cost_ratio_cem_over_eki']))
    # held-out
    if pr.get('holdout'):
        S.append('<h2>Held-out throws</h2>' + table([dict(clip=k, friction=f"{o.upper()} {pr['frictions'][o]:.3f}", **m[o]) for k, m in pr['holdout'].items() for o in ('eki', 'cem')],
                                                    ['clip', 'friction', 'rms_position_mm', 'max_position_mm', 'rms_rotation_deg', 'stop_position_error_mm', 'stop_time_error_s',
                                                     'travel_obs_mm', 'travel_sim_mm']))
        z = np.load(fdir / 'fits' / 'predictions_corr_left.npz')
        for clip in pr['holdout']:
            sims = {(f'{o.upper()} forecast', ls): (z[f'holdout/{clip}/{o}/t_sim'], z[f'holdout/{clip}/{o}/p_sim']) for o, ls in (('eki', '-'), ('cem', '--'))}
            S.append(f'<p><img src="data:image/png;base64,{throw_figure(z[f"holdout/{clip}/eki/times_obs"], z[f"holdout/{clip}/eki/p_obs"], sims, f"HELD OUT {clip}")}"></p>')
        tm = pr.get('train_from_measured_start') or {}
        if tm:
            se_ = [m['eki']['stop_position_error_mm'] for m in tm.values()]
            S.append(f'<p class="m">The same forecast on the training throws misses the stop by {min(se_):.0f}-{max(se_):.0f} mm (median {np.median(se_):.1f}); from their fitted '
                     f'start states by at most {max(m["eki"]["stop_position_error_mm"] for m in pr["train"].values()):.1f} mm.</p>')
    # excluded and usable throws
    S.append('<h2>Throws</h2>' + table([dict(clip=k, source=t['source'], why='; '.join(t['excluded_because'])) for k, t in th.items() if not t['usable']], ['clip', 'source', 'why']))
    S.append(table([t for t in th.values() if t['usable']], ['clip', 'source', 'setting', 'slide_length_mm', 'slide_duration_s', 'slide_plausible', 'window_accepted', 'speed0_m_s',
                                                             'decel_mu', 'decel_mu_se']))
    # trays
    if N['trays']:
        S.append('<h2>Tray clips</h2>' + table([dict(clip=o['clip'], motion=o['motion'], setting=o['setting'], accepted=o['accepted'], rows=o['rows'],
                                                     moves_mm=o.get('relative_travel_mm'), slides=len(o.get('slides', []))) for o in N['trays']['clips']],
                                               ['clip', 'motion', 'setting', 'rows', 'accepted', 'moves_mm', 'slides']))
        S.append(table([dict(clip=o['clip'], **s_) for o in N['trays']['clips'] for s_ in o.get('slides', [])],
                       ['clip', 't', 'samples', 'length_mm', 'tilt_at_onset_deg', 'mu_k_incline', 'tan_onset_tilt', 'ee_accel_max_m_s2']))
        S.append(table(N['tray_staged'], ['clip', 'slide', 'status', 'window_rows', 'slide_samples_in_window']))
        S.append(table([dict(slide=nm, optimizer=o.upper(), **v) for nm, tf in N['tray_fits'].items() for o, v in tf.items()], ['slide', 'optimizer', 'friction', 'cost', 'rms_mm', 'rms_deg']))
    # fitted throws
    S.append('<h2>Fitted throws (measured dots, simulated lines)</h2>')
    for name, v in N['fits'].items():
        for clip in (v.get('eki') or {}).get('per_throw', {}):
            sims = {}
            for o, ls in (('eki', '-'), ('cem', '--')):
                f = fdir / 'fits' / name / o / f'{clip}_fit.npz'
                if f.exists():
                    q = np.load(f)
                    sims[(f'{o.upper()} fit', ls)] = (q['times_sim'], q['q_sim'][:, :3])
                    obs = q['times_obs'], q['positions_obs']
            if sims:
                S.append(f'<p><img src="data:image/png;base64,{throw_figure(*obs, sims, f"{clip}, fit {name}")}"></p>')
    (out / 'friction_report.html').write_text(page('Friction fit', '\n'.join(S)))
    return N
