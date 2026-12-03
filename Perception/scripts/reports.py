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
from common import CFG, CLIP_FILES, VIEWS, path, rel, write_json, write_image, summary, clip_file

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
    from friction import tray_fit_summary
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
    tray_fits = {}   # only fits made on the files the current staging wrote (friction.tray_fit_summary: the sha1 they were fitted on)
    for r in staged:
        if r.get('status') == 'staged' and 'sha1' in r:
            tray_fits[r['name']] = {o: dict(friction=round(float(s['friction']), 4), cost=round(float(s['cost']), 3), rms_mm=round(s['throws'][0]['rms_position_m'] * 1000, 2),
                                            rms_deg=round(s['throws'][0]['rms_rotation_deg'], 2))
                                    for o in ('eki', 'cem') if (s := tray_fit_summary(fdir, r, o))}
    dc = json.loads((adir / 'depth_correction.json').read_text()) if (adir / 'depth_correction.json').exists() else None
    return dict(plan=plan['plan'], throws=list(th.values()), fits=fits, pairs=pairs, decel_first_pass=ag(fp['train']), groups=groups,
                exposure=exposure, predictions=pred, trays=trays, tray_staged=staged, tray_fits=tray_fits, depth_correction=dc)


def prediction_series(fdir):
    """Per-throw time series of the predictions (friction --steps predict): one figure per throw and camera in <fdir>/fits/series/
    <throw>_<fit>_<variant>.png from fits/predictions_<fit>_<variant>.npz. Top row: x, y (table frame, mm), heading of the long axis and tilt
    from flat (deg) over time, observed (dots) against the stop prediction (started at the first slide frame; line) and the mid-slide run
    (started at the split frame, dashed line, the split marked). Bottom row: the position error and the rotation error of each run over time,
    and the speed (observed: differences of the positions; simulated: the simulator's velocity). Returns the files written."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.spatial.transform import Rotation
    fdir = Path(fdir)
    pred = json.loads((fdir / 'fits' / 'predictions.json').read_text()) if (fdir / 'fits' / 'predictions.json').exists() else {}
    files = []
    heading = lambda q: np.degrees(np.unwrap(np.arctan2(Rotation.from_quat(q).as_matrix()[:, 1, 0], Rotation.from_quat(q).as_matrix()[:, 0, 0])))
    tilt = lambda q: np.degrees(np.arccos(np.clip(np.abs(Rotation.from_quat(q).as_matrix()[:, 2, :]).max(1), 0, 1)))
    for key, r in pred.items():
        if not isinstance(r, dict) or 'stop_prediction' not in r:
            continue
        fit, variant = key.split('|')
        f = fdir / 'fits' / f'predictions_{fit}_{variant}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        (fdir / 'fits' / 'series').mkdir(parents=True, exist_ok=True)
        for clip, st in r['stop_prediction']['throws'].items():
            g = lambda kind, k: z[f'{kind}/{clip}/{k}'] if f'{kind}/{clip}/{k}' in z.files else None
            t, P, Q = g('stop', 'times_obs'), g('stop', 'p_obs') * 1000, g('stop', 'q_obs')
            fig, ax = plt.subplots(2, 4, figsize=(18, 7.2))
            ax = ax.ravel()
            obs = [P[:, 0], P[:, 1], heading(Q) - heading(Q)[0], tilt(Q)]
            for i, (y, lab) in enumerate(zip(obs, ('x (mm)', 'y (mm)', 'heading of the long axis, from the start (deg)', 'tilt from flat (deg)'))):
                ax[i].plot(t, y, 'ko', ms=4, label='observed')
                ax[i].set_title(lab, fontsize=10)
            ax[4].set_title('position error (mm)', fontsize=10)
            ax[5].set_title('rotation error (deg)', fontsize=10)
            ax[6].set_title('speed (m/s)', fontsize=10)
            ax[7].axis('off')
            ax[6].plot(0.5 * (t[1:] + t[:-1]), np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / np.diff(t) / 1000, 'ko', ms=4, label='observed (differences)')
            pc = lambda x: f'{x:+.1f} %' if x is not None else 'no % (under 20 mm)'
            lines = [f"stop prediction: friction {st['mu_others']:.3f} (other throws), {st['start_frames']} start frames, stop {st['stop_along_mm']:+.1f} mm = "
                     f"{pc(st['travel_error_pct'])} of {st['travel_obs_mm']:.0f} mm, path rms {st['rms_position_mm']:.1f} mm"]
            md = r['mid_slide']['throws'].get(clip, {})
            for kind, col, ls, t0 in (('stop', '#d95f02', '-', 0.0), ('mid', '#1f77b4', '--', float(t[int(md['split_frame'])]) if 'split_frame' in md else None)):
                ts = g(kind, 't_sim')
                if ts is None:
                    continue
                ts, ps, qs = ts + t0, g(kind, 'p_sim') * 1000, g(kind, 'q_sim')
                lab = 'stop prediction (from the first frame)' if kind == 'stop' else f"mid-slide run (from frame {md['split_frame']}, frames up to it only)"
                for i, y in enumerate((ps[:, 0], ps[:, 1], heading(qs) - heading(Q)[0], tilt(qs))):
                    ax[i].plot(ts, y, ls, color=col, lw=1.8, label=lab if i == 0 else None)
                to = g(kind, 'times_obs') + t0
                ax[4].plot(to, g(kind, 'err_m') * 1000, 'o' + ls, color=col, ms=4, lw=1.2, label=lab)
                ax[5].plot(to, g(kind, 'rot_err_deg'), 'o' + ls, color=col, ms=4, lw=1.2)
                ax[6].plot(ts, np.linalg.norm(g(kind, 'v_sim')[:, :2], axis=1), ls, color=col, lw=1.8)
                if kind == 'mid':
                    for a in ax[:7]:
                        a.axvline(t0, color='0.4', ls=':', lw=1)
                    lines.append(f"mid-slide run: split at frame {md['split_frame']} of {md['moving_frames']} moving ({1000 * md['t_split_s']:.0f} ms), stop {md['stop_along_mm']:+.1f} mm = "
                                 f"{pc(md['travel_error_pct'])} of the remaining {md['travel_obs_mm']:.0f} mm, path rms after the split {md['rms_position_mm']:.1f} mm")
            for a in ax[:7]:
                a.grid(alpha=0.3)
                a.set_xlabel('s since the first slide frame', fontsize=9)
                a.tick_params(labelsize=8)
                a.set_xlim(-0.02, float(t[-1]) + 0.15)
            ax[0].legend(fontsize=8)
            ax[4].legend(fontsize=8)
            fig.suptitle(f'{clip}, {variant} ({fit}): observed against predicted\n' + '\n'.join(lines), fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.92))
            out = fdir / 'fits' / 'series' / f'{clip}_{fit}_{variant}.png'
            fig.savefig(out, dpi=80)
            plt.close(fig)
            files.append(out)
    return files


def friction_report(fdir, out, adir=None):
    """friction_report.{html,json} in `out` from the friction folder `fdir` and the analysis summary in `adir` (default paths.analysis)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fdir, out = Path(fdir), Path(out)
    N = friction_numbers(fdir, adir)
    write_json(out / 'friction_report.json', N)
    th = {t['clip']: t for t in N['throws']}
    fp, F1, pr = N['plan']['first_pass'], N['fits'].get('first_pass', {}), N['predictions'].get('first_pass|corr_left') or N['predictions'].get('corr_left') or {}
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
        S.append('<li class="m"><b>Tray held by the robot</b> (moving-plane fits made on the current staging): ' + '; '.join(
            f'{nm}: EKI {f3(v.get("eki", {}).get("friction"))}, CEM {f3(v.get("cem", {}).get("friction"))}' for nm, v in N['tray_fits'].items())
                 + f' ({len(N["tray_fits"])} of {sum(r.get("status") == "staged" for r in N["tray_staged"])} staged slides fitted, '
                   f'{sum(r.get("status") != "staged" for r in N["tray_staged"])} not evaluated; where EKI and CEM differ see report tray).</li>')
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
        z = np.load(next(f for f in (fdir / 'fits' / 'predictions_first_pass_corr_left.npz', fdir / 'fits' / 'predictions_corr_left.npz') if f.exists()))
        for clip in pr['holdout']:
            sims = {(f'{o.upper()} forecast', ls): (z[f'holdout/{clip}/{o}/t_sim'], z[f'holdout/{clip}/{o}/p_sim']) for o, ls in (('eki', '-'), ('cem', '--'))}
            S.append(f'<p><img src="data:image/png;base64,{throw_figure(z[f"holdout/{clip}/eki/times_obs"], z[f"holdout/{clip}/eki/p_obs"], sims, f"HELD OUT {clip}")}"></p>')
        tm = pr.get('train_from_measured_start') or {}
        if tm:
            se_ = [m['eki']['stop_position_error_mm'] for m in tm.values()]
            S.append(f'<p class="m">The same forecast on the training throws misses the stop by {min(se_):.0f}-{max(se_):.0f} mm (median {np.median(se_):.1f}); from their fitted '
                     f'start states by at most {max(m["eki"]["stop_position_error_mm"] for m in pr["train"].values()):.1f} mm.</p>')
    # stop prediction and mid-slide test (friction --steps predict), per fit and camera
    preds = [(k, v) for k, v in N['predictions'].items() if isinstance(v, dict) and 'stop_prediction' in v]
    if preds:
        S.append('<h2>Stop prediction and mid-slide test (each throw with the other throws\' friction)</h2>')
        S.append(table([dict(fit=k, **{f'stop {a}': b for a, b in (v['stop_prediction']['summary'] or {}).items()}, **{f'mid {a}': b for a, b in (v['mid_slide']['summary'] or {}).items()})
                        for k, v in preds], ['fit', 'stop n', 'stop median_pct', 'stop mean_abs_pct', 'stop p5_pct', 'stop p95_pct', 'stop start_frames', 'mid n', 'mid median_pct',
                                              'mid mean_abs_pct', 'mid path_rms_median_mm']))
        S.append('<p class="r">Stop prediction: start at the first slide frame, speed from the first start_frames frames with the other throws\' friction, one simulation to '
                 'the stop; the error is the simulated stop minus the observed rest along the slide, in % of the slide distance (+ = too far). Mid-slide test: the same '
                 'from the frame nearest to half the slide distance, using the frames up to it only, in % of the remaining distance. Per-throw figures: fits/series/.</p>')
        for k, v in preds:
            rows_ = [dict(clip=c, **{x: s.get(x) for x in ('mu_others', 'travel_obs_mm', 'stop_along_mm', 'travel_error_pct', 'rms_position_mm')},
                          **{f'mid {x}': v['mid_slide']['throws'].get(c, {}).get(x) for x in ('split_frame', 'moving_frames', 'travel_obs_mm', 'stop_along_mm', 'travel_error_pct', 'rms_position_mm')})
                     for c, s in v['stop_prediction']['throws'].items()]
            S.append(f'<p class="small">{k}; not evaluated: {v.get("not_evaluated") or "none"}</p>' + table(rows_, ['clip', 'mu_others', 'travel_obs_mm', 'stop_along_mm', 'travel_error_pct', 'rms_position_mm',
                                                                                                                        'mid split_frame', 'mid moving_frames', 'mid travel_obs_mm', 'mid stop_along_mm', 'mid travel_error_pct', 'mid rms_position_mm']))
    # excluded and usable throws
    S.append('<h2>Throws</h2>' + table([dict(clip=k, source=t['source'], why='; '.join(t['excluded_because'])) for k, t in th.items() if not t['usable']], ['clip', 'source', 'why']))
    S.append(table([t for t in th.values() if t['usable']], ['clip', 'source', 'setting', 'slide_length_mm', 'slide_duration_s', 'slide_plausible', 'window_accepted', 'speed0_m_s',
                                                             'decel_mu', 'decel_mu_se']))
    # trays
    if N['trays']:
        S.append('<h2>Tray clips</h2><p class="small">The whole tray analysis (tray poses, slip onsets, free slides, impacts): pipeline.py report tray.</p>'
                 + table([dict(clip=o['clip'], motion=o['motion'], setting=o['setting'], accepted=o['accepted'], rows=o['rows'], analysis=o.get('analysis'),
                               slips=len(o.get('slips', [])), free_slides=len(o.get('free_slides', []))) for o in N['trays']['clips']],
                         ['clip', 'motion', 'setting', 'rows', 'accepted', 'analysis', 'slips', 'free_slides']))
        S.append(table([dict(clip=o['clip'], onset_s=s_['clock_s'], tilt_deg=s_['tilt_deg'], mu_s=s_.get('mu_s', {}).get('mu_s'), mu_s_pm=s_.get('mu_s', {}).get('total'),
                             usable=s_.get('usable'), not_usable_because='; '.join(s_.get('not_usable_because', [])))
                        for o in N['trays']['clips'] for s_ in o.get('slips', [])], ['clip', 'onset_s', 'tilt_deg', 'mu_s', 'mu_s_pm', 'usable', 'not_usable_because']))
        S.append(table([dict(r, fitted_on_this_staging=r.get('name') in N['tray_fits']) for r in N['tray_staged']],
                       ['clip', 'slide', 'status', 'window_rows', 'slide_samples_in_window', 'fitted_on_this_staging']))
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


# --------------------------------------------------------------------------------------------------------------------- the box on the tray
def tray_check(C):
    """The tray check image of a tray clip (CLIP_FILES tray_check, in analysis/): one tile per row (left | right; long clips every k-th row,
    clips.drawn_rows), a 2x crop around the tray, brightened for viewing only, with the tray mask outline in blue, the box mask in green, the
    depth pixels the floor plane used in yellow (on the plane) and red (off it), and the footprint axis (cyan, 5 cm, toward the handle) and
    floor normal (magenta, 5 cm) drawn from the footprint centroid; labelled with the plane's tilt against base z, inliers / points and the
    residual sigma (NO PLANE in red where the row has none)."""
    import cv2
    from clips import drawn_rows
    from poses import tray_plane
    o, P = C['o'], CFG['friction']['tray']['plane']
    inp, dz = dict(np.load(clip_file(o, 'images'))), np.load(clip_file(o, 'depth'))
    cam = {}
    for v in VIEWS:
        if not clip_file(o, 'tray_planes', v).exists():
            continue
        unpack = lambda key: np.unpackbits(np.load(clip_file(o, key, v))['bits'], axis=1, count=480 * 640).reshape(-1, 480, 640).astype(bool)
        z = np.load(clip_file(o, 'tray_planes', v))
        cam[v] = (unpack('tray_masks'), unpack('masks'), dz[v].astype(np.float32) * float(dz['scale_m_per_unit']),
                  np.array(C['meta']['cameras'][v]['K'], float), np.array(C['meta']['cameras'][v]['W'], float), float(z['shift_mm']))
    half, zoom, font, tiles = 100, 2, cv2.FONT_HERSHEY_SIMPLEX, []
    for i in drawn_rows(C['n']):
        pair = []
        for v in VIEWS:
            if v not in cam:
                pair.append(np.zeros((2 * half * zoom, 2 * half * zoom, 3), np.uint8))
                continue
            tray, box, depth, K, W, shift = cam[v]
            ys, xs = np.nonzero(tray[i] | box[i])
            cx, cy = (int(xs.mean()), int(ys.mean())) if len(xs) else (320, 240)
            cx, cy = min(max(cx, half), 640 - half), min(max(cy, half), 480 - half)
            sl = np.s_[cy - half:cy + half, cx - half:cx + half]
            crop = cv2.resize(cv2.convertScaleAbs(inp[v][i][sl], alpha=2), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
            to_crop = lambda u, w: (int((u - cx + half) * zoom), int((w - cy + half) * zoom))
            r = tray_plane(tray[i], box[i], depth[i], K, W, shift, P, seed=i, pixels=True)
            if 'pixels' in r:
                for u, w, on in zip(*r['pixels']):
                    cv2.circle(crop, to_crop(u, w), 1, (0, 255, 255) if on else (0, 0, 255), -1)
            for mask, colour in ((tray[i], (255, 0, 0)), (box[i], (0, 255, 0))):
                cs, _ = cv2.findContours(cv2.resize(mask[sl].astype(np.uint8), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(crop, cs, -1, colour, 1)
            if 'centroid' in r:
                Wi = np.linalg.inv(W)
                proj = lambda X: (lambda p: (K @ (p / p[2]))[:2])(Wi[:3, :3] @ X + Wi[:3, 3])
                c0 = to_crop(*proj(r['centroid']))
                for vec, colour in ((r['axis'], (255, 255, 0)), (r['normal'], (255, 0, 255))):
                    cv2.arrowedLine(crop, c0, to_crop(*proj(r['centroid'] + 0.05 * vec)), colour, 2, tipLength=0.2)
            text = (f"{v} tilt {np.degrees(np.arccos(r['normal'][2])):.1f} deg, {r['inliers']}/{r['points']} px, sigma {r['sigma_mm']:.1f} mm" if 'normal' in r
                    else f'{v} NO PLANE ({r["points"]} px)')
            cv2.putText(crop, text, (4, crop.shape[0] - 6), font, 0.45, (0, 255, 255) if 'normal' in r else (0, 0, 255), 1)
            pair.append(crop)
        tile = np.hstack(pair)
        cv2.putText(tile, f'{i}: row {C["rows"][i]}  {C["clock"][i]:.3f} s', (4, 14), font, 0.45, (0, 255, 255), 1)
        tiles.append(tile)
    per, (h, w) = 4, tiles[0].shape[:2]
    sheet = np.zeros((-(-len(tiles) // per) * h, per * w, 3), np.uint8)
    for k, t in enumerate(tiles):
        sheet[(k // per) * h:(k // per + 1) * h, (k % per) * w:(k % per + 1) * w] = t
    return write_image(clip_file(o, 'tray_check', make=True), sheet)


def tray_plot(C, o, arr):
    """The tray series of a tray clip (CLIP_FILES tray_plot, in analysis/), against the step_start clock: tray tilt (the tray frame used: robot
    or smoothed left camera, against the effective gravity; each camera's own floor plane; the resting box's tilt), the box in the tray frame
    (in-plane u, v and its lowest point above the floor) and the relative speed, with the slip onset brackets (orange usable for mu_s, grey
    not), the free slides (green, mu_k), the impacts (red) and the motions that end at the edge of the box's own path (magenta). Only valid
    samples (on the floor, inside the tray) are drawn as lines; others are grey dots."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if 'valid' not in arr:
        return None
    t2c = lambda tt: np.interp(tt, arr['t'], arr['clock'])   # capture time -> step_start clock of the clip rows
    x, ok = arr['clock'], arr['valid']
    fig, ax = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    ax[0].plot(x[ok], arr['tilt'][ok], '-', color='k', lw=1.2, label=f"tray ({o['tray_source'].split(':')[0]}), effective gravity")
    for v, col in (('left', 'tab:blue'), ('right', 'tab:orange')):
        if f'{v}_camera_tilt' in arr:
            m = arr[f'{v}_camera_ok']
            ax[0].plot(t2c(arr[f'{v}_camera_t'][m]), arr[f'{v}_camera_tilt'][m], '.', ms=3, color=col, label=f'{v} camera floor plane')
    ax[0].plot(x[ok], arr['tilt_box'][ok], '.', ms=2, color='tab:green', label="the box's own tilt (FoundationPose, its face on the floor)")
    ax[0].set_ylabel('tilt (deg)')
    for k, (lab, col) in enumerate((('u', 'tab:green'), ('v', 'tab:purple'))):
        ax[1].plot(x[ok], arr['uv'][ok, k] * 1000, '.-', ms=3, lw=.8, color=col, label=f'box {lab} in the tray frame')
        ax[1].plot(x[~ok & arr['acc']], arr['uv'][~ok & arr['acc'], k] * 1000, '.', ms=3, color='0.7')
    ax[1].set_ylabel('position (mm)')
    ax[2].plot(x[arr['acc']], arr['low'][arr['acc']] * 1000, '.', ms=3, color='tab:brown', label='lowest box point above the floor')
    ax[2].plot(x, arr['hull_mm'], '-', lw=.8, color='0.5', label='distance inside the hull of all box positions')
    ax[2].axhline(0, color='k', lw=.5)
    ax[2].set_ylabel('mm')
    ax[3].plot(x[ok], arr['speed'][ok], '.-', ms=3, lw=.8, color='k', label='relative speed (local fit)')
    ax[3].plot(x[arr['impact']], arr['speed'][arr['impact']], 'x', color='r', ms=8, mew=2, label='impact (velocity change beyond gravity + friction)')
    ax[3].plot(x[arr['path_edge']], arr['speed'][arr['path_edge']], 'v', color='m', ms=7, label="motion ends at the edge of the box's own path (not tied to the tray outline)")
    ax[3].set_ylabel('m/s')
    for s in o.get('slips', []):
        for a_ in ax:
            a_.axvspan(*s['clock_s'], color='orange' if s['usable'] else '0.6', alpha=.35, lw=0)
        ax[0].annotate(f"mu_s {s['mu_s']['mu_s']:.2f}" + ('' if s['usable'] else ' (not usable)'), (s['clock_s'][1], max(s['tilt_deg'])), fontsize=8,
                       color='darkorange' if s['usable'] else '0.4')
    for f in o.get('free_slides', []):
        for a_ in ax[1:]:
            a_.axvspan(*f['clock_s'], color='green', alpha=.15, lw=0)
        if f.get('mu_k') is not None:
            ax[3].annotate(f"mu_k {f['mu_k']:.2f}", (f['clock_s'][0], 0.02), fontsize=8, color='darkgreen')
    for a_ in ax:
        a_.grid(alpha=.3)
        a_.legend(fontsize=7, loc='upper left')
    ax[3].set_xlabel('step_start clock (s)')
    fig.suptitle(f"{o['clip']} ({o['source']}, {o['motion']}): orange = slip onset bracket usable for mu_s, grey = not usable, green = free slide", fontsize=10)
    fig.tight_layout()
    f = clip_file(C['o'], 'tray_plot', make=True)
    fig.savefig(f, dpi=90)
    plt.close(fig)
    return f


def tray_report(fdir, out, reference=None):
    """The tray report (tray_report.html + tray_report.json in out) from a friction folder's trays.json (friction --steps trays): summary first
    (how many slip onsets are usable for mu_s per holder and their values, mu_k per free slide from rest, robot-held and hand-held; the tray
    tilt accuracy of each method), then per clip the tray pose check (camera against robot, robot clock, tray in the gripper), the slips, free
    slides, the moving-plane SIMPLE fits paired with their slide only when fitted on its staged files, and the time-series plots.
    reference = a stored friction folder (read only) whose tray moving-plane fits and table fit are quoted for comparison. Measured numbers
    and reasoning are kept apart: the notes (decisions, not processed, reasoning) come from out/notes.json when present."""
    from friction import tray_fit_summary
    fdir, out = Path(fdir), Path(out)
    d = json.loads((fdir / 'trays.json').read_text())
    ev = [o for o in d['clips'] if o.get('analysis') == 'evaluated']
    slips = [dict(clip=o['clip'], holder='robot' if o['motion'] == 'robot tray' else 'hand', segment=o.get('segment'), onset_clock_s=s['clock_s'], tilt_deg=s['tilt_deg'],
                  tilt_rate_deg_s=s['tilt_rate_deg_s'], held_tilt_deg=s['held_tilt_deg'], mu_s_lower_bound=s['mu_s_lower_bound'], mu_s=s['mu_s']['mu_s'], pm_total=s['mu_s']['total'],
                  pm_timing=s['mu_s']['timing'], pm_tilt=s['mu_s']['tilt'], tilt_sigma_deg=s['mu_s']['tilt_sigma_deg'],
                  mu_s_from_box_tilt=round(float(np.tan(np.radians(np.mean(s['tilt_box_deg'])))), 3) if s.get('tilt_box_deg') else None,
                  downhill_angle_deg=s['downhill_angle_deg'], tray_accel_m_s2=s['tray_accel_m_s2'], start_from_path_edge_mm=s['start_from_path_edge_mm'],
                  first_in_clip=s['first_in_clip'], usable=s['usable'], not_usable_because='; '.join(s['not_usable_because']))
             for o in ev for s in o['slips']]
    free = [dict(clip=o['clip'], holder='robot' if o['motion'] == 'robot tray' else 'hand', clock_s=f['clock_s'], samples=f['samples'], length_mm=f.get('length_mm'),
                 from_rest=f['from_rest'], ends=f['ends'], tilt_mean_deg=f.get('tilt_mean_deg'), tilt_box_mean_deg=f.get('tilt_box_mean_deg'), downhill_share=f.get('downhill_share'),
                 status=f['status'], mu_k=f.get('mu_k'), pm_total=f.get('mu_k_total'), window=f.get('mu_k_window'), tilt_term=f.get('mu_k_tilt'), fit_scatter=f.get('mu_k_fit_se'),
                 tilt_sigma_deg=f.get('tilt_sigma_deg'), v0_m_s=f.get('v0_m_s'), rms_mm=f.get('rms_mm')) for o in ev for f in o['free_slides']]
    fitted = [f for f in free if f['mu_k'] is not None]
    by = lambda rows, key, holder: summary([r[key] for r in rows if r['holder'] == holder and r[key] is not None])
    usable = [r for r in slips if r['usable']]
    first = [r for r in usable if r['first_in_clip'] and (r['segment'] or '').startswith('slow tilt')]   # the box at rest since the clip start, the tray tilting
    count = {h: dict(onsets=sum(r['holder'] == h for r in slips), usable=sum(r['holder'] == h for r in usable), usable_first_onsets_of_slow_tilts=sum(r['holder'] == h for r in first),
                     not_usable_falling_tilt=sum(r['holder'] == h and 'tilt falls' in r['not_usable_because'] for r in slips),
                     not_usable_below_held=sum(r['holder'] == h and 'had held' in r['not_usable_because'] for r in slips)) for h in ('robot', 'hand')}
    cmp_ = [dict(clip=o['clip'], **{k: c[k] for k in ('view', 'rows', 'tilt_range_deg', 'best_lag_ms', 'axis_offset_deg')},
                 bias_deg=c['tilt_diff_deg']['bias'], median_abs_deg=c['tilt_diff_deg']['median_abs'], p90_abs_deg=c['tilt_diff_deg']['p90_abs'], rms_deg=c['tilt_diff_deg']['rms'],
                 rms_best_lag_deg=c['tilt_diff_at_best_lag_deg']['rms'], normal_angle_median_deg=c['normal_angle_deg']['median'], axis_spread_p90_deg=c['axis_spread_deg']['p90'],
                 tray_in_gripper_median_deg=c['tray_in_gripper_deg']['median'], tray_in_gripper_p90_deg=c['tray_in_gripper_deg']['p90'],
                 first_third_deg=c['tray_in_gripper_deg']['first_third'], last_third_deg=c['tray_in_gripper_deg']['last_third'])
            for o in ev for c in o.get('camera_vs_robot', []) if 'tilt_diff_deg' in c]
    robot = [dict(clip=o['clip'], gripped_s=o.get('gripped_s'), clock_jitter_ms=o.get('robot_clock_jitter_ms'), **{f'read_delay_{k}_ms': v for k, v in (o.get('robot_clock_residual_ms') or {}).items()},
                  reference_spread_mm=o.get('reference_spread_mm'), resting_box_vs_grasp_normal_deg=o.get('grasp_normal_angle_deg')) for o in ev if o['motion'] == 'robot tray']
    hand_sigma = [o['camera_tilt_sigma_deg'] for o in ev if o['motion'] != 'robot tray' and o.get('camera_tilt_sigma_deg') is not None]
    ref = {}
    if reference:
        R = Path(reference)
        ref['tray_moving_plane_fits'] = {f.parent.parent.name: round(float(json.loads(f.read_text())['friction']), 3) for f in sorted((R / 'tray_fit').glob('*/eki/summary.json'))}
        fr = json.loads((R / 'friction_report.json').read_text()) if (R / 'friction_report.json').exists() else {}
        ref['table_first_pass'] = {o: (fr.get('fits', {}).get('first_pass', {}).get(o) or {}).get('friction') for o in ('eki', 'cem')}
        ref['source'] = rel(R)
    sims = []   # the moving-plane SIMPLE fits (floor only, no walls) of the staged robot-held slides from rest, only when fitted on the staged files
    for st in (json.loads((fdir / 'tray_fit' / 'staged.json').read_text()) if (fdir / 'tray_fit' / 'staged.json').exists() else []):
        if st['status'] != 'staged' or 'sha1' not in st:
            continue
        fs = next(o for o in ev if o['clip'] == st['clip'])['free_slides'][st['slide']]
        row = dict(slide=st['name'], clock_s=fs['clock_s'], window_rows=st['window_rows'], mu_k_model_free=fs.get('mu_k'))
        for opt in ('eki', 'cem'):
            r = tray_fit_summary(fdir, st, opt)
            row.update({f'{opt}_friction': round(float(r['friction']), 3), f'{opt}_cost': round(float(r['cost']), 2), f'{opt}_rms_mm': round(r['throws'][0]['rms_position_m'] * 1000, 2)}
                       if r else {f'{opt}_friction': 'not fitted on this staging'})
        sims.append(row)
    pairs = [r for r in sims if isinstance(r.get('eki_friction'), float) and isinstance(r.get('cem_friction'), float)]
    sim_text = (f"{len(pairs)} slides fitted by both: EKI {min(r['eki_friction'] for r in pairs):.2f}-{max(r['eki_friction'] for r in pairs):.2f}, "
                f"CEM {min(r['cem_friction'] for r in pairs):.2f}-{max(r['cem_friction'] for r in pairs):.2f}; CEM's final cost is "
                f"{min(r['cem_cost'] / r['eki_cost'] for r in pairs):.1f}-{max(r['cem_cost'] / r['eki_cost'] for r in pairs):.1f}x EKI's, so where they differ the CEM search did not get "
                f"as far and its value is not a measurement; EKI against the model-free mu_k of the same slide: "
                + ', '.join(f"{r['eki_friction']:.2f} vs {r['mu_k_model_free']}" for r in pairs)) if pairs else 'no tray fit was fitted on the current staging'
    notes = json.loads((out / 'notes.json').read_text()) if (out / 'notes.json').exists() else {}
    N = dict(trays=rel(fdir / 'trays.json'), vertical=d.get('vertical'), camera_tilt_accuracy=d.get('camera_tilt_accuracy'), hand_held_camera_sigma_deg=summary(hand_sigma),
             onset_counts=count, slips=slips, free_slides=free,
             summary=dict(mu_s_usable={h: by(usable, 'mu_s', h) for h in ('robot', 'hand')}, mu_s_first_onsets_of_slow_tilts={h: by(first, 'mu_s', h) for h in ('robot', 'hand')},
                          mu_s_usable_from_box_tilt={h: by(usable, 'mu_s_from_box_tilt', h) for h in ('robot', 'hand')},
                          mu_k_from_rest={h: by([f for f in fitted if f['from_rest']], 'mu_k', h) for h in ('robot', 'hand')},
                          mu_k_other={h: by([f for f in fitted if not f['from_rest']], 'mu_k', h) for h in ('robot', 'hand')},
                          rule='usable onsets: tilt rising through the bracket, not below a tilt the box already held at rest in the clip (tray.held_tol_deg), a plain slide down the '
                               'slope, the box tilt agreeing with the tray tilt, the robot tray not accelerating; the same rule for first onsets and restarts'),
             simulator_fits=sims, simulator_fits_say=sim_text, camera_vs_robot=cmp_, robot_clock=robot,
             clips=[{k: o.get(k) for k in ('clip', 'motion', 'source', 'time_s', 'rows', 'accepted', 'rejected_by_jump_test', 'rejected_no_tray_frame', 'rejected_off_floor', 'rejected_outside_tray',
                                           'analysis', 'tray_source', 'valid_share', 'floor_offset_at_rest_mm', 'camera_tilt_sigma_deg', 'vertical_ambiguity_deg', 'tilt_deg', 'still_max_tilt_deg',
                                           'travel_mm', 'impacts', 'path_edge_stops')}
                    | dict(slips=len(o.get('slips', [])), usable_slips=sum(s['usable'] for s in o.get('slips', [])), free_slides=len(o.get('free_slides', []))) for o in d['clips']],
             reference=ref, notes=notes)
    write_json(out / 'tray_report.json', N)
    S = [f'<h1>Box on the tray: tray poses and friction</h1><p class="small">From {rel(fdir / "trays.json")}. Times: step_start clock of each recording (s). Vertical: '
         f'{d.get("vertical")} (friction.vertical). Friction coefficients are dimensionless; mu_s = tan(tilt at the slip onset); mu_k from the box\'s acceleration along the floor '
         'while it slides freely.</p>']
    S.append('<h2>Summary</h2><p class="small"><span class="m">Green = measured</span>, <span class="r">grey italics = what it means (reasoning, notes.json)</span>.</p><div class="box"><ul>')
    spread = lambda v, what: (f"median {np.median(v):.2f} over {len(v)} {what} (" + (', '.join(f'{x:.2f}' for x in sorted(v)) if len(v) <= 10 else
                              f"p10-p90 {np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f}") + ')') if v else f'no {what}'
    for h in ('robot', 'hand'):
        c = count[h]
        S.append(f"<li class='m'>Tray held by {'the robot' if h == 'robot' else 'hand'}: {c['usable']} of {c['onsets']} slip onsets usable for mu_s "
                 f"({c['not_usable_falling_tilt']} with the tilt falling through the bracket, {c['not_usable_below_held']} below a tilt the box had already held at rest in the clip; "
                 f"a slip can fail several tests): mu_s {spread([r['mu_s'] for r in usable if r['holder'] == h], 'usable onsets')}; kinetic mu_k "
                 f"{spread([f['mu_k'] for f in fitted if f['from_rest'] and f['holder'] == h], 'slides from rest')} "
                 f"(other free slides: {spread([f['mu_k'] for f in fitted if not f['from_rest'] and f['holder'] == h], 'slides')}).</li>")
    if count['hand']['usable'] == 0:
        S.append("<li class='m'><b>The hand-held footage supports no static friction value</b>: no hand-held onset passes the rule (rising tilt, not below a tilt already held).</li>")
    acc = N['camera_tilt_accuracy'] or {}
    hs = N['hand_held_camera_sigma_deg']
    S.append(f"<li class='m'>Tray tilt accuracy: robot-held trays in the air, left camera against the robot: RMS {acc.get('robot_held_camera_tilt_rms_deg')} deg over {acc.get('rows')} rows "
             f"of {acc.get('clips')} clips (not used for the hand-held clips); hand-held clips, each from its own left/right disagreement: "
             f"{'median ' + format(hs['median'], '.1f') + ' deg (' + format(min(hand_sigma), '.1f') + '-' + format(hs['max'], '.1f') + ') over ' + str(hs['n']) + ' clips' if hs else 'not available'}; "
             f"both with the {'/'.join(sorted({format(o['vertical_ambiguity_deg'], '.2f') for o in ev}))} deg vertical ambiguity added.</li>")
    S.append(f"<li class='m'>Moving-plane SIMPLE fits: {sim_text}.</li>")
    if ref:
        S.append(f"<li class='m'>Earlier values ({ref['source']}, read only): tray moving-plane EKI fits {ref['tray_moving_plane_fits']} (made before fits were "
                 f"fingerprinted: not tied to a staged window); table first pass {ref['table_first_pass']}.</li>")
    S += [f"<li class='r'>{x}</li>" for x in notes.get('conclusions', [])]   # what the numbers mean (reasoning, from notes.json)
    S.append('</ul></div>')
    S.append('<h2>Static friction per slip onset</h2>' + table(slips, ['clip', 'holder', 'segment', 'onset_clock_s', 'first_in_clip', 'tilt_deg', 'tilt_rate_deg_s', 'held_tilt_deg',
                                                                     'mu_s_lower_bound', 'mu_s', 'pm_total', 'pm_timing', 'pm_tilt', 'tilt_sigma_deg', 'mu_s_from_box_tilt',
                                                                     'downhill_angle_deg', 'tray_accel_m_s2', 'start_from_path_edge_mm', 'usable', 'not_usable_because']))
    S.append('<p class="small">onset_clock_s = [last sample still at rest, first sample clearly moving]; tilt_deg = the tray tilt (effective gravity) there; held_tilt_deg = the '
             'largest tilt the box held at rest in the clip before the onset (tan of it: mu_s_lower_bound); pm_total = timing and tilt accuracy (method, source spread, vertical) '
             'combined; downhill_angle_deg = angle between the slide direction and the downhill direction; start_from_path_edge_mm = distance from the edge of the box\'s own '
             'path (convex hull of its positions, not the tray outline).</p>')
    S.append('<h2>Kinetic friction per free slide</h2>' + table(free, ['clip', 'holder', 'clock_s', 'samples', 'length_mm', 'from_rest', 'ends', 'tilt_mean_deg', 'tilt_box_mean_deg',
                                                                     'downhill_share', 'status', 'mu_k', 'pm_total', 'window', 'tilt_term', 'fit_scatter', 'tilt_sigma_deg', 'v0_m_s', 'rms_mm']))
    S.append('<p class="small">pm_total = the window (largest change when the first or the last sample is dropped), the tilt term (sec^2 x the tilt accuracy) and the fit scatter '
             '(least-squares standard error under white noise, from a handful of samples: not an uncertainty on its own) in quadrature.</p>')
    if sims:
        S.append('<h2>Moving-plane SIMPLE fits of the robot-held slides from rest (floor only, no walls)</h2>' + table(sims, ['slide', 'clock_s', 'window_rows', 'mu_k_model_free',
                 'eki_friction', 'eki_cost', 'eki_rms_mm', 'cem_friction', 'cem_cost', 'cem_rms_mm']) + f'<p class="small">{sim_text}.</p>')
    S.append('<h2>Tray pose: camera against robot (robot-held clips)</h2>' + table(cmp_, ['clip', 'view', 'rows', 'tilt_range_deg', 'bias_deg', 'median_abs_deg', 'p90_abs_deg', 'rms_deg',
                                                                                       'best_lag_ms', 'rms_best_lag_deg', 'normal_angle_median_deg', 'axis_offset_deg', 'axis_spread_p90_deg',
                                                                                       'tray_in_gripper_median_deg', 'tray_in_gripper_p90_deg', 'first_third_deg', 'last_third_deg']))
    S.append('<p class="small">bias / median_abs / p90_abs / rms: camera floor-plane tilt minus the robot tray tilt at the camera capture times; best_lag_ms: robot shifted later by this '
             'much fits best; axis: footprint axis against the gripper x axis on the floor (offset removed, spread = p90 of what remains); tray_in_gripper: the camera floor '
             'normal in the gripper frame against the resting-box normal (a tray that moves in the gripper drifts here; first / last third of the clip).</p>')
    S.append('<h2>Robot log and clock</h2>' + table(robot, ['clip', 'gripped_s', 'clock_jitter_ms', 'read_delay_p2_ms', 'read_delay_p50_ms', 'read_delay_p98_ms', 'reference_spread_mm',
                                                               'resting_box_vs_grasp_normal_deg']))
    S.append('<h2>Clips</h2>' + table(N['clips'], ['clip', 'motion', 'source', 'time_s', 'rows', 'accepted', 'rejected_by_jump_test', 'rejected_no_tray_frame', 'rejected_off_floor',
                                                  'rejected_outside_tray', 'analysis', 'tray_source', 'valid_share', 'floor_offset_at_rest_mm', 'camera_tilt_sigma_deg', 'vertical_ambiguity_deg', 'tilt_deg',
                                                  'still_max_tilt_deg', 'travel_mm', 'impacts', 'path_edge_stops', 'slips', 'usable_slips', 'free_slides']))
    S.append('<p class="small">rejected_by_jump_test: rows the analysis rejected (position off the line through its neighbours, analysis.a_max_m_s2 moving); rejected_no_tray_frame: '
             'accepted rows without a tray pose (no robot log or grasp; held by hand: no camera floor plane); rejected_off_floor / '
             'rejected_outside_tray: accepted rows whose lowest box point is more than tray.floor_mm from the floor, or whose centre lies outside the camera footprint; '
             'still_max_tilt_deg: the largest tray tilt at which the box was still (held by friction, or by a wall); path_edge_stops: motions that end at the edge of the '
             'box\'s own path.</p>')
    for key, title in (('decisions', 'Decisions taken without the user'), ('reasoning', 'Reasoning and caveats (not measurements)'), ('not_processed', 'Not processed'),
                       ('missing_for_a_wall_model', 'What a simulator fit with walls and lip would need')):
        if notes.get(key):
            S.append(f'<h2>{title}</h2><ul>' + ''.join(f'<li class="r">{x}</li>' for x in notes[key]) + '</ul>')
    S.append('<h2>Time series per clip</h2>')
    for o in ev:
        f = path(o['folder']) / CLIP_FILES['tray_plot']
        if f.exists():
            S.append(f'<h3>{o["clip"]}</h3><p><img src="data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}"></p>')
    (out / 'tray_report.html').write_text(page('Box on the tray', '\n'.join(S)))
    return N
