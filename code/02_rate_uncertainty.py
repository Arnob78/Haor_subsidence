"""How sure is the sinking of Sunamganj? Different surroundings, sizes and periods, resampled seasons, and the same measure at other settlements."""
import csv, numpy as np, config as c
O = c.out(__file__); rng = np.random.default_rng(c.SEED); Z = {t: dict(np.load(f'{c.S1_MOVE}/{t}_movement.npz')) for t in c.TRACKS}
def rel(z, x0, y0, rad=1500, r1=2500, r2=8000):
    d = np.hypot(z['x'] - x0, z['y'] - y0); i, j = d < rad, (d > r1) & (d < r2); return (None if i.sum() < 20 or j.sum() < 100 else np.median(z['series_los'][i], 0) - np.median(z['series_los'][j], 0)), int(i.sum())
def slope(z, s, k=None): t = z['days'] / 365.25; k = slice(None) if k is None else k; return np.polyfit(t[k], s[k], 1)[0]
rows = []
for name, p in (('Sunamganj', c.SUNAMGANJ), ('Jamalganj', c.JAMALGANJ)):
    x0, y0 = c.xy(*p); lo = {}
    for t, z in Z.items():
        cosi = np.cos(np.radians(z['incidence'])); s, n = rel(z, x0, y0); v = slope(z, s) / cosi; lo[t] = v * cosi
        season = np.array([int(d[:4]) + (d[4:6] in ('11', '12')) for d in z['dates']]); u = np.unique(season); B = []
        for _ in range(1000): B.append(slope(z, s, np.concatenate([np.where(season == q)[0] for q in rng.choice(u, len(u))])) / cosi)
        alt = {f'{a}-{b_}-{r_}': slope(z, rel(z, x0, y0, r_, a, b_)[0]) / cosi for r_ in (1000, 1500, 2000) for a, b_ in ((2500, 6000), (2500, 8000), (3000, 10000), (4000, 12000))}
        per = {q: slope(z, s, (z['dates'] >= q)) / cosi for q in ('2017', '2020')}; early = slope(z, s, z['dates'] < '2021') / cosi; tt = z['days'] / 365.25; f = np.polyfit(tt, s, 1); left = (s - np.polyval(f, tt)) / cosi
        print(name, t, f'cells {n}; rate {v:.2f} mm/yr; 95% from resampled seasons {np.percentile(B, 2.5):.2f} to {np.percentile(B, 97.5):.2f}; other surroundings and sizes {min(alt.values()):.2f} to {max(alt.values()):.2f}; since 2017 {per["2017"]:.2f}, since 2020 {per["2020"]:.2f}, before 2021 {early:.2f}; scatter {left.std():.1f} mm; total {v * tt[-1]:.0f} mm in {tt[-1]:.1f} years')
        rows.append([name, t, n, v, np.percentile(B, 2.5), np.percentile(B, 97.5), min(alt.values()), max(alt.values()), per['2017'], per['2020'], early, left.std()])
    A = np.array([Z[t]['los'][[2, 0]] for t in c.TRACKS]); ue = np.linalg.solve(A, [lo[t] for t in c.TRACKS]); print(name, 'separated: up %.2f, east %.2f mm/yr (north-south movement assumed zero); north sensitivities' % tuple(ue), [round(float(Z[t]['los'][1]), 2) for t in c.TRACKS])
    np.savez(f'{O}/{name}.npz', **{f'{t}_{k}': v for t, z in Z.items() for k, v in (('dates', z['dates']), ('series', rel(z, x0, y0)[0] / np.cos(np.radians(z['incidence']))))})
csv.writer(open(f'{O}/rates.csv', 'w')).writerows([['place', 'track', 'cells', 'rate', 'low95', 'high95', 'alt_min', 'alt_max', 'since2017', 'since2020', 'before2021', 'scatter_mm']] + rows)
# the same measure at every other settlement: is Sunamganj unusual?
z = Z['T150D']; q = []; sx, sy = c.xy(*c.SUNAMGANJ); cand = np.c_[z['x'], z['y']][rng.permutation(len(z['x']))]; got = []
for x0, y0 in cand:
    if np.hypot(x0 - sx, y0 - sy) < 4000 or any(np.hypot(x0 - a, y0 - b_) < 2000 for a, b_ in got): continue
    r = [rel(Z[t], x0, y0, 1500) for t in c.TRACKS]
    if any(v[0] is None for v in r): continue
    got.append((x0, y0)); q.append([slope(Z[t], r[i][0]) / np.cos(np.radians(Z[t]['incidence'])) for i, t in enumerate(c.TRACKS)])
q = np.array(q); np.savez(f'{O}/other_places.npz', rate=q, xy=np.array(got)); d = q[:, 0] - q[:, 1]
print('other places', len(q), 'spread T041 %.2f T150 %.2f; correlation %.2f; difference between tracks SD %.2f; average of both SD %.2f; as low as Sunamganj on both: %d' % (*q.std(0), np.corrcoef(q.T)[0, 1], d.std(), q.mean(1).std(), (q.max(1) < -2.3).sum()))
# NISAR at the same place
for t in ('T069', 'T091'):
    n = np.load(f'{c.NISAR}/{t}_clean.npz'); g = np.load(f'{c.NISAR}/grid.npz'); X, Y = np.meshgrid(g['x'], g['y'])
    for name, p in (('Sunamganj', c.SUNAMGANJ), ('Jamalganj', c.JAMALGANJ)):
        x0, y0 = c.xy(*p); r = np.hypot(X - x0, Y - y0); s = []
        for v, k in zip(n['v'], n['coh']): m = np.isfinite(v) & (k > .4); a, b_ = m & (r < 1500), m & (r > 2500) & (r < 8000); s.append((np.median(v[a]) - np.median(v[b_])) * 10 if a.sum() > 20 and b_.sum() > 100 else np.nan)
        s = np.array(s); print('NISAR', t, name, 'mm per pair', np.round(s, 1).tolist(), 'pairs used %d, sum %.1f, scatter per pair %.1f mm' % (np.isfinite(s).sum(), np.nansum(s), np.nanstd(s)))
