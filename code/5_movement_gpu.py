"""STEP 5 (GPU): turn the phase histories into movement (mm/year) and a movement history for every steady cell.

usage:   python 5_movement_gpu.py [T041A T150D]
input:   settings.RESULTS/<track>_phase_history.npz      (step 4)
output:  settings.RESULTS/<track>_movement.npz

How: 1. Neighbouring cells are linked. The difference between two neighbours is almost free of atmosphere.
     2. For each link the GPU tries every rate and height error and keeps the best one.
     3. All good links are joined into one map, so each cell gets a rate relative to the others.
     4. What is left over is split into atmosphere (smooth on the map, random in time) and real changes.
Sign: + = towards the satellite (up), - = away (down). All rates are RELATIVE to the middle value of all cells.
"""
import sys, time
import numpy as np, cupy as cp
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix, diags
import cupyx.scipy.sparse as csparse
from scipy.sparse.csgraph import connected_components
import settings as S

MM = S.WAVELENGTH / 4 / np.pi * 1000          # millimetres of movement for one radian

def best_rate_and_height(d, years, kh, w):
    """d: phase differences (links x dates). Returns rate (rad/year), height error (m) and link coherence."""
    rates = cp.linspace(-S.RATE_LIMIT, S.RATE_LIMIT, 161) / MM; hs = cp.linspace(-S.HEIGHT_LIMIT, S.HEIGHT_LIMIT, 81)
    yr, k, w = cp.asarray(years), cp.asarray(kh), cp.asarray(w / w.sum()); rr, hh = (a.ravel() for a in cp.meshgrid(rates, hs, indexing='ij'))
    M = cp.exp(-1j * (rr[:, None] * yr + hh[:, None] * k)).astype('c8') * w.astype('f4'); out = []
    A = cp.stack([cp.ones_like(yr), yr, k], 1); sw = cp.sqrt(w)[:, None]; pin = cp.linalg.pinv(A * sw) * sw.T
    for i in range(0, len(d), 4000):
        p = cp.asarray(d[i:i + 4000]); z = cp.exp(1j * p).astype('c8'); g = abs(z @ M.T); j = g.argmax(1); r, h = rr[j], hh[j]
        for _ in range(3):                                            # fine adjustment around the best trial value
            m = r[:, None] * yr + h[:, None] * k; e = z * cp.exp(-1j * m); c = cp.angle((e * w).sum(1)); u = cp.angle(e * cp.exp(-1j * c)[:, None]); s = u @ pin.T; r, h = r + s[:, 1], h + s[:, 2]
        q = abs((z * cp.exp(-1j * (r[:, None] * yr + h[:, None] * k)) * w).sum(1)); out.append(cp.stack([r, h, q], 1).get())
    return np.concatenate(out).T

def join(a, b, val, w, n):
    """Weighted least squares on the GPU: values of cells from the differences val = value(b) - value(a). First cell = 0.
    Solved by conjugate gradients for all columns (dates) together."""
    a, b, w, val = cp.asarray(a), cp.asarray(b), cp.asarray(w, 'f8'), cp.asarray(val, 'f8')
    N = csparse.coo_matrix((cp.r_[-w, -w], (cp.r_[a, b], cp.r_[b, a])), (n, n)).tocsr(); diag = (cp.bincount(a, w, n) + cp.bincount(b, w, n))[:, None]
    k = cp.arange(len(a)); Dt = csparse.coo_matrix((cp.r_[w, -w], (cp.r_[b, a], cp.r_[k, k])), (n, len(a))).tocsr(); r = Dt @ val; size0 = cp.sqrt((r**2).sum(0)) + 1e-30
    x = cp.zeros_like(r); z = r / diag; p = z.copy(); rz = (r * z).sum(0)
    for step in range(3000):
        q = diag * p + N @ p; al = rz / cp.maximum((p * q).sum(0), 1e-300); x += al * p; r -= al * q
        if step % 20 == 19 and float((cp.sqrt((r**2).sum(0)) / size0).max()) < 1e-7: break
        z = r / diag; new = (r * z).sum(0); p = z + new / cp.maximum(rz, 1e-300) * p; rz = new
    else: print('  WARNING: joining the links did not converge')
    return (x - x[:1]).get()

def solve(phase, date_fit, xy, days, bperp, incidence, distance, quality, verbose=True):
    years = (days - days.mean()) / 365.25; kh = 4 * np.pi / S.WAVELENGTH * bperp / (distance * np.sin(np.radians(incidence))); kh = kh - kh.mean()
    date_w = np.clip(np.median(date_fit, 0), .05, 1)**2; n = len(phase); say = print if verbose else (lambda *a, **k: None)
    # first remove poor cells: a steady cell must agree with at least two cells nearby (85 m or more away, so they share no pixels)
    d, nb = cKDTree(xy).query(xy, k=13); a, b = np.repeat(np.arange(n), 12), nb[:, 1:].ravel(); k = (d[:, 1:].ravel() > 85) & (d[:, 1:].ravel() < 1500); a, b = a[k], b[k]
    c = best_rate_and_height(phase[b] - phase[a], years, kh, date_w)[2]; best = np.zeros(n); np.maximum.at(best, a, c); good = np.where((best > S.MIN_CELL_COHERENCE) & (np.bincount(a[c > S.MIN_LINK_COHERENCE], minlength=n) >= 2))[0]
    say(f'  {len(good)} of {n} cells agree with their neighbours'); phase, xy, n0, n = phase[good], xy[good], n, len(good)
    t = Delaunay(xy).simplices; e = np.unique(np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1), axis=0)
    near = cKDTree(xy).query(xy, k=9)[1]; e = np.unique(np.r_[e, np.sort(np.c_[np.repeat(near[:, 0], 8), near[:, 1:].ravel()], 1)], axis=0)
    rng = np.random.default_rng(0); far = cKDTree(xy).query_ball_point(xy, S.MAX_LINK_M); pick = [(i, j) for i, f in enumerate(far) for j in rng.choice(f, min(S.EXTRA_LINKS, len(f)), replace=False)]; pick = np.sort(np.array(pick), 1)
    pick = pick[np.hypot(*(xy[pick[:, 0]] - xy[pick[:, 1]]).T) > 300]; e = np.unique(np.r_[e, pick], axis=0)
    pairs = cKDTree(xy).query_pairs(250, output_type='ndarray'); village = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (n, n)), directed=False)[1]
    L = np.hypot(*(xy[e[:, 0]] - xy[e[:, 1]]).T); e = e[(L < S.MAX_LINK_M) & (L > 0)]
    r, h, q = best_rate_and_height(phase[e[:, 1]] - phase[e[:, 0]], years, kh, date_w); g = (q > S.MIN_LINK_COHERENCE) & (abs(r) * MM < S.RATE_LIMIT + 1) & (abs(h) < S.HEIGHT_LIMIT); say(f'  {len(e)} links, {g.mean():.0%} good')
    e, r, h, q = e[g], r[g], h[g], q[g]
    for _ in range(25):                                               # drop links that disagree with the rest, keep the largest connected group
        lab = connected_components(coo_matrix((np.ones(len(e)), e.T), (n, n)), directed=False)[1]; big = np.bincount(lab).argmax(); use = lab[e[:, 0]] == big; e, r, h, q = e[use], r[use], h[use], q[use]
        cells = np.unique(e); idx = np.full(n, -1); idx[cells] = np.arange(len(cells)); a, b = idx[e[:, 0]], idx[e[:, 1]]; w = q**2
        for _ in range(5):                                            # links that do not fit get less and less weight, so they cannot pull good ones away
            sol = join(a, b, np.c_[r, h], w, len(cells)); mis = np.c_[r, h] - (sol[b] - sol[a]); size = np.hypot(mis[:, 0] * MM / 1.0, mis[:, 1] / 3.0); w = q**2 / np.maximum(size, .3)
        bad = size > 3
        va, vb = village[e[:, 0]], village[e[:, 1]]; out = (va != vb) & ~bad; ties = np.bincount(va[out], minlength=n) + np.bincount(vb[out], minlength=n); biggest = np.bincount(village[cells]).argmax()
        loose = (ties < S.MIN_VILLAGE_LINKS) & (np.arange(n) != biggest); bad |= loose[va] | loose[vb]                                  # villages that are not firmly tied to the others
        if not bad.any(): break
        keep = ~bad; e, r, h, q = e[keep], r[keep], h[keep], q[keep]
    say(f'  {len(cells)} of {n} cells joined in one map; links dropped as contradictory in last round: {int(bad.sum())}')
    rate, height = sol.T; ph = phase[cells]; model = rate[:, None] * years + height[:, None] * kh; left = np.angle(np.exp(1j * (ph - model)))
    d = np.angle(np.exp(1j * (left[b] - left[a]))); res = join(a, b, d, q**2, len(cells)); res -= np.median(res, 0)
    closure = np.mean(abs(d - (res[b] - res[a])) > np.pi, 0)          # share of links with a wrong whole cycle, per date
    # atmosphere: smooth over 2 km on the map, and not following the neighbouring dates in time
    x = xy[cells]; tree = cKDTree(x); T = tree.sparse_distance_matrix(tree, 4000, output_type='coo_matrix'); K = coo_matrix((np.exp(-.5 * (T.data / 2000)**2), (T.row, T.col)), T.shape).tocsr() + diags(np.ones(len(x))); sm = np.asarray(K @ res) / np.asarray(K.sum(1)).reshape(-1, 1)
    G = np.exp(-.5 * ((days[:, None] - days[None]) / 120.)**2) * date_w; slow = sm @ (G / G.sum(1, keepdims=True)).T; atmosphere = sm - slow; clean = res - atmosphere
    # final straight-line fit with an error that allows for each date having its own shared error
    A = np.c_[np.ones(len(days)), years, kh]; W = date_w; N = np.linalg.inv((A * W[:, None]).T @ A); fit = clean @ (A * W[:, None]) @ N; e2 = clean - fit @ A.T; noise = np.sqrt((W * e2**2).sum(1) / W.sum() * len(days) / (len(days) - 3)); rate = rate + fit[:, 1]; height = height + fit[:, 2]
    err = noise * np.sqrt(np.einsum('i,ij,j->', (N[1] @ (A * W[:, None]).T), np.eye(len(days)), (N[1] @ (A * W[:, None]).T)))
    err = np.hypot(err, np.sqrt((date_w * atmosphere**2).sum(1) / date_w.sum()) / np.sqrt((date_w * years**2).sum() / date_w.mean()))      # the atmosphere also disturbs the rate
    series = clean - fit[:, [2]] * kh + sol[:, [0]] * years; mid = np.median(rate); rate -= mid; series = series - mid * years; series -= series[:, :1]
    return dict(cells=good[cells], rate_los=rate * MM, rate_error=err * MM, height=height, noise_mm=noise * MM, series_los=series * MM, atmosphere_mm=atmosphere * MM, cycle_errors=closure, date_weight=date_w, link_count=len(e))

def main(track):
    t0 = time.time(); z = np.load(f'{S.RESULTS}/{track}_phase_history.npz'); ij = z['ij']; xy = np.c_[z['x'][ij[:, 1]], z['y'][ij[:, 0]]]; print(f'{track}: {len(ij)} cells, {len(z["days"])} dates', flush=True)
    o = solve(z['phase'], z['date_fit'], xy, z['days'].astype(float), z['bperp'], float(z['incidence']), float(z['distance']), None); c = o['cells']
    np.savez(f'{S.RESULTS}/{track}_movement.npz', x=xy[c, 0], y=xy[c, 1], ij=ij[c], quality=z['quality'][ij[c, 0], ij[c, 1]], dates=z['dates'], days=z['days'], incidence=z['incidence'], los=z['los'], bperp=z['bperp'], **o)
    print(f'  rate along the look direction: spread {1.48 * np.median(abs(o["rate_los"])):.2f} mm/year, 5-95% {np.percentile(o["rate_los"], 5):.1f} to {np.percentile(o["rate_los"], 95):.1f}; typical error {np.median(o["rate_error"]):.2f} mm/year; noise {np.median(o["noise_mm"]):.1f} mm')
    b = np.where(o['cycle_errors'] > .01)[0]; print(f'  dates with more than 1% cycle errors: {len(b)} of {len(z["days"])}, worst', [(str(z['dates'][i]), f"{o['cycle_errors'][i]:.0%}") for i in np.argsort(-o['cycle_errors'])[:3]]); print(f'  {time.time() - t0:.0f} s', flush=True)

if __name__ == '__main__':
    for t in sys.argv[1:] or S.TRACKS: main(t)
