"""STEP 4 (GPU): find the cells that stay steady for years and extract their radar phase on every date.

usage:   python 4_phase_history_gpu.py [T041A T150D]
input:   settings.GEOCODED/<piece>/*.h5
output:  settings.RESULTS/<track>_phase_history.npz

How: for each 40 m cell all dates are compared with all other dates (a coherence matrix). Its strongest
eigenvector is the phase history that fits all pairs together. 'quality' says how well it fits the pairs that
are at least LONG_PAIR_DAYS apart, so fields that only look good for a few weeks are rejected.
"""
import sys, glob, re, os, time, datetime as dt
from concurrent.futures import ProcessPoolExecutor
import numpy as np, h5py, cupy as cp
import settings as S

def read_image(files):
    """One date as a full image; later pieces only fill what the first piece does not cover."""
    img = None
    for f in files:
        with h5py.File(f) as h: z = np.nan_to_num(h['data/VV'][:])
        if img is None: img = z
        else: e = img == 0; img[e] = z[e]
    return img

def read_orbit(f):
    """Satellite position and speed around the time of the image."""
    with h5py.File(f) as h:
        o = h['metadata/orbit']; return np.c_[tuple(o[k][:] for k in ('time', 'position_x', 'position_y', 'position_z', 'velocity_x', 'velocity_y', 'velocity_z'))]

def closest(orbit, p):
    """Satellite position when it is closest to ground point p."""
    t = np.linspace(orbit[0, 0], orbit[-1, 0], 20001); t0 = orbit[:, 0].mean(); s = np.ptp(orbit[:, 0]) / 2
    xyz = np.stack([np.polyval(np.polyfit((orbit[:, 0] - t0) / s, orbit[:, k], 7), (t - t0) / s) for k in (1, 2, 3)], 1)
    i = np.linalg.norm(xyz - p, axis=1).argmin(); return xyz[i], xyz[min(i + 1, len(t) - 1)] - xyz[i - 1]

def main(track):
    t0 = time.time(); have = {}
    for p in S.TRACKS[track]:
        for f in glob.glob(f'{S.GEOCODED}/{p}/*.h5'): have.setdefault(re.search(r'_(\d{8})\.h5', f)[1], []).append(f)
    full = max(map(len, have.values())); dates = sorted(d for d in have if len(have[d]) == full); files = [have[d] for d in dates]; n = len(dates)
    print(f'{track}: {n} dates {dates[0]}-{dates[-1]}; skipped because a piece is missing: {sorted(set(have) - set(dates))}', flush=True)
    with h5py.File(files[0][0]) as h: x, y = h['data/x_coordinates'][:], h['data/y_coordinates'][:]
    stack = np.empty((n, len(y), len(x)), 'c8')
    with ProcessPoolExecutor(int(os.environ.get('READERS', 8))) as e:
        for i, z in enumerate(e.map(read_image, files)): stack[i] = z
    print(f'  images read in {time.time() - t0:.0f} s', flush=True)

    # distance between orbits (perpendicular baseline), needed to separate height errors from movement
    from pyproj import Transformer
    cx, cy = x[len(x) // 2], y[len(y) // 2]; lon, lat = Transformer.from_crs(32646, 4326, always_xy=True).transform(cx, cy)
    P = np.array(Transformer.from_crs(4979, 4978, always_xy=True).transform(lon, lat, -41.)); up = np.array([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))])
    east = np.array([-np.sin(np.radians(lon)), np.cos(np.radians(lon)), 0]); north = np.cross(up, east)
    pos = [closest(read_orbit(f[0]), P) for f in files]; mid = n // 2; look = P - pos[mid][0]; R = np.linalg.norm(look); look /= R
    v = pos[mid][1] / np.linalg.norm(pos[mid][1]); perp = np.cross(look, v); perp /= np.linalg.norm(perp)
    bperp = np.array([(q[0] - pos[mid][0]) @ perp for q in pos]); inc = np.degrees(np.arccos(-look @ up)); los = np.array([-look @ east, -look @ north, -look @ up])

    days = np.array([(dt.datetime.strptime(d, '%Y%m%d') - dt.datetime.strptime(dates[0], '%Y%m%d')).days for d in dates])
    far = cp.asarray(np.triu(abs(days[:, None] - days[None]) >= S.LONG_PAIR_DAYS))
    (sy, sx), (wy, wx) = S.STEP, S.WINDOW; rows = np.arange(0, len(y) - wy + 1, sy); cols = np.arange(0, len(x) - wx + 1, sx)
    quality = np.zeros((len(rows), len(cols)), 'f4'); far_coh = quality.copy(); keep_ph, keep_ij, keep_w = [], [], []
    for r, r0 in enumerate(rows):
        b = cp.asarray(stack[:, r0:r0 + wy]); b = cp.lib.stride_tricks.sliding_window_view(b, wx, axis=2)[:, :, ::sx]          # date, row, cell, column
        a = b.transpose(2, 0, 1, 3).reshape(len(cols), n, -1); good = cp.where((abs(a) > 0).all((1, 2)))[0]
        for k in range(0, len(good), 400):
            g = good[k:k + 400]; c = a[g]; c = c / cp.sqrt((abs(c)**2).sum(2, keepdims=True)); C = c @ c.conj().transpose(0, 2, 1); m = abs(C)
            fc = (m * far).sum((1, 2)) / far.sum(); far_coh[r, g.get()] = fc.get(); s = cp.where(fc > S.NOISE_COHERENCE)[0]                # clearly above noise
            if not len(s): continue
            C, m, g = C[s], m[s], g[s]; w = cp.clip(m - S.NOISE_COHERENCE, 0, None); H = C / cp.maximum(m, 1e-6) * w
            _, vec = cp.linalg.eigh(H); ph = cp.exp(1j * cp.angle(vec[:, :, -1])); fit = (C / cp.maximum(m, 1e-6)) * ph.conj()[:, :, None] * ph[:, None, :]
            q = (fit.real * w * far).sum((1, 2)) / cp.maximum((w * far).sum((1, 2)), 1e-6); quality[r, g.get()] = q.get(); ok = q > S.MIN_QUALITY
            # how well each single date fits (used to find bad dates)
            dq = (fit.real * w).sum(2) / cp.maximum(w.sum(2), 1e-6)
            keep_ph.append(cp.angle(ph * ph[:, mid:mid + 1].conj())[ok].get().astype('f4')); keep_w.append(dq[ok].get().astype('f4')); keep_ij.append(np.c_[np.full(int(ok.sum()), r), g[ok].get()])
    ij = np.concatenate(keep_ij); os.makedirs(S.RESULTS, exist_ok=True)
    np.savez(f'{S.RESULTS}/{track}_phase_history.npz', phase=np.concatenate(keep_ph), date_fit=np.concatenate(keep_w), ij=ij, x=x[cols] + (x[1] - x[0]) * (wx - 1) / 2, y=y[rows] + (y[1] - y[0]) * (wy - 1) / 2,
             quality=quality, long_coherence=far_coh, dates=np.array(dates), days=days, bperp=bperp, incidence=inc, los=los, distance=R)
    print(f'  {len(ij)} steady cells of {int((far_coh > 0).sum())}; look angle {inc:.1f} deg; orbit distances {bperp.min():.0f} to {bperp.max():.0f} m; {time.time() - t0:.0f} s', flush=True)

if __name__ == '__main__':
    for t in sys.argv[1:] or S.TRACKS: main(t)
