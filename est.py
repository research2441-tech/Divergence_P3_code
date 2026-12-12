"""est.py - estimators of Paper 3: asymmetry indices, crank-angle coupling index, noise-corrected transfer entropy
with a time-reversal test, divergence states, onset lead of oxygenation versus EMG asymmetry, dominance battery."""
import numpy as np
from nmsim import B, EMD

# ---------------------------------------------------------------- asymmetry indices
def act_asym(emg, muscles=None):
    """per-electrode-pair log ratio of the summed envelopes (D over N): (2, cycles, bins), and the cycle index.
    muscles: indices of the muscles entering the composite (default all nine)"""
    sel = slice(None) if muscles is None else list(muscles)
    ED, EN = emg["D"][:, :, sel].sum(2), emg["N"][:, :, sel].sum(2)   # (2, C, B)
    xb = np.log(ED) - np.log(EN)
    xc = np.log(ED.sum(2)) - np.log(EN.sum(2))                    # (2, C) whole-cycle activation asymmetry
    return xb, xc


def force_asym(F):
    """crank-angle effective-force asymmetry normalised by the mean resultant, and the whole-cycle power index"""
    ftD, ftN = F["D"][0], F["N"][0]
    R = 0.5 * (np.sqrt((F["D"] ** 2).sum(0)) + np.sqrt((F["N"] ** 2).sum(0))).mean(0)     # (B,)
    yb = (ftD - ftN) / R[None]
    yc = (ftD.sum(1) - ftN.sum(1)) / (ftD.sum(1) + ftN.sum(1))
    return yb, yc


def effectiveness(F, leg):
    ft, fn, fml = F[leg]
    return ft.sum() / np.sqrt(ft ** 2 + fn ** 2 + fml ** 2).sum()


# ---------------------------------------------------------------- cross-modal coupling index
def window_profiles(xb_pairs, yb):
    """window means of the crank-angle activation and force asymmetry, and the noise variance of the activation
    mean per bin (split-pair disagreement divided by 4 and by the number of cycles)"""
    C = xb_pairs.shape[1]
    return (xb_pairs.mean(0).mean(0), yb.mean(0),
            np.var(xb_pairs[0] - xb_pairs[1], axis=0, ddof=1) / 4.0 / C)


def coupling(X, Y, NV, delay=EMD, correct=True, rel_floor=0.1):
    """cross-modal coupling index at each crank bin: slope (and correlation) of the window-mean force asymmetry at
    bin b on the window-mean activation asymmetry at bin b - delay, across the windows of one test.
    X, Y: (windows, B); NV: (windows, B) noise variance of X. With correct=True the slope is disattenuated
    by removing the mean noise variance from the between-window variance of X (regression-dilution correction)."""
    Xs = np.roll(X, delay, axis=1); nv = np.roll(NV, delay, axis=1).mean(0)
    xc = Xs - Xs.mean(0); yc = Y - Y.mean(0)
    n = len(X)
    cov = (xc * yc).sum(0) / (n - 1)
    vx = xc.var(0, ddof=1); vy = yc.var(0, ddof=1)
    rel = np.clip((vx - nv) / vx, rel_floor, 1.0) if correct else np.ones_like(vx)
    return cov / (vx * rel), cov / np.sqrt(vx * rel * vy), rel


def coupling_truth(X_true, Y_true, delay=EMD):
    """truth: the same index computed from the noise-free activation asymmetry (drive asymmetry plus the window mean
    of its fast fluctuation) and the force asymmetry of the noise-free forces"""
    return coupling(X_true, Y_true, np.zeros_like(X_true), delay, correct=False)[:2]


# ---------------------------------------------------------------- transfer entropy (Gaussian) from autocovariances
def autocov(X, L):
    """X: list of (2, T) residual segments; returns G[k] = E[x_t x_{t-k}^T], k = 0..L, pooled over segments"""
    G = np.zeros((L + 1, 2, 2)); n = 0
    for S in X:
        S = S - S.mean(1, keepdims=True)
        T = S.shape[1]
        for k in range(L + 1):
            G[k] += S[:, k:] @ S[:, :T - k].T
        n += T
    return G / n


def _resid_var(G, target, pred, p):
    """residual variance of series `target` regressed on lags 1..p of the series in `pred` (Yule-Walker)"""
    idx = [(j, k) for k in range(1, p + 1) for j in pred]
    m = len(idx)
    R = np.empty((m, m)); r = np.empty(m)
    for a, (ja, ka) in enumerate(idx):
        r[a] = G[ka][target, ja]
        for b_, (jb, kb) in enumerate(idx):
            d = kb - ka
            R[a, b_] = G[d][ja, jb] if d >= 0 else G[-d][jb, ja]
    beta = np.linalg.solve(R + 1e-9 * np.eye(m), r)
    return G[0][target, target] - beta @ r


def te_pair(G, p):
    """TE x->y and y->x (nats) for the 2-variable autocovariance sequence G (index 0 = x, 1 = y)"""
    f = lambda a, b: 0.5 * np.log(max(a, 1e-12) / max(b, 1e-12))
    txy = f(_resid_var(G, 1, [1], p), _resid_var(G, 1, [0, 1], p))
    tyx = f(_resid_var(G, 0, [0], p), _resid_var(G, 0, [0, 1], p))
    return txy, tyx


def flow(segs, noise=(0.0, 0.0), p=8, reverse_test=True):
    """net information flow x->y minus y->x; with reverse_test, the time-reversed net is subtracted (half the
    difference), which cancels flow that is produced by asymmetric measurement noise or instantaneous mixing"""
    G = autocov(segs, p)
    nz = np.minimum(np.asarray(noise, float), 0.9 * np.diag(G[0]))  # never remove more than 90% of the variance
    G[0] = G[0] - np.diag(nz)
    txy, tyx = te_pair(G, p)
    net = txy - tyx
    if not reverse_test:
        return net, txy, tyx
    Gr = np.array([g.T for g in G])                               # autocovariance of the time-reversed series
    rxy, ryx = te_pair(Gr, p)
    return 0.5 * (net - (rxy - ryx)), txy, tyx


def residual_segments(xb_pairs, yb):
    """bin-level residual series (cycle template removed) of the activation and force asymmetry in one window"""
    x = xb_pairs.mean(0); x = x - x.mean(0)
    y = yb - yb.mean(0)
    return np.stack([x.ravel(), y.ravel()])


def flow_decision(windows_segs, noise, p=8, reverse_test=True, z=1.96):
    """window-jackknife z score of the (reversal-differenced) net flow; returns +1 neural-led, -1 mechanical-led, 0"""
    n = len(windows_segs)
    est = flow(windows_segs, noise, p, reverse_test)[0]
    jk = np.array([flow(windows_segs[:i] + windows_segs[i + 1:], noise, p, reverse_test)[0] for i in range(n)])
    se = np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
    zz = est / max(se, 1e-12)
    return (1 if zz > z else -1 if zz < -z else 0), est, zz


# ---------------------------------------------------------------- divergence states
def divergence(a, fa, sa, sf, span=8, z=1.645, test=True):
    """a, fa: window means of activation and force asymmetry; sa, sf: their standard errors.
    A window is divergent when, over the span ending there, the magnitude of activation asymmetry falls and the
    magnitude of force asymmetry rises; with test=True both slopes must pass a one-sided z test."""
    n = len(a); flag = np.zeros(n, bool)
    t = np.arange(span, dtype=float); tc = t - t.mean()
    for w in range(span - 1, n):
        sl = slice(w - span + 1, w + 1)
        oa, of = np.sign(a[sl].mean()), np.sign(fa[sl].mean())
        ba = oa * (tc @ a[sl]) / (tc @ tc); bf = of * (tc @ fa[sl]) / (tc @ tc)
        if not test:
            flag[w] = (ba < 0) and (bf > 0)
            continue
        ra = a[sl] - (a[sl].mean() + oa * ba * tc); rf = fa[sl] - (fa[sl].mean() + of * bf * tc)
        va = max(ra.var(ddof=2), (sa[sl] ** 2).mean()); vf = max(rf.var(ddof=2), (sf[sl] ** 2).mean())
        sea = np.sqrt(va / (tc @ tc)); sef = np.sqrt(vf / (tc @ tc))
        flag[w] = (ba / sea < -z) and (bf / sef > z)
    return flag


def divergence_truth(A, FAI, span=8, ea=0.0012, ef=0.0006):
    n = len(A); flag = np.zeros(n, bool)
    t = np.arange(span, dtype=float); tc = t - t.mean()
    for w in range(span - 1, n):
        sl = slice(w - span + 1, w + 1)
        ba = np.sign(A[sl].mean()) * (tc @ A[sl]) / (tc @ tc)
        bf = np.sign(FAI[sl].mean()) * (tc @ FAI[sl]) / (tc @ tc)
        flag[w] = (ba < -ea) and (bf > ef)
    return flag


# ---------------------------------------------------------------- onset lead near task failure
def hinge_onset(t, y, tmin=None):
    """least-squares onset of a hinge (flat, then linear) model; grid over observed times"""
    best = (np.inf, None)
    cand = t[3:-3] if tmin is None else t[(t >= tmin)][:-3]
    for t0 in cand:
        X = np.c_[np.ones_like(t), np.maximum(0, t - t0)]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = ((y - X @ beta) ** 2).sum()
        if rss < best[0]:
            best = (rss, t0)
    return best[1]


def hinge_onset_fast(t, y, step=5.0, margin=60.0):
    """hinge onset on a dense series (one value per cycle): candidate onsets every `step` s, at least `margin` s
    from either end; closed-form least squares for each candidate"""
    cand = np.arange(t[0] + margin, t[-1] - margin, step)
    best, arg = np.inf, cand[0]
    y0 = y - y.mean()
    for t0 in cand:
        h = np.maximum(0.0, t - t0); hc = h - h.mean()
        b = (hc @ y0) / max(hc @ hc, 1e-12)
        rss = ((y0 - b * hc) ** 2).sum()
        if rss < best:
            best, arg = rss, t0
    return float(arg)


def ramp_onset(t, y, step=5.0, margin=60.0, durations=(60.0, 120.0, 180.0, 1e9)):
    """onset of a flat-ramp-plateau change: y = a + b * clip(t - t0, 0, D); least squares over a grid of onsets
    t0 (every `step` s) and ramp durations D (the last value means no plateau)"""
    cand = np.arange(t[0] + margin, t[-1] - margin, step)
    best, arg = np.inf, cand[0]
    y0 = y - y.mean()
    for D in durations:
        for t0 in cand:
            h = np.clip(t - t0, 0.0, D); hc = h - h.mean()
            den = hc @ hc
            if den < 1e-12:
                continue
            rss = y0 @ y0 - (hc @ y0) ** 2 / den
            if rss < best:
                best, arg = rss, t0
    return float(arg)


def cusum_onset(t, y, base_frac=0.4, k=0.5, h=12.0):
    """two-sided CUSUM on a dense series standardised by a baseline (first base_frac of the record); the change
    time is the last reset of the statistic that later crosses h (Page's estimate)"""
    nb = max(int(base_frac * len(y)), 10)
    m, s = y[:nb].mean(), y[:nb].std(ddof=1)
    z = (y - m) / max(s, 1e-9)
    best = None
    for sgn in (1, -1):
        S, last0 = 0.0, nb
        for i in range(nb, len(z)):
            S = max(0.0, S + sgn * z[i] - k)
            if S == 0.0:
                last0 = i
            if S > h:
                cand = t[min(last0 + 1, len(t) - 1)]
                best = cand if best is None else min(best, cand)
                break
    return float(best) if best is not None else float(t[-1])


def threshold_onset(t, y, nbase=6, k=3.0):
    base = y[:nbase]; m, s = base.mean(), base.std(ddof=1)
    d = np.abs(y - m) > k * max(s, 1e-6)
    run = np.convolve(d.astype(int), np.ones(2, int), "valid") == 2
    i = np.argmax(run) if run.any() else len(t) - 1
    return t[i]


# ---------------------------------------------------------------- dominance battery
def battery_side(scores_all, keys=("hop", "iso_torque", "sl_power", "step_up", "balance", "kick")):
    """standardise each test across participants, average, sign gives the dominant side"""
    M = np.array([[s[k] for k in keys] for s in scores_all])
    Z = M / np.sqrt((M ** 2).mean(0))                              # scale only: zero means no preference
    comp = Z.mean(1)
    return np.where(comp > 0, "R", "L"), comp
