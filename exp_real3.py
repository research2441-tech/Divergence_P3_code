"""exp_real3.py - E8: the estimators on real pedalling EMG (public Muscle_Fatigue_Cycling recordings: 3 riders,
8 muscles of both legs, 1 kHz, rides to exhaustion with fatigue labels 0/1/2). The recordings hold no pedal
forces, no NIRS and no homologous bilateral pairs, so three questions are asked of them:
  a) noise of a single-electrode log envelope at 10-deg resolution (autocovariance extrapolation);
  b) false-direction rate of the flow test on real EMG residuals paired across riders (independent by design);
  c) onset of a change in the cross-leg extensor balance (right vastus medialis over left gluteus maximus)
     relative to the fatigue labels.
Cycles come from consecutive right vastus medialis burst peaks. Writes e8_real.json and e8_real_*.csv."""
import os, sys, json
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est as E

DATA = os.environ.get("MFC_DIR", "Muscle_Fatigue_Cycling")
OUT = os.path.dirname(os.path.abspath(__file__))
FS = 1000.0
B = 36
SOS_BP = butter(4, (20.0, 450.0), btype="band", fs=FS, output="sos")
SOS_ENV = butter(2, 3.0, fs=FS, output="sos")
MUS = ["Right Vastus medialis", "Right Rectus femoris", "Right Tibialis anterior", "Left Gluteus maximus",
       "Left Semitendinosus", "Left Biceps femoris caput longus", "Left Gastrocnemius medialis", "Left Gastrocnemius lateralis"]


def prep(x):
    y = sosfiltfilt(SOS_BP, x)
    for f0 in (50.0, 60.0, 100.0, 120.0, 180.0):
        b, a = iirnotch(f0, 30.0, FS)
        y = filtfilt(b, a, y)
    return y


def cycles(ref):
    sm = sosfiltfilt(SOS_ENV, np.abs(ref))
    z = sm[: int(120 * FS)] - sm[: int(120 * FS)].mean()
    zz = z[::10]
    ac = np.correlate(zz, zz, "full")[len(zz) - 1:]
    lo, hi = int(0.35 * FS / 10), int(1.6 * FS / 10)
    per = (np.argmax(ac[lo:hi]) + lo) * 10
    pk, _ = find_peaks(sm, distance=int(0.6 * per), prominence=0.3 * np.std(sm))
    L = np.diff(pk)
    med = pd.Series(L).rolling(15, center=True, min_periods=3).median().values
    ok = (L > 0.75 * med) & (L < 1.33 * med)
    return pk, ok


def binned_rms(x, pk, ok):
    """(cycles, B) RMS per 10-deg bin of accepted cycles, cycle start times"""
    out, t0 = [], []
    for i in np.where(ok)[0]:
        a, b = pk[i], pk[i + 1]
        seg = x[a:b]
        edges = np.linspace(0, len(seg), B + 1).astype(int)
        out.append([np.sqrt(np.mean(seg[edges[k]:edges[k + 1]] ** 2)) for k in range(B)])
        t0.append(a / FS)
    return np.array(out), np.array(t0)


def noise_extrap(logenv):
    """white-noise variance of a log envelope: residual after the 20-cycle template, flattened in time order;
    for a smooth signal plus white noise gamma1^2/gamma2 estimates the signal variance at lag 0"""
    n = len(logenv) // 20 * 20
    r = (logenv[:n].reshape(-1, 20, B) - logenv[:n].reshape(-1, 20, B).mean(1, keepdims=True)).ravel()
    r = r - r.mean()
    g = [np.mean(r[k:] * r[:len(r) - k]) for k in range(3)]
    return max(g[0] - g[1] ** 2 / g[2], 0.0), g[0]


def load():
    riders = {}
    for fn in sorted(f for f in os.listdir(DATA) if f.endswith(".csv")):
        d = pd.read_csv(os.path.join(DATA, fn))
        X = {m: prep(d[m].values.astype(float)) for m in MUS}
        pk, ok = cycles(X["Right Vastus medialis"])
        env = {}
        for m in MUS:
            env[m], t0 = binned_rms(X[m], pk, ok)
        lab = d["Target"].values
        tl1 = float(d["Time"].values[np.argmax(lab >= 1)]); tl2 = float(d["Time"].values[np.argmax(lab >= 2)])
        riders[fn[:-4]] = dict(env=env, t0=t0, tl1=tl1, tl2=tl2, t_end=float(d["Time"].values[-1]))
    return riders


def run():
    R = load()
    res = dict(noise={}, cycles={})
    nrows = []
    for rid, r in R.items():
        res["cycles"][rid] = int(len(r["t0"]))
        for m in MUS:
            le = np.log(r["env"][m] + 1e-12)
            nv, tot = noise_extrap(le)
            nrows.append(dict(rider=rid, muscle=m, sigma=np.sqrt(nv), resid_sd=np.sqrt(tot), frac_noise=nv / tot))
    nd = pd.DataFrame(nrows); nd.to_csv(os.path.join(OUT, "e8_real_noise.csv"), index=False)
    res["noise"] = dict(median_sigma=float(nd.sigma.median()), q25=float(nd.sigma.quantile(0.25)),
                        q75=float(nd.sigma.quantile(0.75)), median_frac=float(nd.frac_noise.median()))
    # b) flow test on real residuals: pairs across riders (null: independent), 20-cycle segments
    def segs_of(rid, m, start, nseg):
        le = np.log(R[rid]["env"][m] + 1e-12)
        out = []
        for k in range(nseg):
            blk = le[start + 20 * k: start + 20 * (k + 1)]
            out.append((blk - blk.mean(0)).ravel())
        return out
    frows = []
    ids = list(R)
    for i, a in enumerate(ids):
        for b in ids:
            if a == b:
                continue
            for ma in MUS[:3]:
                for mb in MUS[3:]:
                    nseg = min(len(R[a]["t0"]), len(R[b]["t0"])) // 20
                    sa, sb = segs_of(a, ma, 0, nseg), segs_of(b, mb, 0, nseg)
                    S2 = [np.stack([x, y]) for x, y in zip(sa, sb)]
                    for rt in (False, True):
                        d_, e_, z_ = E.flow_decision(S2, (0, 0), reverse_test=rt)
                        frows.append(dict(src=a, dst=b, mx=ma, my=mb, reverse=rt, decision=d_, z=z_, nseg=nseg))
    fd = pd.DataFrame(frows); fd.to_csv(os.path.join(OUT, "e8_real_flownull.csv"), index=False)
    res["flow_null"] = {("reverse" if k else "plain"): dict(false_rate=float((g.decision != 0).mean()), n=int(len(g)))
                        for k, g in fd.groupby("reverse")}
    # c) cross-leg extensor balance to exhaustion
    crow = []
    for rid, r in R.items():
        vm = r["env"]["Right Vastus medialis"].sum(1); gx = r["env"]["Left Gluteus maximus"].sum(1)
        bal = np.log(vm) - np.log(gx)
        bal = bal - np.median(bal[:60])
        t = r["t0"]
        tw = np.arange(0, t[-1], 20.0)
        bw = np.array([np.median(bal[(t >= a) & (t < a + 20)]) if ((t >= a) & (t < a + 20)).any() else np.nan for a in tw])
        okw = np.isfinite(bw)
        t_on = E.hinge_onset(tw[okw], bw[okw])
        pd.DataFrame(dict(t=tw[okw], balance=bw[okw])).to_csv(os.path.join(OUT, f"e8_real_balance_{rid}.csv"), index=False)
        crow.append(dict(rider=rid, onset=float(t_on), label1=r["tl1"], label2=r["tl2"], end=r["t_end"],
                         bal_first=float(bw[okw][:6].mean()), bal_last=float(bw[okw][-6:].mean())))
    res["balance"] = crow
    json.dump(res, open(os.path.join(OUT, "e8_real.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
