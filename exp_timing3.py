"""exp_timing3.py - E9: wall-clock cost of each component on one CPU thread, written to e9_timing.json."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nmsim as S, est as E, participant as P

OUT = os.path.dirname(os.path.abspath(__file__))


def tic(f, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); out = f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    p = S.group_params(rng, "untrained")
    res = {}
    res["simulate_test_s"], W = tic(lambda: S.simulate(rng, p, "INC"), 3)
    w = W[0]
    res["asym_window_ms"], _ = tic(lambda: (E.act_asym(w["emg"]), E.force_asym(w["F"])), 20); res["asym_window_ms"] *= 1e3
    rows, X, Y, NV, Yt, Xt = P.window_table(W)
    res["coupling_test_ms"], _ = tic(lambda: E.coupling(X, Y, NV), 20); res["coupling_test_ms"] *= 1e3
    segs = P.te_segments(W)
    res["flow_decision_s"], _ = tic(lambda: E.flow_decision(segs, (0, 0), reverse_test=True), 3)
    a = np.array([r["AAI"] for r in rows]); fa = np.array([r["FAI"] for r in rows])
    sa = np.array([r["AAI_se"] for r in rows]); sf = np.array([r["FAI_se"] for r in rows])
    res["divergence_test_ms"], _ = tic(lambda: E.divergence(a, fa, sa, sf, span=12, z=1.28), 20); res["divergence_test_ms"] *= 1e3
    cy = P.window_table.cyc
    res["ramp_onset_s"], _ = tic(lambda: E.ramp_onset(cy["t"], cy["o2"]), 3)
    res["participant_s"], _ = tic(lambda: P.run_participant(123, "trained"), 3)
    res["windows"] = len(W); res["cycles"] = len(W) * S.CYC
    json.dump({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, open(os.path.join(OUT, "e9_timing.json"), "w"), indent=1)
    print(res)
