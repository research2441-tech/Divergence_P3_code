"""exp_bench.py - E1 (coupling index against its noise-free truth) and E2 (direction of information flow under
signal quality, record length and stream misalignment). Writes e1_coupling.csv and e2_flow.csv."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nmsim as S, est as E, participant as P

OUT = os.path.dirname(os.path.abspath(__file__))


def e1(n=40, noises=(0.15, 0.3, 0.45, 0.6)):
    rows = []
    for i in range(n):
        grp = "trained" if i % 2 == 0 else "untrained"
        for nz in noises:
            rng = np.random.default_rng(50000 + i)
            p = S.group_params(rng, grp); p["emg_noise"] = nz
            W = S.simulate(rng, p, "INC")
            for musc, lab in ((None, "nine"), ([1], "VL")):
                _, X, Y, NV, Yt, Xt = P.window_table(W, musc)
                k, r, rel = E.coupling(X, Y, NV); kn, rn, _ = E.coupling(X, Y, NV, correct=False)
                kt, rt = E.coupling_truth(Xt, Yt)
                for b in range(S.B):
                    rows.append(dict(i=i, group=grp, noise=nz, emg=lab, bin=b, k=k[b], kn=kn[b], kt=kt[b],
                                     r=r[b], rn=rn[b], rt=rt[b], rel=rel[b]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "e1_coupling.csv"), index=False)
    return d


def e2(n=40, offsets=(-6, -3, 0, 3, 6), lengths=(4, 12, 42)):
    rows = []
    for i in range(n):
        for grp in ("trained", "untrained"):
            rng = np.random.default_rng(60000 + 2 * i + (grp == "untrained"))
            p = S.group_params(rng, grp)
            W = S.simulate(rng, p, "INC")
            truth = int(np.sign(P.true_flow(W)))
            for musc, lab in ((None, "nine"), ([1], "VL")):
                for L in lengths:
                    Ws = W[-L:]
                    for mode in ("raw", "resid", "prop"):
                        offs = offsets if L == 42 else (0,)
                        for off in offs:
                            sg = P.te_segments(Ws, musc, "raw" if mode == "raw" else "resid", off)
                            d_, e_, z_ = E.flow_decision(sg, (0, 0), reverse_test=(mode == "prop"))
                            rows.append(dict(i=i, group=grp, neural_led=p["neural_led"], truth=truth, emg=lab, L=L,
                                             mode=mode, offset=off, decision=d_, z=z_))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "e2_flow.csv"), index=False)
    return d


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("e1", "both"):
        e1()
    if which in ("e2", "both"):
        e2()
