"""exp_delay3.py - E10: sensitivity of the coupling index to the assumed electromechanical delay.
40 simulated riders (20 trained, 20 untrained), both tests; the coupling index is computed with assumed delays of
0 to 6 bins (true delay 3 bins) and compared with the truth at the true delay. Writes e10_delay.csv/.json."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nmsim as S, est as E, participant as P

OUT = os.path.dirname(os.path.abspath(__file__))
DOWN = slice(6, 15)


def run(n=40, delays=range(7)):
    rows = []
    for i in range(n):
        grp = "trained" if i % 2 == 0 else "untrained"
        rng = np.random.default_rng(70000 + i)
        p = S.group_params(rng, grp)
        for test in ("INC", "CP"):
            W = S.simulate(rng, p, test)
            _, X, Y, NV, Yt, Xt = P.window_table(W, None)
            kt, rt = E.coupling_truth(Xt, Yt)
            for d in delays:
                k, r, rel = E.coupling(X, Y, NV, delay=d)
                rows.append(dict(i=i, group=grp, test=test, delay=d, r=np.nanmedian(r[DOWN]), rt=np.nanmedian(rt[DOWN]),
                                 k=np.nanmedian(k[DOWN]), kt=np.nanmedian(kt[DOWN])))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "e10_delay.csv"), index=False)
    d["err"] = (d.r - d.rt).abs(); d["kratio"] = d.k / d.kt
    summ = {}
    for (g, t), x in d.groupby(["group", "test"]):
        summ[f"{g}_{t}"] = {int(dl): dict(r=round(float(y.r.median()), 3), rt=round(float(y.rt.median()), 3),
                                          mae=round(float(y.err.median()), 3)) for dl, y in x.groupby("delay")}
    json.dump(summ, open(os.path.join(OUT, "e10_delay.json"), "w"), indent=1)
    return d, summ


if __name__ == "__main__":
    d, s = run()
    print(json.dumps(s, indent=1))
