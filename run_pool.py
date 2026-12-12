"""run_pool.py - simulate the participant pool (both groups, both tests).
usage: python run_pool.py <part> <n_parts> <n_per_group>; writes pool_part<part>.csv, windows_part<part>.csv,
profiles_part<part>.npz in OUT. Seeds: trained 10000+i, untrained 20000+i."""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import participant as P

OUT = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    part, nparts, nper = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    jobs = [(10000 + i, "trained") for i in range(nper)] + [(20000 + i, "untrained") for i in range(nper)]
    jobs = jobs[part::nparts]
    rows, wrows, prof = [], [], {}
    t0 = time.time()
    for j, (seed, grp) in enumerate(jobs):
        r, wins, pr = P.run_participant(seed, grp)
        rows.append(r)
        for test, ws in wins.items():
            for k, w in enumerate(ws):
                wrows.append(dict(seed=seed, group=grp, test=test, win=k, **w))
        for test, d in pr.items():
            for nm, v in d.items():
                prof[f"{seed}_{test}_{nm}"] = v
        if j % 20 == 0 or j == len(jobs) - 1:
            print(f"part {part}: {j + 1}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"pool_part{part}.csv"), index=False)
            pd.DataFrame(wrows).to_csv(os.path.join(OUT, f"windows_part{part}.csv"), index=False)
            np.savez_compressed(os.path.join(OUT, f"profiles_part{part}.npz"), **prof)
