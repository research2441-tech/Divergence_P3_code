"""participant.py - full Paper 3 pipeline for one simulated participant (both tests)."""
import numpy as np
import nmsim as S
import est as E

DOWN = slice(6, 15)        # 60-150 deg: main downstroke bins
UP = slice(22, 31)         # 220-310 deg: upstroke bins
BLOCKS = {"low": range(0, 18), "mid": range(12, 30), "high": range(24, 42)}   # incremental windows (3 steps each)


def te_segments(W, musc=None, mode="resid", offset=0):
    segs = []
    for w in W:
        xb, _ = E.act_asym(w["emg"], musc); yb, _ = E.force_asym(w["F"])
        x = xb.mean(0)
        if mode == "raw":
            s = np.stack([x.ravel(), yb.ravel()])
        else:
            s = np.stack([(x - x.mean(0)).ravel(), (yb - yb.mean(0)).ravel()])
        if offset:
            s = np.stack([s[0], np.roll(s[1], -offset)])
        segs.append(s)
    return segs


def true_flow(W):
    ts = []
    for w in W:
        ybt, _ = E.force_asym(w["truth"]["F_clean"]); xt = w["truth"]["x_true"]
        ts.append(np.stack([(xt - xt.mean(0)).ravel(), (ybt - ybt.mean(0)).ravel()]))
    return E.flow(ts, (0, 0), reverse_test=False)[0]


def window_table(W, musc=None):
    rows, X, Y, NV, Yt, Xt = [], [], [], [], [], []
    cyc = dict(t=[], aai=[], o2=[])
    for w in W:
        xb, xc = E.act_asym(w["emg"], musc); yb, yc = E.force_asym(w["F"])
        xm, ym, nv = E.window_profiles(xb, yb)
        ybt, _ = E.force_asym(w["truth"]["F_clean"])
        X.append(xm); Y.append(ym); NV.append(nv); Yt.append(ybt.mean(0))
        Xt.append(w["truth"]["A_act"] + w["truth"]["x_true"].mean(0))
        xcm = xc.mean(0); tr = w["truth"]
        cyc["t"].append(tr["t"] + np.arange(len(xcm)) * 60.0 / S.CAD); cyc["aai"].append(xcm)
        cyc["o2"].append(w["o2"]["D"] - w["o2"]["N"])
        rows.append(dict(t=tr["t"], p=tr["p"], f=tr["f"], A_true=tr["A_act"], FAI_true=tr["FAI"],
                         AAI=xcm.mean(), AAI_se=xcm.std(ddof=1) / np.sqrt(len(xcm)),
                         FAI=yc.mean(), FAI_se=yc.std(ddof=1) / np.sqrt(len(yc)),
                         o2=w["o2"]["D"].mean() - w["o2"]["N"].mean(), o2_true=tr["o2_true"],
                         IE_D=E.effectiveness(w["F"], "D"), IE_N=E.effectiveness(w["F"], "N"),
                         sway=w["F"]["D_sway"].mean() - w["F"]["N_sway"].mean(), tE=tr["tE"], tO=tr["tO"]))
    window_table.cyc = {k: np.concatenate(v) for k, v in cyc.items()}
    return rows, np.array(X), np.array(Y), np.array(NV), np.array(Yt), np.array(Xt)


def run_participant(seed, group):
    rng = np.random.default_rng(seed)
    p = S.group_params(rng, group)
    self_rep, scores = S.dominance_battery(rng, p)
    res = dict(seed=seed, group=group, side_D=p["side_D"], self_report=self_rep, neural_led=p["neural_led"],
               emg_noise=p["emg_noise"], A0=p["A0"], tau0=p["tau0"], o2_lag=p["o2_lag"], **{"bat_" + k: v for k, v in scores.items()})
    prof = {}
    wins = {}
    for test in ("INC", "CP"):
        W = S.simulate(rng, p, test)
        rows, X, Y, NV, Yt, Xt = window_table(W)
        At = np.array([r["A_true"] for r in rows])
        wins[test] = rows
        # coupling index: whole test, and by intensity block for the incremental test
        k, r, rel = E.coupling(X, Y, NV); kn, rn, _ = E.coupling(X, Y, NV, correct=False); kt, rt = E.coupling_truth(Xt, Yt)
        prof[test] = dict(k=k, r=r, kn=kn, rn=rn, kt=kt, rt=rt)
        for nm, v in (("k", k), ("kn", kn), ("kt", kt), ("r", r), ("rn", rn), ("rt", rt)):
            res[f"{test}_{nm}_down"] = float(np.nanmean(v[DOWN])); res[f"{test}_{nm}_up"] = float(np.nanmean(v[UP]))
        res[f"{test}_rel_down"] = float(np.mean(rel[DOWN]))
        if test == "INC":
            for bl, idx in BLOCKS.items():
                ii = list(idx)
                k, r, _ = E.coupling(X[ii], Y[ii], NV[ii]); kt, rt = E.coupling_truth(Xt[ii], Yt[ii])
                kn, rn, _ = E.coupling(X[ii], Y[ii], NV[ii], correct=False)
                res[f"INC_{bl}_r_down"], res[f"INC_{bl}_rt_down"] = float(np.nanmean(r[DOWN])), float(np.nanmean(rt[DOWN]))
                res[f"INC_{bl}_rn_down"] = float(np.nanmean(rn[DOWN]))
                res[f"INC_{bl}_k_down"], res[f"INC_{bl}_kt_down"] = float(np.nanmean(k[DOWN])), float(np.nanmean(kt[DOWN]))
        # information flow: truth from noise-free series; estimates for three processing variants
        res[f"{test}_flow_true"] = float(true_flow(W))
        for mode, rt_ in (("raw", False), ("resid", False), ("prop", True)):
            d, e, z = E.flow_decision(te_segments(W, mode="raw" if mode == "raw" else "resid"), (0, 0), reverse_test=rt_)
            res[f"{test}_flow_{mode}"] = d; res[f"{test}_flowz_{mode}"] = z
        d, e, z = E.flow_decision(te_segments(W, [1]), (0, 0), reverse_test=True)
        res[f"{test}_flow_propVL"] = d
        # divergence states
        a = np.array([r["AAI"] for r in rows]); fa = np.array([r["FAI"] for r in rows])
        sa = np.array([r["AAI_se"] for r in rows]); sf = np.array([r["FAI_se"] for r in rows])
        dv = E.divergence(a, fa, sa, sf); dn = E.divergence(a, fa, sa, sf, test=False)
        dt = E.divergence_truth(At, np.array([r["FAI_true"] for r in rows]))
        for r_, v1, v2, v3 in zip(rows, dv, dn, dt):
            r_.update(div=bool(v1), div_naive=bool(v2), div_true=bool(v3))
        res[f"{test}_div"] = float(dv[7:].mean()); res[f"{test}_div_naive"] = float(dn[7:].mean())
        res[f"{test}_div_true"] = float(dt[7:].mean())
        if test == "CP":
            t = np.array([r["t"] for r in rows]); o2 = np.array([r["o2"] for r in rows])
            cy = window_table.cyc
            res.update(tO=rows[0]["tO"], tE=rows[0]["tE"], t_fail=float(t[-1] + 30.0),
                       tO_hat=E.hinge_onset_fast(cy["t"], cy["o2"]), tE_hat=E.hinge_onset_fast(cy["t"], cy["aai"]),
                       tO_win=E.hinge_onset(t, o2), tE_win=E.hinge_onset(t, a),
                       tO_cus=E.cusum_onset(cy["t"], cy["o2"]), tE_cus=E.cusum_onset(cy["t"], cy["aai"]),
                       tO_ramp=E.ramp_onset(cy["t"], cy["o2"]), tE_ramp=E.ramp_onset(cy["t"], cy["aai"]),
                       tO_thr=E.threshold_onset(t, o2), tE_thr=E.threshold_onset(t, a))
        res[f"{test}_IE"] = float(np.mean([0.5 * (r["IE_D"] + r["IE_N"]) for r in rows]))
    return res, wins, prof
