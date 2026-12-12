"""analysis3.py - collects every number quoted in the Paper 3 manuscript into numbers3.json.
Participants with even seeds calibrate the divergence detector; odd seeds are used for every reported result."""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon, fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est as E

OUT = os.path.dirname(os.path.abspath(__file__))
SPAN, Z = 12, 1.28
r_ = lambda v, k=3: None if v is None or not np.isfinite(v) else round(float(v), k)


def load():
    pool = pd.concat([pd.read_csv(os.path.join(OUT, f"pool_part{k}.csv")) for k in (0, 1)]).sort_values("seed")
    win = pd.concat([pd.read_csv(os.path.join(OUT, f"windows_part{k}.csv")) for k in (0, 1)])
    return pool.reset_index(drop=True), win


def div_series(g, test=True):
    g = g.sort_values("win")
    f = E.divergence(g.AAI.values, g.FAI.values, g.AAI_se.values, g.FAI_se.values, span=SPAN, z=Z, test=test)
    t = E.divergence_truth(g.A_true.values, g.FAI_true.values, span=SPAN)
    return f[SPAN - 1:], t[SPAN - 1:]


def calibrate(win):
    out = {}
    for test, gt in win[win.seed % 2 == 0].groupby("test"):
        c = dict(tp=0, fp=0, fn=0, tn=0, ntp=0, nfp=0, nfn=0, ntn=0)
        for _, g in gt.groupby("seed"):
            f, t = div_series(g); fn_, _ = div_series(g, test=False)
            c["tp"] += (f & t).sum(); c["fp"] += (f & ~t).sum(); c["fn"] += (~f & t).sum(); c["tn"] += (~f & ~t).sum()
            c["ntp"] += (fn_ & t).sum(); c["nfp"] += (fn_ & ~t).sum(); c["nfn"] += (~fn_ & t).sum(); c["ntn"] += (~fn_ & ~t).sum()
        out[test] = dict(sens=c["tp"] / (c["tp"] + c["fn"]), spec=c["tn"] / (c["tn"] + c["fp"]),
                         ppv=c["tp"] / max(c["tp"] + c["fp"], 1),
                         naive_sens=c["ntp"] / (c["ntp"] + c["nfn"]), naive_spec=c["ntn"] / (c["ntn"] + c["nfp"]),
                         naive_ppv=c["ntp"] / max(c["ntp"] + c["nfp"], 1))
    return out


def main(B=500):
    t_start = time.time()
    pool, win = load()
    N = {}
    ev = pool[pool.seed % 2 == 1].copy()
    N["n_pool"] = {g: int((pool.group == g).sum()) for g in ("trained", "untrained")}
    N["n_eval"] = {g: int((ev.group == g).sum()) for g in ("trained", "untrained")}
    # ---------------- E1 coupling bench
    e1 = pd.read_csv(os.path.join(OUT, "e1_coupling.csv"))
    e1d = e1[(e1.bin >= 6) & (e1.bin < 15)]
    N["e1"] = {}
    for (emg, nz), g in e1d.groupby(["emg", "noise"]):
        N["e1"].setdefault(emg, {})[f"{nz:.2f}"] = dict(
            mae_r=r_((g.r - g.rt).abs().median()), mae_rn=r_((g.rn - g.rt).abs().median()),
            bias_r=r_((g.r - g.rt).median()), bias_rn=r_((g.rn - g.rt).median()),
            bias_k=r_((g.k - g.kt).median()), bias_kn=r_((g.kn - g.kt).median()),
            rel=r_(g.rel.median()), slope_ratio=r_((g.kn / g.kt).median()), slope_ratio_corr=r_((g.k / g.kt).median()))
    # ---------------- E2 flow direction
    e2 = pd.read_csv(os.path.join(OUT, "e2_flow.csv"))
    N["e2"] = {}
    for (emg, L, mode), g in e2[e2.offset == 0].groupby(["emg", "L", "mode"]):
        N["e2"].setdefault(emg, {}).setdefault(str(L), {})[mode] = dict(
            correct=r_((g.decision == g.truth).mean()), wrong=r_(((g.decision != g.truth) & (g.decision != 0)).mean()))
    N["e2_offset"] = {}
    for (emg, mode, off), g in e2[e2.L == 42].groupby(["emg", "mode", "offset"]):
        N["e2_offset"].setdefault(emg, {}).setdefault(mode, {})[str(off)] = dict(
            correct=r_((g.decision == g.truth).mean()), wrong=r_(((g.decision != g.truth) & (g.decision != 0)).mean()))
    N["e2_n"] = int(e2.i.nunique() * 2)
    N["e2_truth_neural"] = r_((e2.drop_duplicates(["i", "group"]).truth > 0).mean())
    # ---------------- pool summaries (evaluation participants)
    N["IE"] = {g: {t: r_(ev[ev.group == g][f"{t}_IE"].mean()) for t in ("INC", "CP")} for g in ("trained", "untrained")}
    N["IE_sd"] = {g: {t: r_(ev[ev.group == g][f"{t}_IE"].std()) for t in ("INC", "CP")} for g in ("trained", "untrained")}
    N["coupling"] = {}
    for g, gg in ev.groupby("group"):
        d = {}
        for blk in ("low", "mid", "high"):
            d[blk] = dict(r=r_(gg[f"INC_{blk}_r_down"].median()), rn=r_(gg[f"INC_{blk}_rn_down"].median()),
                          rt=r_(gg[f"INC_{blk}_rt_down"].median()))
        for t in ("INC", "CP"):
            d[t] = dict(r=r_(gg[f"{t}_r_down"].median()), rn=r_(gg[f"{t}_rn_down"].median()), rt=r_(gg[f"{t}_rt_down"].median()),
                        r_up=r_(gg[f"{t}_r_up"].median()), rt_up=r_(gg[f"{t}_rt_up"].median()),
                        k=r_(gg[f"{t}_k_down"].median()), kn=r_(gg[f"{t}_kn_down"].median()), kt=r_(gg[f"{t}_kt_down"].median()),
                        rel=r_(gg[f"{t}_rel_down"].median()),
                        mae_r=r_((gg[f"{t}_r_down"] - gg[f"{t}_rt_down"]).abs().median()),
                        mae_rn=r_((gg[f"{t}_rn_down"] - gg[f"{t}_rt_down"]).abs().median()))
        N["coupling"][g] = d
    # flow in the pool
    N["flow"] = {}
    for t in ("INC", "CP"):
        tr = np.sign(ev[f"{t}_flow_true"])
        N["flow"][t] = {m: dict(correct=r_((ev[f"{t}_flow_{m}"] == tr).mean()),
                                wrong=r_(((ev[f"{t}_flow_{m}"] != tr) & (ev[f"{t}_flow_{m}"] != 0)).mean()))
                        for m in ("raw", "resid", "prop", "propVL")}
    N["flow_group"] = {g: dict(neural_true=r_((gg.INC_flow_true > 0).mean()), neural_est=r_((gg.INC_flow_prop > 0).mean()),
                               mech_est=r_((gg.INC_flow_prop < 0).mean()), neural_planted=r_(gg.neural_led.mean()))
                       for g, gg in ev.groupby("group")}
    # ---------------- divergence
    cal = calibrate(win)
    N["div_cal"] = {t: {k: r_(v) for k, v in d.items()} for t, d in cal.items()}
    rows = []
    for (seed, test), g in win[win.seed % 2 == 1].groupby(["seed", "test"]):
        f, t = div_series(g); fn_, _ = div_series(g, test=False)
        se, sp = cal[test]["sens"], cal[test]["spec"]
        rg = float(np.clip((f.mean() - (1 - sp)) / (se + sp - 1), 0, 1))
        rows.append(dict(seed=seed, test=test, group=g.group.iloc[0], true=t.mean(), naive=fn_.mean(), prop=f.mean(), rg=rg))
    dv = pd.DataFrame(rows)
    dv.to_csv(os.path.join(OUT, "div_prevalence.csv"), index=False)
    N["div"] = {t: {g: {k: r_(gg[k].mean()) for k in ("true", "naive", "prop", "rg")} for g, gg in dt.groupby("group")}
                for t, dt in dv.groupby("test")}
    N["div_err"] = {t: {k: r_((dt[k] - dt.true).abs().mean()) for k in ("naive", "prop", "rg")} for t, dt in dv.groupby("test")}
    # ---------------- onsets near task failure
    lead = ev.tE - ev.tO
    est = dict(ramp=ev.tE_ramp - ev.tO_ramp, window=ev.tE_win - ev.tO_win, threshold=ev.tE_thr - ev.tO_thr, cusum=ev.tE_cus - ev.tO_cus)
    N["lead"] = dict(true_median=r_(lead.median(), 1), true_pos=r_((lead > 0).mean()))
    for k, v in est.items():
        N["lead"][k] = dict(median=r_(v.median(), 1), mae=r_((v - lead).abs().median(), 1), pos=r_((v > 0).mean()),
                            mae_O=r_((ev[f"tO_{'win' if k == 'window' else 'thr' if k == 'threshold' else 'cus' if k == 'cusum' else 'ramp'}"] - ev.tO).abs().median(), 1),
                            mae_E=r_((ev[f"tE_{'win' if k == 'window' else 'thr' if k == 'threshold' else 'cus' if k == 'cusum' else 'ramp'}"] - ev.tE).abs().median(), 1))
    # ---------------- dominance
    keys = ("hop", "iso_torque", "sl_power", "step_up", "balance", "kick")
    side_b, comp = E.battery_side([{k: r[f"bat_{k}"] for k in keys} for _, r in pool.iterrows()], keys)
    pool["side_bat"] = side_b; pool["bat_comp"] = comp
    N["dominance"] = dict(self_report=r_((pool.self_report == pool.side_D).mean()), battery=r_((pool.side_bat == pool.side_D).mean()),
                          right_true=r_((pool.side_D == "R").mean()), right_self=r_((pool.self_report == "R").mean()))
    single = {}
    for k in keys:
        s = np.where(pool[f"bat_{k}"] > 0, "R", "L")
        single[k] = r_((s == pool.side_D).mean())
    N["dominance"]["single"] = single
    # effect of the labelling on the group mean signed activation asymmetry (first incremental window)
    w0 = win[(win.test == "INC") & (win.win == 0)].set_index("seed")
    p2 = pool.set_index("seed")
    A_true_signed = w0.AAI                                       # D relative to N under the true labelling
    lab = {}
    for nm, col in (("truth", "side_D"), ("self_report", "self_report"), ("battery", "side_bat")):
        flip = np.where(p2.loc[w0.index, col] == p2.loc[w0.index, "side_D"], 1.0, -1.0)
        lab[nm] = r_((A_true_signed * flip).mean())
    N["dominance"]["mean_AAI"] = lab
    # ---------------- modality (E7): can a relevant force asymmetry be detected without force sensors?
    ww = win[win.seed % 2 == 1].copy()
    ww["target"] = ww.FAI_true.abs() > 0.10
    feats = dict(EMG=["AAI"], NIRS=["o2"], IMU=["sway"], FORCE=["FAI"], EMG_NIRS_IMU=["AAI", "o2", "sway"])
    N["modality"] = dict(prevalence=r_(ww.target.mean()))
    seeds = ww.seed.unique(); rng = np.random.default_rng(3); rng.shuffle(seeds)
    folds = np.array_split(seeds, 5)
    for nm, cols in feats.items():
        pred = np.zeros(len(ww))
        for fo in folds:
            te = ww.seed.isin(fo).values
            Xtr = np.abs(ww.loc[~te, cols].values); Xte = np.abs(ww.loc[te, cols].values)
            m = LogisticRegression(max_iter=1000).fit(Xtr, ww.target.values[~te])
            pred[te] = m.predict_proba(Xte)[:, 1]
        N["modality"][nm] = dict(auc=r_(roc_auc_score(ww.target, pred)),
                                 by_group={g: r_(roc_auc_score(ww.target[ww.group == g], pred[(ww.group == g).values]))
                                           for g in ("trained", "untrained")})
    # ---------------- cohort resampling: 20 trained + 20 untrained
    rng = np.random.default_rng(11)
    tr_ids = ev[ev.group == "trained"].index.values; un_ids = ev[ev.group == "untrained"].index.values
    dvp = dv.pivot_table(index="seed", columns="test", values=["rg", "naive", "true"])
    hits = {k: 0 for k in ("coup_prop", "coup_naive", "coup_true", "div_rg", "div_naive", "div_true", "div_rg_cp", "div_naive_cp",
                           "div_true_cp", "flow", "lead_ramp", "lead_window", "lead_threshold")}
    eff = {k: [] for k in ("coup_diff", "div_diff_rg", "div_diff_naive", "div_diff_true", "lead_med")}
    for b in range(B):
        a = ev.loc[rng.choice(tr_ids, 20, replace=False)]; u = ev.loc[rng.choice(un_ids, 20, replace=False)]
        for key, col in (("coup_prop", "INC_r_down"), ("coup_naive", "INC_rn_down"), ("coup_true", "INC_rt_down")):
            hits[key] += mannwhitneyu(a[col], u[col]).pvalue < 0.05
        eff["coup_diff"].append(a.INC_r_down.median() - u.INC_r_down.median())
        da, du = dvp.loc[a.seed], dvp.loc[u.seed]
        for key, col in (("div_rg", "rg"), ("div_naive", "naive"), ("div_true", "true")):
            hits[key] += mannwhitneyu(da[(col, "INC")], du[(col, "INC")]).pvalue < 0.05
            eff[f"div_diff_{col}"].append(du[(col, "INC")].mean() - da[(col, "INC")].mean())
            hits[key + "_cp"] += mannwhitneyu(da[(col, "CP")], du[(col, "CP")]).pvalue < 0.05
        ct = [[(a.INC_flow_prop > 0).sum(), (a.INC_flow_prop < 0).sum()], [(u.INC_flow_prop > 0).sum(), (u.INC_flow_prop < 0).sum()]]
        hits["flow"] += fisher_exact(ct)[1] < 0.05
        both = pd.concat([a, u])
        for key, (cE, cO) in (("lead_ramp", ("tE_ramp", "tO_ramp")), ("lead_window", ("tE_win", "tO_win")), ("lead_threshold", ("tE_thr", "tO_thr"))):
            v = both[cE] - both[cO]
            hits[key] += (wilcoxon(v[v != 0], alternative="greater").pvalue < 0.05) if (v != 0).sum() > 5 else 0
        eff["lead_med"].append((both.tE_ramp - both.tO_ramp).median())
    N["cohort"] = dict(B=B, power={k: r_(v / B) for k, v in hits.items()},
                       effects={k: dict(median=r_(np.median(v)), q05=r_(np.quantile(v, 0.05)), q95=r_(np.quantile(v, 0.95))) for k, v in eff.items()})
    # ---------------- real data and timing
    p = os.path.join(OUT, "e8_real.json")
    if os.path.exists(p):
        N["e8"] = json.load(open(p))
    p = os.path.join(OUT, "e9_timing.json")
    if os.path.exists(p):
        N["e9"] = json.load(open(p))
    N["analysis_seconds"] = r_(time.time() - t_start, 1)
    json.dump(N, open(os.path.join(OUT, "numbers3.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return N


if __name__ == "__main__":
    N = main()
    print(json.dumps({k: N[k] for k in ("div", "lead", "dominance", "modality", "cohort")}, indent=1, default=str))
