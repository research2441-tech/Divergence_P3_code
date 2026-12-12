"""figs3.py - result figures of Paper 3 (grayscale). Each function draws one figure from saved outputs."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nmsim as S, est as E, participant as P

OUT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.dirname(os.path.abspath(__file__))
K = "#000000"; G1 = "#555555"; G2 = "#8C8C8C"; G3 = "#BDBDBD"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400})


def letter(ax, s, dx=-0.2, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def fig2_signals(path):
    """example signals of one trained and one untrained simulated rider"""
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45))
    th = S.THETA
    for grp, ls in (("trained", "-"), ("untrained", "--")):
        rng = np.random.default_rng(31 if grp == "trained" else 32)
        p = S.group_params(rng, grp)
        W = S.simulate(rng, p, "INC")
        w = W[-1]
        if grp == "trained":
            ax = axs[0]
            for leg, col in (("D", K), ("N", G2)):
                e = w["emg"][leg].mean(0).sum(1).mean(0)
                ax.plot(th, e / e.max(), color=col, lw=1.1, label=f"{leg} leg")
            ax.set_xlabel("Crank angle (deg)"); ax.set_ylabel("Summed EMG envelope (norm.)")
            ax.set_xticks(range(0, 361, 90)); ax.set_xlim(0, 360); ax.legend(loc="upper right")
            letter(ax, "a", -0.27)
        ax = axs[1]
        col = K if grp == "trained" else G2
        ax.plot(th, w["F"]["D"][0].mean(0), color=col, ls="-", lw=1.1)
        ax.plot(th, w["F"]["D"][1].mean(0), color=col, ls="--", lw=1.1)
        ax.axhline(0, color=G3, lw=0.6)
    from matplotlib.lines import Line2D
    axs[1].legend(handles=[Line2D([], [], color=G1, ls="-", label="tangential $F_t$"), Line2D([], [], color=G1, ls="--", label="normal $F_n$"),
                           Line2D([], [], color=K, label="trained"), Line2D([], [], color=G2, label="untrained")],
                  loc="upper right", ncol=1)
    axs[1].set_xlabel("Crank angle (deg)"); axs[1].set_ylabel("Pedal force, D leg (norm.)")
    axs[1].set_xticks(range(0, 361, 90)); axs[1].set_xlim(0, 360)
    letter(axs[1], "b", -0.25)
    ax = axs[2]
    rng = np.random.default_rng(33); p = S.group_params(rng, "untrained")
    W = S.simulate(rng, p, "CP")
    rows, *_ = P.window_table(W); cy = P.window_table.cyc
    t = cy["t"] / 60.0
    o2 = pd.Series(cy["o2"]).rolling(45, center=True, min_periods=1).mean()
    a = pd.Series(cy["aai"]).rolling(45, center=True, min_periods=1).mean()
    z = lambda v: (v - v[: len(v) // 3].mean()) / (np.abs(v - v[: len(v) // 3].mean()).max())
    ax.plot(t, z(o2.values), color=G2, lw=1.0, label="$\\mathrm{O_2}$ asymmetry")
    ax.plot(t, z(a.values), color=K, lw=1.0, label="AAI")
    ax.axvline(rows[0]["tO"] / 60.0, color=G2, ls=":", lw=1.0); ax.axvline(rows[0]["tE"] / 60.0, color=K, ls=":", lw=1.0)
    ax.set_xlabel("Time at constant power (min)"); ax.set_ylabel("Change (scaled)")
    ax.legend(loc="lower left")
    letter(ax, "c", -0.25)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.9, wspace=0.42)
    fig.savefig(path); plt.close(fig)


def fig3_coupling_bench(path, e1):
    d = e1[(e1.bin >= 6) & (e1.bin < 15)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for emg, mk in (("nine", "o"), ("VL", "s")):
        g = d[d.emg == emg].groupby("noise")
        sr = g.apply(lambda x: (x.kn / x.kt).median()); src = g.apply(lambda x: (x.k / x.kt).median())
        lab = "nine muscles" if emg == "nine" else "VL only"
        axs[0].plot(sr.index, sr.values, color=G2, ls="--", marker=mk, mfc="white", ms=4, lw=1.0, label=f"uncorrected, {lab}")
        axs[0].plot(src.index, src.values, color=K, ls="-", marker=mk, ms=4, lw=1.0, label=f"corrected, {lab}")
        br = g.apply(lambda x: (x.rn - x.rt).median()); brc = g.apply(lambda x: (x.r - x.rt).median())
        axs[1].plot(br.index, br.values, color=G2, ls="--", marker=mk, mfc="white", ms=4, lw=1.0)
        axs[1].plot(brc.index, brc.values, color=K, ls="-", marker=mk, ms=4, lw=1.0)
    axs[0].axhline(1, color=G3, lw=0.6); axs[1].axhline(0, color=G3, lw=0.6)
    axs[0].set_ylim(0, 1.1)
    axs[0].set_xlabel("EMG noise per electrode pair (log units)"); axs[0].set_ylabel("Estimated / true slope")
    axs[1].set_xlabel("EMG noise per electrode pair (log units)"); axs[1].set_ylabel("Bias of $\\rho$ (estimate - truth)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    letter(axs[0], "a"); letter(axs[1], "b", -0.22)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.3, top=0.92, wspace=0.3)
    fig.savefig(path); plt.close(fig)


def fig4_flow(path, e2):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45))
    ax = axs[0]
    for emg, mk, col in (("nine", "o", K), ("VL", "s", G2)):
        g = e2[(e2.emg == emg) & (e2.offset == 0) & (e2["mode"] == "prop")].groupby("L")
        acc = g.apply(lambda x: 100 * (x.decision == x.truth).mean())
        ax.plot(np.array(acc.index) * 0.5, acc.values, color=col, marker=mk, ms=4, lw=1.1, label="nine muscles" if emg == "nine" else "VL only")
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([2, 6, 21]); ax.set_xticklabels(["2", "6", "21"])
    ax.set_xlabel("Record length (min)"); ax.set_ylabel("Correct direction (%)"); ax.set_ylim(0, 105)
    ax.legend(loc="lower right"); letter(ax, "a")
    ax = axs[1]
    sty = {("VL", "raw"): (G2, ":", "v"), ("VL", "resid"): (G2, "--", "s"), ("VL", "prop"): (G1, "-", "s"), ("nine", "prop"): (K, "-", "o")}
    lab = {("VL", "raw"): "VL, raw", ("VL", "resid"): "VL, template removed", ("VL", "prop"): "VL, proposed", ("nine", "prop"): "nine, proposed"}
    for (emg, mode), (col, ls, mk) in sty.items():
        g = e2[(e2.emg == emg) & (e2.L == 42) & (e2["mode"] == mode)].groupby("offset")
        wr = g.apply(lambda x: 100 * ((x.decision != x.truth) & (x.decision != 0)).mean())
        ax.plot(np.array(wr.index) * S.DT * 1000, wr.values, color=col, ls=ls, marker=mk, ms=4, lw=1.1, label=lab[(emg, mode)])
    ax.axvspan(-S.EMD * S.DT * 1000, S.EMD * S.DT * 1000, ymax=0.64, color=G3, alpha=0.35, lw=0)
    ax.set_ylim(0, 88); ax.set_yticks(range(0, 61, 20))
    ax.set_xlabel("Lead of force stream over EMG (ms)"); ax.set_ylabel("Wrong direction (%)")
    ax.legend(loc="upper center", fontsize=6.5, ncol=2, columnspacing=1.2)
    letter(ax, "b", -0.22)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.19, top=0.92, wspace=0.3)
    fig.savefig(path); plt.close(fig)


def load_profiles():
    pr = {}
    for k in (0, 1):
        z = np.load(os.path.join(OUT, f"profiles_part{k}.npz"))
        pr.update({n: z[n] for n in z.files})
    return pr


def fig5_coupling(path, pool, pr):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.9]))
    ev = pool[pool.seed % 2 == 1]
    th = S.THETA
    for j, test in enumerate(("INC", "CP")):
        ax = axs[j]
        for grp, ls in (("trained", "-"), ("untrained", "--")):
            seeds = ev[ev.group == grp].seed.values
            R = np.array([pr[f"{s}_{test}_r"] for s in seeds]); Rt = np.array([pr[f"{s}_{test}_rt"] for s in seeds])
            Rn = np.array([pr[f"{s}_{test}_rn"] for s in seeds])
            ax.plot(th, np.nanmedian(Rt, 0), color=G3, ls=ls, lw=2.2)
            ax.plot(th, np.nanmedian(R, 0), color=K, ls=ls, lw=1.0)
            ax.plot(th, np.nanmedian(Rn, 0), color=G1, ls=ls, lw=0.8, marker=".", ms=2.5)
        ax.axhline(0, color=G3, lw=0.6)
        ax.set_xticks(range(0, 361, 90)); ax.set_xlim(0, 360); ax.set_ylim(-0.6, 1.0)
        ax.set_xlabel("Crank angle (deg)"); ax.set_ylabel("Coupling $\\rho(\\theta)$")
        ax.set_title("incremental test" if test == "INC" else "constant power", loc="left")
        letter(ax, "ab"[j], -0.24)
    from matplotlib.lines import Line2D
    axs[0].legend(handles=[Line2D([], [], color=G3, lw=2.2, label="truth"), Line2D([], [], color=K, lw=1.0, label="corrected"),
                           Line2D([], [], color=G1, lw=0.8, marker=".", label="uncorrected"),
                           Line2D([], [], color=G1, ls="-", label="trained"), Line2D([], [], color=G1, ls="--", label="untrained")],
                  loc="lower center", fontsize=6.8, ncol=5, bbox_to_anchor=(1.25, -0.5))
    ax = axs[2]
    x = np.arange(3)
    for k_, (grp, fc) in enumerate((("trained", K), ("untrained", "white"))):
        g = ev[ev.group == grp]
        med = [g[f"INC_{b}_r_down"].median() for b in ("low", "mid", "high")]
        q1 = [g[f"INC_{b}_r_down"].quantile(0.25) for b in ("low", "mid", "high")]
        q3 = [g[f"INC_{b}_r_down"].quantile(0.75) for b in ("low", "mid", "high")]
        tru = [g[f"INC_{b}_rt_down"].median() for b in ("low", "mid", "high")]
        xx = x + (k_ - 0.5) * 0.36
        ax.bar(xx, med, 0.34, color=fc, edgecolor=K, lw=0.7, label=grp)
        ax.errorbar(xx, med, yerr=[np.array(med) - q1, np.array(q3) - med], fmt="none", ecolor=G1, lw=0.7, capsize=1.5)
        ax.plot(xx, tru, ls="none", marker="_", color=G2, ms=9, mew=1.6)
    ax.axhline(0, color=G3, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(["40-60%", "60-80%", "80-100%"])
    ax.set_xlabel("Intensity block (incremental)"); ax.set_ylabel("Downstroke $\\rho$")
    ax.set_ylim(-0.3, 0.75); ax.set_yticks([-0.2, 0, 0.2, 0.4])
    ax.legend(loc="upper center", fontsize=6.5, ncol=2, columnspacing=1.0)
    letter(ax, "c", -0.3)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.34, top=0.9, wspace=0.42)
    fig.savefig(path); plt.close(fig)


def fig6_divergence(path, win, N):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    ev = win[(win.seed % 2 == 1) & (win.test == "INC") & (win.group == "untrained")]
    pick = ev.groupby("seed").div_true.mean().sort_values().index[-25]
    g = ev[ev.seed == pick].sort_values("win")
    f, t = E.divergence(g.AAI.values, g.FAI.values, g.AAI_se.values, g.FAI_se.values, span=12, z=1.28), \
        E.divergence_truth(g.A_true.values, g.FAI_true.values, span=12)
    tm = g.t.values / 60.0
    for i in np.where(t)[0]:
        ax.axvspan(tm[i] - 0.25, tm[i] + 0.25, color=G3, alpha=0.5, lw=0)
    ax2 = ax.twinx()
    ax.plot(tm, g.AAI.values, color=K, lw=1.1, marker="o", ms=2.5, label="AAI")
    ax2.plot(tm, g.FAI.values, color=G2, lw=1.1, marker="s", ms=2.5, label="FAI")
    ax.plot(tm[f], np.full(f.sum(), g.AAI.max() * 1.08), ls="none", marker="v", color=K, ms=3.5, label="detected")
    ax.set_xlabel("Time in incremental test (min)"); ax.set_ylabel("AAI"); ax2.set_ylabel("FAI", color=G1)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.5)
    letter(ax, "a", -0.18)
    ax = axs[1]
    cats = [("INC", "trained"), ("INC", "untrained"), ("CP", "trained"), ("CP", "untrained")]
    keys = [("true", K), ("naive", "white"), ("prop", G2), ("rg", G3)]
    x = np.arange(len(cats))
    for j, (k, fc) in enumerate(keys):
        v = [100 * N["div"][t_][g_][k] for t_, g_ in cats]
        ax.bar(x + (j - 1.5) * 0.2, v, 0.19, color=fc, edgecolor=K, lw=0.6,
               label={"true": "truth", "naive": "naive rule", "prop": "detector", "rg": "corrected"}[k])
    ax.set_xticks(x); ax.set_xticklabels(["INC\ntrained", "INC\nuntrained", "CP\ntrained", "CP\nuntrained"])
    ax.set_ylabel("Divergence prevalence (%)"); ax.set_ylim(0, 62)
    ax.legend(loc="upper right", fontsize=6.5, ncol=2)
    letter(ax, "b", -0.2)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.2, top=0.92, wspace=0.45)
    fig.savefig(path); plt.close(fig)


def fig7_onset(path, pool):
    ev = pool[pool.seed % 2 == 1]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45))
    lead = ev.tE - ev.tO
    for k_, (col, nm, mk, fc) in enumerate(((("tE_ramp", "tO_ramp"), "ramp model", "o", K), (("tE_thr", "tO_thr"), "threshold rule", "s", "white"))):
        est = ev[col[0]] - ev[col[1]]
        axs[0].scatter(lead, est, s=8, marker=mk, facecolor=fc, edgecolor=K if fc == "white" else "none", lw=0.5, label=nm, alpha=0.8)
    lim = [-150, 250]
    axs[0].plot(lim, lim, color=G3, lw=0.8); axs[0].axhline(0, color=G3, lw=0.5); axs[0].axvline(0, color=G3, lw=0.5)
    axs[0].set_xlim(-60, 120); axs[0].set_ylim(-150, 250)
    axs[0].set_xlabel("True lead of $\\mathrm{O_2}$ over EMG (s)"); axs[0].set_ylabel("Estimated lead (s)")
    axs[0].legend(loc="upper right")
    letter(axs[0], "a")
    ax = axs[1]
    data = [(ev[f"tO_{m}"] - ev.tO).abs().values for m in ("ramp", "win", "cus", "thr")] + \
           [(ev[f"tE_{m}"] - ev.tE).abs().values for m in ("ramp", "win", "cus", "thr")]
    pos = [1, 2, 3, 4, 6, 7, 8, 9]
    bp = ax.boxplot(data, positions=pos, widths=0.6, showfliers=False, patch_artist=True)
    for b, fc in zip(bp["boxes"], [K, G2, G3, "white"] * 2):
        b.set_facecolor(fc); b.set_edgecolor(K)
    for m in bp["medians"]:
        m.set_color(G1 if m in bp["medians"][:1] else K)
    ax.set_xticks([2.5, 7.5]); ax.set_xticklabels(["$\\mathrm{O_2}$ onset", "EMG onset"])
    ax.set_ylabel("Absolute onset error (s)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=c, ec=K, label=l) for c, l in zip([K, G2, G3, "white"], ["ramp", "hinge (windows)", "CUSUM", "threshold"])],
              loc="upper left", fontsize=6.5)
    letter(ax, "b", -0.2)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.19, top=0.92, wspace=0.3)
    fig.savefig(path); plt.close(fig)


def fig8_dom_modality(path, N):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45))
    ax = axs[0]
    d = N["dominance"]
    names = ["kick", "balance", "step_up", "hop", "iso_torque", "sl_power"]
    labs = ["kick\n(self)", "balance", "step-up", "hop", "knee\ntorque", "1-leg\npower"]
    vals = [100 * d["single"][n] for n in names] + [100 * d["battery"]]
    cols = [G3] * 6 + [K]
    ax.bar(range(7), vals, color=cols, edgecolor=K, lw=0.6)
    ax.set_xticks(range(7)); ax.set_xticklabels(labs + ["battery"], fontsize=6.3)
    ax.set_ylim(50, 100); ax.set_ylabel("Dominant leg correct (%)")
    letter(ax, "a")
    ax = axs[1]
    mods = ["EMG", "NIRS", "IMU", "EMG_NIRS_IMU", "FORCE"]
    labm = ["EMG", "NIRS", "IMU", "EMG+NIRS\n+IMU", "force"]
    x = np.arange(len(mods))
    for j, (g, fc) in enumerate((("trained", K), ("untrained", "white"))):
        ax.bar(x + (j - 0.5) * 0.36, [N["modality"][m]["by_group"][g] for m in mods], 0.34, color=fc, edgecolor=K, lw=0.6, label=g)
    ax.axhline(0.5, color=G3, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(labm, fontsize=6.5); ax.set_ylim(0.4, 1.16); ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("AUC for |FAI| > 0.10"); ax.legend(loc="upper center", fontsize=6.5, ncol=2)
    letter(ax, "b", -0.2)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.22, top=0.92, wspace=0.3)
    fig.savefig(path); plt.close(fig)


def fig9_real(path, N):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45), gridspec_kw=dict(width_ratios=[1.1, 1]))
    nd = pd.read_csv(os.path.join(OUT, "e8_real_noise.csv"))
    ax = axs[0]
    mus = list(dict.fromkeys(nd.muscle))
    short = {"Right Vastus medialis": "R VM", "Right Rectus femoris": "R RF", "Right Tibialis anterior": "R TA",
             "Left Gluteus maximus": "L GMAX", "Left Semitendinosus": "L ST", "Left Biceps femoris caput longus": "L BF",
             "Left Gastrocnemius medialis": "L GM", "Left Gastrocnemius lateralis": "L GL"}
    for k_, (rid, mk) in enumerate(zip(sorted(nd.rider.unique()), ("o", "s", "^"))):
        g = nd[nd.rider == rid].set_index("muscle").loc[mus]
        ax.plot(np.arange(len(mus)) + (k_ - 1) * 0.15, g.sigma.values, ls="none", marker=mk, ms=4, mfc=[K, "white", G2][k_], mec=K,
                label=f"rider {k_ + 1}")
    ax.axhspan(0.25, 0.45, color=G3, alpha=0.35, lw=0)
    ax.set_xticks(range(len(mus))); ax.set_xticklabels([short[m] for m in mus], rotation=45, ha="right", fontsize=6.5)
    ax.set_ylabel("Log-envelope noise $\\sigma$"); ax.set_ylim(0, 0.62)
    ax.legend(loc="upper left", fontsize=6.5, ncol=3)
    letter(ax, "a", -0.18)
    ax = axs[1]
    for k_, (b, ls) in enumerate(zip(N["e8"]["balance"], ("-", "--", ":"))):
        d = pd.read_csv(os.path.join(OUT, f"e8_real_balance_{b['rider']}.csv"))
        ax.plot(d.t / b["end"], d.balance, color=[K, G1, G2][k_], ls=ls, lw=1.0, label=f"rider {k_ + 1}")
        ax.plot([b["label1"] / b["end"]], [d.balance.values[np.argmin(np.abs(d.t.values - b["label1"]))]], marker="o",
                mfc="white", mec=K, ms=4, ls="none")
    ax.axhline(0, color=G3, lw=0.6)
    ax.set_xlabel("Fraction of ride to exhaustion"); ax.set_ylabel("Extensor balance (log ratio)")
    ax.set_ylim(-1.25, 1.0); ax.set_yticks([-1.0, -0.5, 0, 0.5])
    ax.legend(loc="upper center", fontsize=6.5, ncol=3)
    letter(ax, "b", -0.2)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.26, top=0.92, wspace=0.32)
    fig.savefig(path); plt.close(fig)


def fig10_delay(path):
    d = pd.read_csv(os.path.join(OUT, "e10_delay.csv"))
    d["err"] = (d.r - d.rt).abs()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.45))
    sty = {("trained", "INC"): (K, "-", "o"), ("untrained", "INC"): (G2, "-", "s"),
           ("trained", "CP"): (K, "--", "o"), ("untrained", "CP"): (G2, "--", "s")}
    lab = {"INC": "incremental", "CP": "constant power"}
    for (g, t), (col, ls, mk) in sty.items():
        x = d[(d.group == g) & (d.test == t)].groupby("delay")
        axs[0].plot(np.array(list(x.groups)) * S.DT * 1000, x.err.median().values, color=col, ls=ls, marker=mk, ms=4,
                    lw=1.1, mfc=col if t == "INC" else "white", label=f"{g}, {lab[t]}")
        axs[1].plot(np.array(list(x.groups)) * S.DT * 1000, x.r.median().values, color=col, ls=ls, marker=mk, ms=4,
                    lw=1.1, mfc=col if t == "INC" else "white")
        axs[1].plot([3 * S.DT * 1000], [x.rt.median().values[0]], marker="_", color=G3, ms=12, mew=2.0, ls="none")
    for ax in axs:
        ax.axvline(S.EMD * S.DT * 1000, color=G3, lw=0.8, ls=":")
        ax.set_xlabel("Assumed delay $\\delta$ (ms)"); ax.set_xticks([0, 37, 56, 74, 111])
    axs[0].set_ylabel("Median |$\\rho$ − truth|"); axs[0].set_ylim(0, 0.1)
    axs[1].set_ylabel("Downstroke $\\rho$"); axs[1].set_ylim(-0.2, 1.05)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    letter(axs[0], "a"); letter(axs[1], "b", -0.2)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.32, top=0.92, wspace=0.3)
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    import fig_schematic3
    pool = pd.concat([pd.read_csv(os.path.join(OUT, f"pool_part{k}.csv")) for k in (0, 1)])
    win = pd.concat([pd.read_csv(os.path.join(OUT, f"windows_part{k}.csv")) for k in (0, 1)])
    N = json.load(open(os.path.join(OUT, "numbers3.json")))
    f = lambda n: os.path.join(FIG, n)
    fig_schematic3.draw(f("fig1_framework.png"))
    fig2_signals(f("fig2_signals.png"))
    fig3_coupling_bench(f("fig3_coupling_bench.png"), pd.read_csv(os.path.join(OUT, "e1_coupling.csv")))
    fig4_flow(f("fig4_flow.png"), pd.read_csv(os.path.join(OUT, "e2_flow.csv")))
    fig5_coupling(f("fig5_coupling.png"), pool, load_profiles())
    fig6_divergence(f("fig6_divergence.png"), win, N)
    fig7_onset(f("fig7_onset.png"), pool)
    fig8_dom_modality(f("fig8_dominance_modality.png"), N)
    fig9_real(f("fig9_real.png"), N)
    fig10_delay(f("fig10_delay.png"))
    print("figures written to", FIG)
