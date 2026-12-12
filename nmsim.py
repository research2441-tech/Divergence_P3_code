"""nmsim.py - two-leg neuromechanical simulator for Paper 3.

Produces, for one participant and one test, crank-angle-resolved data per window of 45 cycles (30 s at 90 rpm):
  * surface-EMG envelopes of nine muscles per leg, each recorded by two adjacent electrode pairs (split measurement);
  * three-dimensional pedal forces per leg (tangential = effective, normal, medio-lateral);
  * IMU-derived knee frontal-plane excursion per leg;
  * vastus lateralis muscle-oxygen saturation (SmO2) per leg, sampled once per cycle.
and the ground truth: drive asymmetry, transmission (technique) asymmetry, effective-force asymmetry, the
crank-angle coupling slope, the direction of information flow, the oxygenation and EMG onset times near task
failure, and the dominant leg.

Conventions: legs D (dominant by the true functional definition) and N; each leg is described in its own crank
frame (0 deg = top dead centre); 36 bins of 10 deg; asymmetries are D relative to N.
"""
import numpy as np

B = 36                                   # crank bins of 10 deg
CYC = 45                                 # cycles per window (30 s at 90 rpm)
CAD = 90.0                               # rpm
DT = 60.0 / CAD / B                      # seconds per bin (18.5 ms)
EMD = 3                                  # electromechanical delay in bins (about 56 ms)
H = np.array([0.45, 0.35, 0.20])         # force-twitch kernel over bins after the delay
THETA = np.arange(B) * 10.0 + 5.0

# muscle: (burst centre deg, half-width deg, tangential gain, normal gain)
MUSCLES = {
    "GMAX": (80.0, 80.0, 0.9, 0.6), "VL": (40.0, 85.0, 1.0, 1.0), "VM": (40.0, 85.0, 0.8, 0.8),
    "RF": (5.0, 95.0, 0.5, 0.6), "BF": (150.0, 85.0, 0.45, 0.15), "ST": (170.0, 85.0, 0.35, 0.10),
    "GM": (115.0, 85.0, 0.55, 0.55), "GL": (115.0, 85.0, 0.40, 0.40), "TA": (320.0, 85.0, 0.20, 0.05),
}
MNAMES = list(MUSCLES)


def burst(theta, centre, hw):
    d = (theta - centre + 180.0) % 360.0 - 180.0
    return np.where(np.abs(d) < hw, 0.5 * (1 + np.cos(np.pi * d / hw)), 0.0)


U = np.stack([burst(THETA, c, h) for c, h, _, _ in MUSCLES.values()])          # (9, B) activation templates
GT = np.array([v[2] for v in MUSCLES.values()])
GN = np.array([v[3] for v in MUSCLES.values()])


def _shift(a, k):
    return np.roll(a, k, axis=-1)


# direction of the muscular force at the pedal: tangential share depends on crank angle (largest at 90 deg)
TAN = np.clip(np.sin(np.deg2rad(THETA)), 0, None) * 0.85 + 0.15
TAN_FLEX = np.clip(-np.sin(np.deg2rad(THETA)), 0, None) * 0.8 + 0.2               # pulling muscles act in upstroke
FLEXOR = np.array([m in ("BF", "ST", "TA") for m in MNAMES])
W_EFF = (np.where(FLEXOR[:, None], TAN_FLEX[None], TAN[None]) * GT[:, None] * _shift(U, EMD))   # (9, B)
W_COMP = W_EFF.sum(0) / W_EFF.sum(0).max()                                        # composite force sensitivity
GRAV = 0.35 * np.sin(np.deg2rad(THETA))                                           # leg weight, tangential share


def group_params(rng, group):
    """participant-level parameters; trained and untrained differ in technique, its stability and noise"""
    tr = group == "trained"
    p = dict(group=group,
             side_D=rng.choice(["R", "L"], p=[0.6, 0.4]),
             A0=rng.normal(0.10 if tr else 0.14, 0.04),                  # baseline drive asymmetry (log D/N)
             A_slope=rng.normal(0.55, 0.15),                             # fractional fall of drive asymmetry with power
             tau0=rng.normal(0.62 if tr else 0.48, 0.04),                # transmission (technique) of effective force
             dtau_asym0=rng.normal(0.0, 0.015),                          # baseline technique asymmetry
             tau_drop_inc=abs(rng.normal(0.015 if tr else 0.06, 0.02)),  # technique loss of one leg with power
             tau_drop_cp=abs(rng.normal(0.03 if tr else 0.10, 0.03)),    # technique loss of one leg to failure
             drop_leg=rng.choice([1, -1]),                               # +1: N leg loses technique; -1: D leg
             neural_led=rng.random() < (0.7 if tr else 0.4),             # source of the fast asymmetry fluctuations
             sig_mech=0.05 if tr else 0.09,                              # exogenous mechanical variability
             sig_mech_slope=0.2 if tr else 1.2,                          # growth of that variability with power
             emg_noise=rng.uniform(0.25, 0.45),                          # log-envelope noise of one electrode pair
             o2_lag=rng.normal(35.0, 20.0),                              # s, oxygenation onset before EMG onset
             o2_drop=abs(rng.normal(8.0, 2.5)),                          # %SmO2 extra fall of the limiting leg
             t_fail=rng.uniform(600.0, 1200.0) if tr else rng.uniform(420.0, 900.0),
             dom_mag=abs(rng.normal(0.6, 0.3)))
    if p["neural_led"]:
        p.update(sig_x=0.18, sig_m=p["sig_mech"] * 0.5, beta_fb=0.05)
    else:
        p.update(sig_x=0.06, sig_m=p["sig_mech"] * 1.8, beta_fb=0.35)
    return p


def schedule(test, p):
    """window list: relative power p, time-on-task fraction f, phase label"""
    if test == "INC":
        return [dict(p=0.4 + 0.1 * s, f=(s * 6 + k) / 41.0, step=s, phase="inc", t=(s * 6 + k) * 30.0)
                for s in range(7) for k in range(6)]
    n = int(p["t_fail"] // 30)
    return [dict(p=0.8, f=k / max(n - 1, 1), step=k, phase="cp", t=k * 30.0) for k in range(n)]


def fluct(rng, p, n, sig_m_scale):
    """fast asymmetry fluctuations at bin resolution: x drive, y force; feedback from y to x after 4 bins"""
    a, c = 0.85, 0.85
    x = np.zeros(n); m = np.zeros(n); y = np.zeros(n)
    ex = rng.normal(0, p["sig_x"] * np.sqrt(1 - a ** 2), n)
    em = rng.normal(0, p["sig_m"] * sig_m_scale * np.sqrt(1 - c ** 2), n)
    wc = np.tile(W_COMP, n // B + 1)[:n]
    for t in range(8, n):
        x[t] = a * x[t - 1] - p["beta_fb"] * y[t - 4] + ex[t]
        m[t] = c * m[t - 1] + em[t]
        y[t] = wc[t] * (H[0] * x[t - EMD] + H[1] * x[t - EMD - 1] + H[2] * x[t - EMD - 2]) + m[t]
    return x, y


def simulate(rng, p, test):
    """returns a list of window dictionaries with measured signals and their truth"""
    wins = schedule(test, p)
    out = []
    so2 = {"D": 70.0, "N": 70.0}
    tE = p["t_fail"] - 150.0                      # EMG asymmetry onset before failure (constant-power test only)
    tO = tE - p["o2_lag"]
    for w in wins:
        pw, f = w["p"], w["f"]
        # drive asymmetry falls with power; near failure (constant power) it shifts after tE
        A = p["A0"] * (1 - p["A_slope"] * (pw - 0.4) / 0.6)
        if test == "CP" and w["t"] > tE:
            A += 0.25 * (w["t"] - tE) / 150.0 * p["drop_leg"]
        # technique of the losing leg declines with power (incremental) or time (constant power)
        drop = p["tau_drop_inc"] * (pw - 0.4) / 0.6 if test == "INC" else p["tau_drop_cp"] * f ** 2
        tauD = p["tau0"] + p["dtau_asym0"] / 2 - (drop if p["drop_leg"] == -1 else 0.0)
        tauN = p["tau0"] - p["dtau_asym0"] / 2 - (drop if p["drop_leg"] == 1 else 0.0)
        gD, gN = np.exp(A / 2), np.exp(-A / 2)
        # closed-loop drive scale that keeps the target power: mean effective force of both legs = power
        musc = (W_EFF.sum(0))
        effD, effN = tauD * gD * musc.mean(), tauN * gN * musc.mean()
        scale = (2.0 * pw) / (effD + effN)
        sig_scale = 1 + p["sig_mech_slope"] * (pw - 0.4) / 0.6 + (0.8 * f if test == "CP" else 0.0)
        x, y = fluct(rng, p, CYC * B + 60, sig_scale)
        x, y = x[60:].reshape(CYC, B), y[60:].reshape(CYC, B)
        # per-leg drives (muscle-level private variation 0.05) and EMG envelopes with split electrodes
        drv = {}
        emg = {}
        for leg, g, sgn in (("D", gD, 1), ("N", gN, -1)):
            priv = rng.normal(0, 0.05, (CYC, len(MNAMES), 1))
            drv[leg] = scale * g * np.exp(sgn * x[:, None, :] / 2 + priv) * U[None] + 1e-3
            e = []
            for k in range(2):
                noise = rng.normal(0, p["emg_noise"], drv[leg].shape)
                e.append(drv[leg] * np.exp(noise - p["emg_noise"] ** 2 / 2))
            emg[leg] = np.stack(e)                                        # (2, CYC, 9, B)
        # pedal forces: muscular force magnitude split into tangential (technique tau) and normal components
        F = {}
        clean = {}
        for leg, tau, g, sgn in (("D", tauD, gD, 1), ("N", tauN, gN, -1)):
            act = _shift(scale * g * U, EMD)                                  # mean muscle activity after the delay
            S_t = (np.where(FLEXOR[:, None], TAN_FLEX, TAN) * GT[:, None] * act).sum(0)
            S_n = (GN[:, None] * act).sum(0)
            ft = tau * S_t * np.exp(sgn * y / 2) + GRAV                    # fluctuation y carries drive and mechanics
            fn = ((1 - tau) * S_n * 1.6 + 0.6 + 0.35 * np.cos(np.deg2rad(THETA))) * np.exp(sgn * y / 4)
            sway = (0.04 + 0.5 * (p["tau0"] - tau)) * (1 + rng.normal(0, 0.15, (CYC, 1)))
            fml = sway * fn
            clean[leg] = np.stack([ft, fn, fml])
            F[leg] = clean[leg] + rng.normal(0, 0.01, (3, CYC, B))          # (3, CYC, B) measured
            F[leg + "_sway"] = sway[:, 0] * 30.0 + rng.normal(0, 0.4, CYC)    # knee frontal excursion, deg
        # vastus lateralis oxygenation: demand ~ drive, delivery falls in the limiting leg after tO
        for leg, g in (("D", gD), ("N", gN)):
            demand = pw * g
            target = 72.0 - 30.0 * demand
            if test == "CP" and w["t"] > tO:
                lim = (leg == "N") == (p["drop_leg"] == 1)
                if lim:
                    target -= p["o2_drop"] * min(1.0, (w["t"] - tO) / 120.0)
            so2[leg] = target + (so2[leg] - target) * np.exp(-30.0 / 25.0)
        o2 = {leg: so2[leg] + rng.normal(0, 1.2, CYC) for leg in ("D", "N")}
        # truth of the window
        ftD = (tauD * gD * musc).mean(); ftN = (tauN * gN * musc).mean()
        truth = dict(A_act=A, FAI=(ftD - ftN) / (ftD + ftN), tauD=tauD, tauN=tauN, p=pw, f=f, t=w["t"],
                     x_true=x, y_true=y, o2_true=so2["D"] - so2["N"], tE=tE, tO=tO, F_clean=clean)
        out.append(dict(win=w, emg=emg, F=F, o2=o2, truth=truth))
    return out


def dominance_battery(rng, p):
    """six lateral-preference tests: returns self-report side and test scores (positive = right leg stronger)"""
    sgn = 1.0 if p["side_D"] == "R" else -1.0
    z = sgn * p["dom_mag"]
    load = dict(hop=0.55, iso_torque=0.6, sl_power=0.7, step_up=0.45, balance=0.35, kick=0.25)
    scores = {k: l * z + rng.normal(0, 0.35) for k, l in load.items()}
    self_report = "R" if (scores["kick"] + 0.25) > 0 else "L"                  # right-footed bias in self-report
    return self_report, scores
