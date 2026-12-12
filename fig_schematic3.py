"""Fig. 1 - framework of Paper 3 (grayscale block diagram) with a layout check."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw(path):
    fig = plt.figure(figsize=(7.2, 3.7))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 51); ax.axis("off")
    boxes = {}
    W, G = 16.9, 3.4
    X0 = (100 - (5 * W + 4 * G)) / 2
    X = [X0 + k * (W + G) for k in range(5)]

    def box(key, col, y, h, title, body, fill="white", dashed=False):
        x = X[col]
        ax.add_patch(FancyBboxPatch((x, y), W, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fill, ec="black",
                                    lw=0.9, ls=(0, (3, 2)) if dashed else "-"))
        ax.text(x + W / 2, y + h - 1.6, title, ha="center", va="top", fontsize=6.9, fontweight="bold")
        ax.text(x + W / 2, y + h - 5.0, body, ha="center", va="top", fontsize=6.2, linespacing=1.25)
        boxes[key] = (x, y, W, h)

    def arrow(p, q, dashed=False):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", shrinkA=0, shrinkB=0,
                    mutation_scale=8, linestyle=(0, (3, 2)) if dashed else "-"))

    R = lambda k: (boxes[k][0] + W, boxes[k][1] + boxes[k][3] / 2)
    L = lambda k: (boxes[k][0], boxes[k][1] + boxes[k][3] / 2)
    T = lambda k: (boxes[k][0] + W / 2, boxes[k][1] + boxes[k][3])
    Bt = lambda k: (boxes[k][0] + W / 2, boxes[k][1])

    y1, h1 = 34.0, 16.0
    box("rec", 0, y1, h1, "Bilateral recordings", "EMG of 9 muscles,\n3-D pedal forces,\nknee IMU, VL NIRS;\ntwo tests", "#F2F2F2")
    box("ali", 1, y1, h1, "Alignment", "shared crank trigger;\n10° bins; 45-cycle\nwindows; delay $\\delta$")
    box("dom", 2, y1, h1, "Dominance battery", "six lateral tests;\nscaled composite\nassigns D and N")
    box("rel", 3, y1, h1, "EMG reliability", "two electrode pairs\nper muscle: noise\n$\\hat{\\sigma}^2$ and $\\lambda(\\theta)$")
    box("idx", 4, y1, h1, "Asymmetry indices", "$\\hat{x}(\\theta)$, $\\hat{y}(\\theta)$;\nAAI, FAI and IE\nper cycle and window", "#F2F2F2")
    for a, b in (("rec", "ali"), ("ali", "dom"), ("dom", "rel"), ("rel", "idx")):
        arrow(R(a), L(b))

    y2, h2 = 1.5, 19.0
    box("cou", 0, y2, h2, "Coupling index", "activation versus\nforce asymmetry at\neach crank angle,\ndilution removed", "#F2F2F2")
    box("flo", 1, y2, h2, "Directed flow", "Gaussian transfer\nentropy; reversal\ndifference and\njackknife $z$")
    box("div", 2, y2, h2, "Divergence states", "slope tests over\n6-min spans;\nprevalence corrected\nfor misclassification")
    box("ons", 3, y2, h2, "Onset lead", "ramp onsets of\n$\\mathrm{O_2}$ and EMG\nasymmetry near\ntask failure")
    box("mod", 4, y2, h2, "Modality check", "which signal\nstands in for force:\ncross-validated\nAUC")

    ybus = 27.0
    xi, yi = Bt("idx")
    ax.plot([xi, xi], [yi, ybus], color="black", lw=0.9)
    ax.plot([T("cou")[0], T("mod")[0]], [ybus, ybus], color="black", lw=0.9)
    for k in ("cou", "flo", "div", "ons", "mod"):
        arrow((T(k)[0], ybus), T(k))
    fig.savefig(path, dpi=400)
    return fig


def check(fig):
    """problems: boxes outside the canvas, touching boxes, text outside its box"""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); ax = fig.axes[0]
    full = ax.get_window_extent(r)
    patches = [p.get_window_extent(r) for p in ax.patches]
    bad = []
    for p in patches:
        if p.x0 < full.x0 + 2 or p.x1 > full.x1 - 2 or p.y0 < full.y0 + 2 or p.y1 > full.y1 - 2:
            bad.append("box outside canvas")
    for i, a in enumerate(patches):
        for b in patches[i + 1:]:
            if a.overlaps(b):
                bad.append("boxes overlap")
    for t in [t for t in ax.texts if t.get_text()]:
        bb = t.get_window_extent(r)
        host = [p for p in patches if p.contains(*bb.p0) or p.contains(bb.x0, bb.y1)]
        if not host or not (host[0].x0 + 2 <= bb.x0 and bb.x1 <= host[0].x1 - 2 and host[0].y0 + 1 <= bb.y0 and bb.y1 <= host[0].y1 - 1):
            bad.append(t.get_text()[:25])
    return bad


if __name__ == "__main__":
    import sys
    f = draw(sys.argv[1] if len(sys.argv) > 1 else "fig1_framework.png")
    print(check(f))
