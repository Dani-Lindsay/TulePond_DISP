"""Talk schematic: how a cross-fault displacement time series is built (for a TALK slide only).

Geometry is the paper's (Methods, cross-fault time series): one crossing every 100 m along the mapped trace; at each
crossing, pixels 30 to 150 m from the trace on each side, within +-200 m along the local strike; median of each side,
east minus west, at every date. The trace here is a drawn curve with the Hayward's mean strike (144 deg), not the
mapped trace, and the 30 m grid stands for the DISP-S1 pixels.

For the AGU talk only; keep it out of the Science manuscript and its revision (no AI-made schematics there).

Run:  ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig_method_schematic.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from talk_style import mpl_slide_style, out_path, BLUE, VERMILION, GREY

STRIKE = 144.0                       # deg, mean strike of the Hayward Fault (paper)
SPACING = 100.0                      # m between crossings
NEAR, FAR = 30.0, 150.0              # m from the trace, each side
HALF_ALONG = 200.0                   # m, +- along strike
CURV = 1.6e-4                        # 1/m, bend of the drawn trace (illustration only)
NAVY = "#0b2b4c"

mpl_slide_style()


def unit(az):
    a = np.radians(az)
    return np.array([np.sin(a), np.cos(a)])        # (east, north)


T0, E0 = unit(STRIKE), unit(STRIKE - 90)           # along strike (SE), east side (NE)


def trace(s):
    """Point on the drawn trace at along-strike distance s (m)."""
    s = np.atleast_1d(s)
    return s[:, None] * T0 + (CURV * s ** 2)[:, None] * E0


def local_frame(s, ds=1.0):
    t = (trace(s + ds) - trace(s - ds))[0]
    t /= np.hypot(*t)
    e = np.array([-t[1], t[0]])                    # rotate +90 deg: NE for a SE-heading trace
    return t, e


def box(s, n0, n1):
    p, (t, e) = trace(s)[0], local_frame(s)
    return np.array([p + a * t + n * e for a, n in [(-HALF_ALONG, n0), (HALF_ALONG, n0), (HALF_ALONG, n1),
                                                     (-HALF_ALONG, n1)]])


fig, ax = plt.subplots(figsize=(5.6, 5.6))
ax.set_aspect("equal")
ax.axis("off")
L = 650
ax.set_xlim(-L, L)
ax.set_ylim(-L, L)

# 30 m pixel grid (map-aligned)
g = np.arange(-L, L + 1, 30.0)
gx, gy = np.meshgrid(g, g)
ax.plot(gx.ravel(), gy.ravel(), ".", ms=1.6, color="#b8c0c8", zorder=0)

# the boxes of every crossing, stepping south: faint in the north, the crossing in use (s0) solid
s0 = 200.0
s_prev = s0 - SPACING * np.arange(5, 0, -1)                     # the 5 crossings before s0, north to south
for k, sk in enumerate(s_prev):
    a = 0.06 + 0.20 * k / (len(s_prev) - 1)                     # 0.06 (north) to 0.26 (one crossing before s0)
    for n0, n1, c in ((-FAR, -NEAR, BLUE), (NEAR, FAR, VERMILION)):
        ax.add_patch(Polygon(box(sk, n0, n1), closed=True, fc=c, ec="none", alpha=a, zorder=2))
        ax.add_patch(Polygon(box(sk, n0, n1), closed=True, fc="none", ec=NAVY, lw=0.8, alpha=min(1, 3 * a), zorder=2))
ax.add_patch(Polygon(box(s0, -FAR, -NEAR), closed=True, fc=BLUE, ec=NAVY, lw=1.5, alpha=0.95, zorder=3))
ax.add_patch(Polygon(box(s0, NEAR, FAR), closed=True, fc=VERMILION, ec=NAVY, lw=1.5, alpha=0.95, zorder=3))

# fault trace and the crossings every 100 m
s = np.linspace(-1.3 * L, 1.3 * L, 400)
xy = trace(s)
ax.plot(xy[:, 0], xy[:, 1], color=NAVY, lw=3, zorder=4)
sc = np.arange(-800, 801, SPACING)
pc = trace(sc)
ax.plot(pc[:, 0], pc[:, 1], "o", ms=6, mfc="white", mec=NAVY, mew=1.5, zorder=5)
p0 = trace(s0)[0]
ax.plot(*p0, "o", ms=9, mfc=NAVY, mec=NAVY, zorder=6)

# local strike at the crossing
t, e = local_frame(s0)
a = np.array([p0 - 380 * t, p0 + 380 * t])
ax.plot(a[:, 0], a[:, 1], ls=(0, (5, 4)), color="black", lw=1.5, zorder=4)

# labels (horizontal text, leader lines)
kw = dict(fontsize=16, zorder=7)
w_c, e_c = box(s0, -FAR, -NEAR).mean(0), box(s0, NEAR, FAR).mean(0)
ax.annotate("West", w_c, xytext=(-560, -420), color=BLUE, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.2), **kw)
ax.annotate("East", e_c, xytext=(380, -60), color=VERMILION, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=VERMILION, lw=1.2), **kw)
ax.text(260, 560, "Each box: 30–150 m\nfrom the trace,\n400 m along strike", va="top", fontsize=14, color="black", zorder=7)
p1 = trace(400.0)[0]
ax.annotate("A crossing\nevery 100 m", p1, xytext=(420, -260), color=NAVY,
            arrowprops=dict(arrowstyle="-", color=NAVY, lw=1.2), **kw)
ps = p0 + 330 * t
ax.annotate("Local strike", ps, xytext=(-80, -620), color="black",
            arrowprops=dict(arrowstyle="-", color="black", lw=1.2), **kw)

# north arrow
ax.annotate("", xy=(-560, -30), xytext=(-560, -160), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
ax.text(-560, -15, "N", ha="center", va="bottom", fontsize=14)

fig.tight_layout(pad=0.1)
for ext in ("png", "pdf"):
    fig.savefig(out_path(f"method_schematic.{ext}"), transparent=True, bbox_inches="tight", pad_inches=0.05)
print("saved", out_path("method_schematic.png"))
