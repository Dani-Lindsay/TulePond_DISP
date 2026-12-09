"""AGU 2026 talk: schematic of the alignment-array event detector (notebook 11, section 6), for the slide
"SSEs at the HRKT alignment array since the 1980s".

Dani, 9 Dec: "can you do me a schematic for the detector to go on this slide"; later the same day, after learning that
the array and InSAR detectors differ: "give me the corrected schematic". This is the ARRAY detector (paper Methods M8);
the InSAR detector (notebook 04, 3 acquisitions before / 3 after) is fig_step_detector_schematic.py. Restored from
commit 2086a6c, where it was first drawn. A schematic for the talk only (Science's AI rules cover the manuscript).

What it shows (notebook 11 section 6): the surveys of the bimonthly era; each survey interval's step is compared with
the step the inter-event rate predicts over that interval (dashed line, rate x interval length); an interval whose
step exceeds that by more than 6 mm is an event window (shaded, the array detections' colour on the slide), and the
onset is equally likely anywhere inside it. The points are drawn by hand to show the rule, not data: no axis numbers.

Run from the repo root:  python talk_agu2026/fig_aa_detector_schematic.py   (writes aa_detector_schematic.png/pdf)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talk_style as ts

ARRAY_BLUE = "#2f6db3"          # the slide's alignment-array blue
WINDOW_BLUE = "#c6dbef"         # the slide's shaded array detections
PT = 12

plt.rcParams.update({"font.family": "Arial", "font.size": PT, "axes.linewidth": 1.0})

# hand-placed survey times (about every two months) and slips: a slope (the inter-event rate), small scatter, one step
rate = 1.0                                               # slip per time unit, schematic
t = np.array([0.0, 1.0, 2.1, 3.0, 4.0, 5.1, 6.0, 7.0, 8.1, 9.0])
scatter = np.array([0.0, 0.35, -0.25, 0.2, -0.1, 0.25, -0.2, 0.3, -0.15, 0.1])
event_after = 4                                          # the step falls between surveys 4 and 5
step = 5.0
u = rate * t + scatter + np.where(np.arange(t.size) > event_after, step, 0.0)

fig, ax = plt.subplots(figsize=(3.9, 2.9))
t0, t1 = t[event_after], t[event_after + 1]
ax.axvspan(t0, t1, color=WINDOW_BLUE, zorder=0)
# expected step over the interval from the inter-event rate: the rate line from the survey before the window
t_line = np.array([t0 - 0.6, t1 + 0.6])
ax.plot(t_line, u[event_after] + rate * (t_line - t0), ls="--", color="0.35", lw=1.3, zorder=1)
ax.plot(t, u, "-o", color=ARRAY_BLUE, lw=1.4, ms=6, mec="white", mew=0.8, zorder=3)
# observed minus expected at the survey after the window
expected = u[event_after] + rate * (t1 - t0)
ax.annotate("", xy=(t1 + 0.28, u[event_after + 1]), xytext=(t1 + 0.28, expected),
            arrowprops=dict(arrowstyle="<->", color="black", lw=1.3, shrinkA=0, shrinkB=0))
ax.text(t1 + 0.45, 0.5 * (expected + u[event_after + 1]), "Step above\ninter-event rate\n> 6 mm", va="center",
        ha="left", fontsize=PT)
ax.text(0.5 * (t0 + t1), u.max() + 1.6, "Event\nwindow", ha="center", va="top", fontsize=PT, color="black")
ax.text(-0.4, u.max() + 0.2, "Surveys every\n~2 months", ha="left", va="top", fontsize=PT, color=ARRAY_BLUE)
ax.text(t1 + 0.45, expected - 0.55, "Inter-event rate", ha="left", va="top", fontsize=PT - 1, color="0.35")

ax.set_xlim(-0.6, 10.6)
ax.set_ylim(-1.2, u.max() + 1.8)
ax.set_xticks([])
ax.set_yticks([])
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlabel("Time", fontsize=PT)
ax.text(-0.6, u.max() + 1.8, "Slip", ha="left", va="bottom", fontsize=PT)   # horizontal y label (no vertical text)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(ts.out_path(f"aa_detector_schematic.{ext}"), dpi=ts.DPI, transparent=False, facecolor="white")
print("Saved to:", ts.out_path("aa_detector_schematic.png"))
