"""AGU 2026 talk: schematic of the step detector of notebook 04 (section 4), for the slide
"SSEs at the HRKT alignment array since the 1980s".

Dani, 9 Dec: "I need the scheme for the 3 mean before and after to find the steps" (her sketch: three points on a
lower level, three on a higher level with a step between them, and below them a spike at the step). A schematic for
the talk only (Science's AI rules cover the manuscript, not talks).

What it shows (notebook 04, step_statistic and detect): after the rate and annual cycle are removed, the step
statistic at every gap between acquisitions is the mean of the next win_n = 3 residuals minus the mean of the previous
3. Gaps where it exceeds k_sigma = 3 robust standard deviations of the statistic are flagged; flags closer than
merge_yr are one event and the largest statistic is kept. Top: the residuals, with the two 3-point means at the step.
Bottom: the statistic at every gap (computed here from the drawn points with the same formula) and the threshold.
The points are drawn by hand to show the rule, not data: no axis numbers. The threshold height is schematic.

This is the InSAR detector. The alignment-array detector (notebook 11, Methods M8) is fig_aa_detector_schematic.py.

Run from the repo root:  python talk_agu2026/fig_step_detector_schematic.py
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talk_style as ts

INK = "#1f3b57"                 # the slide's dark blue (Dani's sketch)
MEAN_BEFORE = "#2f6db3"
MEAN_AFTER = "#d55e00"
PT = 12
WIN_N = 3                       # notebook 04 win_n: acquisitions on each side of the gap

plt.rcParams.update({"font.family": "Arial", "font.size": PT, "axes.linewidth": 1.0})

# hand-placed residuals (rate and annual cycle removed) at equally spaced acquisitions, one step between 5 and 6
t = np.arange(12, dtype=float)
residual = np.array([0.15, -0.25, 0.2, -0.1, 0.3, -0.2, 2.75, 3.2, 2.85, 3.1, 2.8, 3.15])
step_gap = 6                    # the step lies between acquisition 5 and 6


def step_statistic(dates, values, n_window):
    """notebook 04 step_statistic: mean of the next n_window values minus the mean of the previous n_window."""
    gaps, stats = [], []
    for i in range(n_window, len(dates) - n_window + 1):
        gaps.append(0.5 * (dates[i - 1] + dates[i]))
        stats.append(values[i:i + n_window].mean() - values[i - n_window:i].mean())
    return np.array(gaps), np.array(stats)


gap_t, stat = step_statistic(t, residual, WIN_N)
peak = int(np.argmax(stat))
assert np.isclose(gap_t[peak], 0.5 * (t[step_gap - 1] + t[step_gap])), "the statistic does not peak at the drawn step"
threshold = 2.2                 # schematic height of 3 robust sigma: only the peak gap and none of its neighbours above
assert stat[peak] > threshold and np.sort(stat)[-2] < threshold, "threshold should pass the peak only"

fig, (ax, ax_s) = plt.subplots(2, 1, figsize=(3.9, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1], hspace=0.25))

# top: residuals, the 3 before and 3 after the step highlighted with their means
before = slice(step_gap - WIN_N, step_gap)
after = slice(step_gap, step_gap + WIN_N)
others = np.ones(t.size, bool)
others[before] = False
others[after] = False
ax.plot(t[others], residual[others], "o", color="0.7", ms=6, zorder=2)
ax.plot(t[before], residual[before], "o", color=INK, ms=7, mec="white", mew=0.8, zorder=3)
ax.plot(t[after], residual[after], "o", color=INK, ms=7, mec="white", mew=0.8, zorder=3)
mean_b, mean_a = residual[before].mean(), residual[after].mean()
ax.plot([t[before][0] - 0.35, t[before][-1] + 0.35], [mean_b, mean_b], color=MEAN_BEFORE, lw=2.4, zorder=1)
ax.plot([t[after][0] - 0.35, t[after][-1] + 0.35], [mean_a, mean_a], color=MEAN_AFTER, lw=2.4, zorder=1)
ax.text(t[before][1], mean_b - 0.75, "Mean of 3\nbefore", ha="center", va="top", color=MEAN_BEFORE, fontsize=PT)
ax.text(t[after][1], mean_a + 0.75, "Mean of 3 after", ha="center", va="bottom", color=MEAN_AFTER, fontsize=PT)
gap_x = gap_t[peak]
ax.annotate("", xy=(gap_x, mean_a), xytext=(gap_x, mean_b),
            arrowprops=dict(arrowstyle="<->", color="black", lw=1.2, shrinkA=0, shrinkB=0))
ax.set_ylim(-2.0, 5.0)
ax.text(-0.6, 5.0, "Residual (rate + annual removed)", ha="left", va="bottom", fontsize=PT)

# bottom: the statistic at every gap, with the threshold
ax_s.vlines(gap_t, 0, stat, color="0.6", lw=1.6)
ax_s.vlines(gap_t[peak], 0, stat[peak], color=INK, lw=2.4)
ax_s.axhline(0, color="black", lw=1.0)
ax_s.axhline(threshold, color="0.35", ls="--", lw=1.2)
ax_s.text(11.4, threshold + 0.15, "3σ", ha="right", va="bottom", fontsize=PT, color="0.35")
ax_s.text(gap_t[peak] + 0.3, stat[peak], "Step detected", ha="left", va="center", fontsize=PT, color=INK)
ax_s.set_ylim(-0.4, stat.max() + 0.6)
ax_s.text(-0.6, stat.max() + 0.6, "After minus before", ha="left", va="bottom", fontsize=PT)

for a in (ax, ax_s):
    a.set_xticks([])
    a.set_yticks([])
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
ax.spines["bottom"].set_visible(False)
ax_s.spines["bottom"].set_visible(False)        # the zero line is drawn instead
ax_s.set_xlim(-0.6, 11.6)
ax_s.set_xlabel("Time", fontsize=PT)
fig.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.08)
for ext in ("png", "pdf"):
    fig.savefig(ts.out_path(f"step_detector_schematic.{ext}"), dpi=ts.DPI, transparent=False, facecolor="white")
print("Saved to:", ts.out_path("step_detector_schematic.png"))
