"""AGU 2026 talk: the supplementary rainfall figure (Fig_S_precip_conditioning) split into slide-sized figures.

Adapted from 12_rain_seasonality.ipynb, cell 19 (section 9), with wy_series and the choice of the tightest rule A
from cell 15 and the p table and best setting from cell 17. Same data, colours, limits and numbers as the paper; only
layout, size and text change.

Nothing is recomputed. The notebook's 3-day storm test is a seeded Monte Carlo (seed 7, 20000 null draws); its result
is read from the files the notebook saved:
    outputs/12_rain_seasonality/tulepond_daily_precip.csv            the daily rain table `rain` (cell 7)
    outputs/12_rain_seasonality/precip_conditioning_events.csv       insar_rain and aa_rain (cell 15)
    outputs/12_rain_seasonality/precip_conditioning_thresholds.csv   rule A scores -> best_rule_a (cell 15)
    outputs/12_rain_seasonality/rain_total_sweep.csv                 the 16 settings and their p (cell 17, 4 d.p.)
    outputs/12_rain_seasonality/12_rain_stats.txt                    the p table as the paper prints it (3 d.p.)
The cell text is the 3-d.p. table of the stats sidecar (the CSV keeps 4 d.p., which can round differently to 3 d.p.);
the cell colour is the CSV p; the two are asserted to agree within 0.0005. Never the FROZEN_* release.

Outputs (talk_style.OUT_DIR): rain_accumulation, rain_storm_test, rain_both (.png and .pdf).

Run from the repository root:
    TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig_rain_split.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talk_style as ts                                      # noqa: E402
from TulePond_filepaths import paths_out, rain_total_days    # noqa: E402

out12 = paths_out["12_rain_seasonality"]
assert "FROZEN" not in out12, "the talk figures read the working data root, never the frozen release"
files = {k: os.path.join(out12, f) for k, f in dict(rain="tulepond_daily_precip.csv", events="precip_conditioning_events.csv",
                                                     thresholds="precip_conditioning_thresholds.csv",
                                                     sweep="rain_total_sweep.csv", stats="12_rain_stats.txt").items()}
for path in files.values():
    assert os.path.exists(path), f"missing input {path}"

# ----------------------------------------------------------------- inputs
rain = pd.read_csv(files["rain"], index_col="date", parse_dates=True)
wy_years = (1980, int(rain.wy.max()))          # cell 15: (complete_wy[0], rain.wy.max()); complete_wy = (1980, 2025), cell 3

event_rain = pd.read_csv(files["events"])
insar_rain = event_rain[event_rain.source == "InSAR"]
aa_rain = event_rain[event_rain.source == "AA"]
n_insar = len(insar_rain)

threshold_scores = pd.read_csv(files["thresholds"])
reached_all = threshold_scores[threshold_scores.n_insar_reached == n_insar]
best_rule_a = reached_all[reached_all.kind == "Y"].sort_values("insar_lag_spread").iloc[0]     # as cell 15

rain_sweep = pd.read_csv(files["sweep"])
n_settings = len(rain_sweep)
best_index = 0                                 # as cell 17: the smallest p, the first in the sweep's order on a tie
for k in range(n_settings):
    if rain_sweep.p.iloc[k] < rain_sweep.p.iloc[best_index]:
        best_index = k
best_sweep = rain_sweep.iloc[best_index]
p_table = rain_sweep.pivot(index="Z_mm", columns="X_d", values="p")

# the p table as printed in the stats sidecar (cell 17 prints p_table with '{value:.3f}')
stats_lines = open(files["stats"]).read().splitlines()
start = [i for i, line in enumerate(stats_lines) if line.startswith("p of each setting")]
assert len(start) == 1, "the p table is not in the stats sidecar once"
header = stats_lines[start[0] + 1].split()
assert header[0] == "X_d" and [int(x) for x in header[1:]] == list(p_table.columns), "p table columns differ"
p_text = {}
for k, Z in enumerate(p_table.index):
    fields = stats_lines[start[0] + 3 + k].split()
    assert int(fields[0]) == Z, f"p table row {k} is Z = {fields[0]}, expected {Z}"
    for X, value in zip(p_table.columns, fields[1:]):
        assert abs(float(value) - p_table.loc[Z, X]) <= 0.0005 + 1e-9, f"Z {Z} X {X}: sidecar {value} vs CSV {p_table.loc[Z, X]}"
        p_text[(Z, X)] = value
print(f"best rule A Y = {best_rule_a.thr:.0f} mm; best storm setting Z {best_sweep.Z_mm:.0f} mm / X {best_sweep.X_d:.0f} d, "
      f"p = {p_text[(int(best_sweep.Z_mm), int(best_sweep.X_d))]}; {n_settings} settings")


def wy_series(wy):
    """One water year of the daily rain with its cumulative total (as cell 15; missing days count as 0 mm)."""
    this_year = rain[rain.wy == wy].copy()
    this_year["cum"] = this_year.prcp_mm.fillna(0).cumsum()
    return this_year


# ----------------------------------------------------------------- slide style
ts.mpl_slide_style()
NOTE_PT = ts.TICK_PT
LW = 1.7                               # line-width scale from the 7.2 in paper figure to the slide
TITLE_PAD = 30
insar_colour = "#D55E00"               # Okabe-Ito vermillion: InSAR (cell 3, insar_bar_colour)
event_colours = ["#0072B2", "#E69F00", "#CC79A7", "#000000", "#56B4E9"]   # cell 19
assert len(event_colours) >= n_insar
array_years_text = f"{int(np.floor(pd.to_datetime(aa_rain.onset_lo).min().year))} to {int(pd.to_datetime(aa_rain.onset_hi).max().year)}"


def place(fig, x, y, w, h):
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])


def title(ax, text, letter=None):
    label = (rf"$\bf{{{letter}}}$  " if letter else "") + text
    ax.set_title(label, loc="left", fontsize=ts.BASE_PT, pad=TITLE_PAD)


def save(fig, name):
    png = ts.out_path(f"{name}.png")
    fig.savefig(png, dpi=ts.DPI)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)
    print("Saved", png, "and .pdf")


def draw_accumulation(ax, letter=None):
    """Paper panel A: every water year's accumulation, the InSAR event years in colour, the onset windows thick."""
    for wy in range(wy_years[0], wy_years[1] + 1):
        this_year = wy_series(wy)
        ax.plot(this_year.dowy, this_year.cum, "-", color="0.8", lw=0.5 * LW, zorder=1)
    for colour, event in zip(event_colours, insar_rain.itertuples()):
        this_year = wy_series(event.wy)
        ax.plot(this_year.dowy, this_year.cum, "-", color=colour, lw=1.2 * LW, zorder=3)
        ax.plot([event.dowy_lo, event.dowy_hi], [event.cum_at_lo, event.cum_at_hi], "-", color=insar_colour, lw=3 * LW,
                solid_capstyle="butt", zorder=4)
        ax.text(370, float(this_year.cum.iloc[-1]), f"WY{event.wy}", color=colour, fontsize=NOTE_PT, ha="left", va="center",
                clip_on=False)                     # direct label of the event year, in its line colour
    for event in aa_rain.itertuples():
        this_year = wy_series(event.wy)
        segment = this_year[(this_year.dowy >= event.dowy_lo) & (this_year.dowy <= event.dowy_hi)]
        ax.plot(segment.dowy, segment.cum, "-", color="0.25", lw=2.2 * LW, alpha=0.7, zorder=2)
    ax.axhline(best_rule_a.thr, color=insar_colour, lw=0.7 * LW, ls="--")
    ax.text(5, best_rule_a.thr + 10, f"{best_rule_a.thr:.0f} mm", fontsize=NOTE_PT, color=insar_colour, va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1), zorder=5)
    ax.set_xlim(1, 366)
    ax.set_xticks([1, 62, 124, 182, 244, 305, 366])
    ax.set_xticklabels(["Oct 1", "Dec 1", "Feb 1", "Apr 1", "Jun 1", "Aug 1", "Oct 1"])
    ts.ylabel_top(ax, "Water-year precipitation (mm)")
    ax.legend(handles=[Line2D([], [], color=insar_colour, lw=3 * LW, label="InSAR onset window"),
                       Line2D([], [], color="0.25", lw=2.2 * LW, alpha=0.7, label=f"Array onset window ({array_years_text})"),
                       Line2D([], [], color="0.8", lw=0.5 * LW, label=f"All water years {wy_years[0]} to {wy_years[1]}")],
              fontsize=NOTE_PT, loc="upper left", bbox_to_anchor=(-0.02, -0.11), borderaxespad=0, frameon=False)
    title(ax, "Onsets against water-year accumulation", letter)


def draw_storm_test(fig, ax, cbar_rect, letter=None):
    """Paper panel B: p of every 3-day storm rule (rows Z, columns X), the number in each cell, the best outlined."""
    p_cmap = plt.get_cmap("magma")
    image = ax.imshow(p_table.values, cmap=p_cmap, vmin=0, vmax=1, aspect="auto")
    for i, Z in enumerate(p_table.index):
        for j, X in enumerate(p_table.columns):
            red, green, blue, _ = p_cmap(float(p_table.loc[Z, X]))
            text_colour = "white" if 0.299 * red + 0.587 * green + 0.114 * blue < 0.5 else "black"
            ax.text(j, i, p_text[(Z, X)], ha="center", va="center", fontsize=ts.BASE_PT, color=text_colour)
    best_row = list(p_table.index).index(best_sweep.Z_mm)
    best_column = list(p_table.columns).index(best_sweep.X_d)
    ax.add_patch(plt.Rectangle((best_column - 0.5, best_row - 0.5), 1, 1, facecolor="none", edgecolor="#56B4E9", lw=2 * LW))
    ax.set_xticks(range(len(p_table.columns)))
    ax.set_xticklabels([f"{X}" for X in p_table.columns])
    ax.set_yticks(range(len(p_table.index)))
    ax.set_yticklabels([f"{Z}" for Z in p_table.index])
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.set_xlabel("X, days before the onset")
    ts.ylabel_top(ax, f"Z, {rain_total_days}-day rain total at Fremont (mm)")
    cax = place(fig, *cbar_rect)
    colour_bar = fig.colorbar(image, cax=cax, orientation="horizontal")
    colour_bar.set_label("p (null: a random day of the season, same water year)", fontsize=NOTE_PT, labelpad=4)
    colour_bar.ax.tick_params(labelsize=NOTE_PT)
    title(ax, f"{rain_total_days}-day storms before the InSAR onsets, {n_settings} rules", letter)


# ----------------------------------------------------------------- figures
W, H, HW = ts.FULL_W, ts.FULL_H, ts.HALF_W
AX_Y = 1.75                            # room below for the legend of A / the x label and colour bar of B
AX_H = H - AX_Y - 0.85                 # room above for the title and the ylabel_top line

fig = plt.figure(figsize=(HW, H))
ax = place(fig, 0.75, AX_Y, HW - 0.75 - 0.95, AX_H)
draw_accumulation(ax)
save(fig, "rain_accumulation")

fig = plt.figure(figsize=(HW, H))
ax = place(fig, 0.70, AX_Y, HW - 0.70 - 0.40, AX_H)
draw_storm_test(fig, ax, (0.70, 0.62, HW - 0.70 - 0.40, 0.16))
save(fig, "rain_storm_test")

fig = plt.figure(figsize=(W, H))
ax_a = place(fig, 0.80, AX_Y, 4.75, AX_H)
ax_b = place(fig, 7.05, AX_Y, W - 7.05 - 0.55, AX_H)
draw_accumulation(ax_a, "A")
draw_storm_test(fig, ax_b, (7.05, 0.62, W - 7.05 - 0.55, 0.16), "B")
save(fig, "rain_both")
