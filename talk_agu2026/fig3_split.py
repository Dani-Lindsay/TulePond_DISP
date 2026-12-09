"""AGU 2026 talk: paper Fig 3 split into slide-sized figures (branch agu2026-talk).

Adapted from 14_paper_figures.ipynb, section 15 (cells 31 and 32). Same inputs, data, colours, limits and numbers as
the paper; only the layout, the size and the text change (slide fonts, horizontal axis labels, no rotated text).

Inputs (the WORKING data root, TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP; never the FROZEN_* release):
    outputs/13_forecast/fig3_inputs.npz                 records, interval ranges and statistics, BPT forecasts
    outputs/12_rain_seasonality/fig3_rain_panel.npz     the rainfall grid of B and the time axis
    outputs/12_rain_seasonality/fig3_onset_windows.csv  the onset windows
    outputs/11_alignment_arrays/aa_insar_stacks.csv     the InSAR stack at HRKT
    external_inputs/.../HRKT.csv                        the HRKT array file (utils.load_aa)
Nothing is recomputed: there are no random draws in Fig 3.

Outputs (talk_style.OUT_DIR): fig3_hrkt_history, fig3_onsets_rain, fig3_intervals, fig3_forecast,
fig3_intervals_forecast (.png and .pdf).

Run from the repository root:
    TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig3_split.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talk_style as ts                                      # noqa: E402
import insar_utils as utils                                  # noqa: E402
from TulePond_filepaths import common_paths, paths_out, forecast_issue_date   # noqa: E402

assert "FROZEN" not in paths_out["13_forecast"], "the talk figures read the working data root, never the frozen release"

# ----------------------------------------------------------------- inputs (as cell 31)
fig3_inputs_file = os.path.join(paths_out["13_forecast"], "fig3_inputs.npz")
rain_panel_file = os.path.join(paths_out["12_rain_seasonality"], "fig3_rain_panel.npz")
windows_file = os.path.join(paths_out["12_rain_seasonality"], "fig3_onset_windows.csv")
aa_stacks_file = os.path.join(paths_out["11_alignment_arrays"], "aa_insar_stacks.csv")
for path in (fig3_inputs_file, rain_panel_file, windows_file, aa_stacks_file):
    assert os.path.exists(path), f"missing input {path}"

insar_colour = "#D55E00"               # Okabe-Ito vermillion: InSAR
array_colour = "#0072B2"               # Okabe-Ito blue: the alignment array
combined_colour = "#CC79A7"            # Okabe-Ito reddish purple: the combined record
onset_line_colour = "#E69F00"          # Okabe-Ito orange: InSAR onset lines
wet_shade_colour = "#56B4E9"           # Okabe-Ito sky blue: the wet season
colours = {"A_insar": insar_colour, "B_aa_dense_noLP": array_colour, "C_merged": combined_colour}
labels = {"A_insar": "InSAR", "B_aa_dense_noLP": "Array", "C_merged": "Combined"}

fig3_in = np.load(fig3_inputs_file)
print("Fig 3 inputs:", str(fig3_in["provenance"]))
assert str(fig3_in["forecast_issue_date"]) == forecast_issue_date, "fig3_inputs.npz is for another issue date"
shown = fig3_in["records"].tolist()
grid = fig3_in["grid"]
last_obs_day_yr = float(fig3_in["last_obs_day_yr"])
data_end_yr = float(fig3_in["data_end_yr"])
wet_years = fig3_in["wet_season_yr"]
interval_stats, interval_shortest, interval_longest, forecast_curves = {}, {}, {}, {}
for k, cat_name in enumerate(shown):
    interval_stats[cat_name] = dict(mean_yr=float(fig3_in["interval_mean_yr"][k]), sd_yr=float(fig3_in["interval_sd_yr"][k]),
                                    n_intervals=int(fig3_in["n_intervals"][k]))
    interval_shortest[cat_name] = fig3_in[f"interval_shortest_{cat_name}"]
    interval_longest[cat_name] = fig3_in[f"interval_longest_{cat_name}"]
    forecast_curves[cat_name] = fig3_in["bpt_cdf"][k]

rain_panel = np.load(rain_panel_file)
windows = pd.read_csv(windows_file)
aa_stacks = pd.read_csv(aa_stacks_file)
hrkt = utils.load_aa(common_paths["aa_dir"], "HRKT")
hrkt_stack = aa_stacks[aa_stacks.code == "HRKT"]
x0 = float(rain_panel["x0"])
x1 = float(rain_panel["x1"])
dense_era_end = float(rain_panel["dense_era_end"])
assert np.allclose(np.sort(windows.query("src == 'insar'").onset_lo), np.sort(fig3_in["insar_onset_lo"]), rtol=0, atol=1e-6)
assert np.allclose(np.sort(windows.query("src == 'aa_dense'").onset_lo), np.sort(fig3_in["aa_dense_onset_lo"]), rtol=0, atol=1e-6)

# ----------------------------------------------------------------- slide style
ts.mpl_slide_style()
NOTE_PT = ts.TICK_PT                   # in-plot notes and legends: 14 pt (talk rule: nothing under 14 pt)
LW = 1.7                               # line-width scale from the 7.2 in paper figure to the 12.3 in slide
TITLE_PAD = 30                         # points between the axes top and its title: room for ylabel_top
LEGEND_KW = dict(fontsize=NOTE_PT, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)


def place(fig, x, y, w, h):
    """Axes at a position given in inches (lower-left x, y; width w, height h)."""
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])


def title(ax, text, letter=None, pad=TITLE_PAD):
    """Panel title, top left; a bold capital letter in front when the figure has more than one panel."""
    label = (rf"$\bf{{{letter}}}$  " if letter else "") + text
    ax.set_title(label, loc="left", fontsize=ts.BASE_PT, pad=pad)


def save(fig, name):
    png = ts.out_path(f"{name}.png")
    fig.savefig(png, dpi=ts.DPI)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)
    print("Saved", png, "and .pdf")


def onset_bar(ax, x, day_lo, day_hi, color, lw):
    """Vertical bar from day_lo to day_hi of the water year at x, wrapping across 1 October (as cell 31)."""
    segments = [(day_lo, day_hi)] if day_hi >= day_lo else [(day_lo, 366), (1, day_hi)]
    for segment_lo, segment_hi in segments:
        ax.plot([x, x], [segment_lo, segment_hi], "-", color=color, lw=lw, solid_capstyle="butt", zorder=5)
    for y in (day_lo, day_hi):
        ax.plot([x - 0.28, x + 0.28], [y, y], "-", color=color, lw=lw * 0.8, zorder=5)


def year_axis(ax):
    ax.set_xlim(x0, x1)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))


# ----------------------------------------------------------------- panel drawers
def draw_history(ax, note_pt=NOTE_PT, inset_ticks=(2016, 2018, 2020, 2022, 2024), detections_x=1983.55,
                 loma_y=0.04, detection_labels=True):
    """Paper panel A: the HRKT record with detections, annual surveys, InSAR overlay and the 2015+ inset.
    note_pt, inset_ticks and detections_x let the narrower slide-slot version (8.3 in) keep its notes apart."""
    ax.plot(hrkt.year, hrkt.cum_mm, "o", ms=1.6 * LW, color=array_colour, lw=0.6 * LW, ls="-", zorder=3,
            label=f"Alignment array ({hrkt.year.min():.0f} to {hrkt.year.max():.0f})")
    ax.plot(hrkt_stack.date, hrkt_stack.slip_mm, "-", lw=0.8 * LW, color=insar_colour, zorder=5,
            label=f"InSAR FP stack (n = {int(hrkt_stack.n_crossings.iloc[0])})")
    for i, window in enumerate(windows.query("src == 'aa_dense'").itertuples()):
        ax.axvspan(window.onset_lo, window.onset_hi, color=array_colour, alpha=0.20, lw=0, zorder=1,
                   label="Alignment array detection" if i == 0 else None)
    ax.axvspan(dense_era_end, float(rain_panel["insar_start"]), color="0.5", alpha=0.25, lw=0, zorder=0, label="Annual surveys")
    for i, step_epoch in enumerate(windows.query("src == 'insar'").onset_lo):
        ax.axvline(step_epoch, color=onset_line_colour, lw=0.9 * LW, ls="--", zorder=2, label="InSAR detection" if i == 0 else None)
    ax.axvline(float(rain_panel["loma_prieta"]), color="0.25", lw=0.7 * LW, ls=":", zorder=2)
    ax.text(float(rain_panel["loma_prieta"]) + 0.3, loma_y, "Loma Prieta", transform=ax.get_xaxis_transform(), fontsize=note_pt,
            color="0.25", ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    # direct labels in place of the paper's legend (ten rules); positions in data units, clear of the curve
    ax.text(1994.6, 45, "Alignment array", color=array_colour, fontsize=ts.BASE_PT, ha="left", va="top", zorder=6)
    ax.text(2019.5, 256, "InSAR", color=insar_colour, fontsize=ts.BASE_PT, ha="left", va="bottom", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))     # crosses one dashed line, backed
    ax.text(0.5 * (dense_era_end + float(rain_panel["insar_start"])), -12, "Annual surveys", color="0.3", fontsize=note_pt,
            ha="center", va="bottom", zorder=6)
    if detection_labels:
        ax.text(detections_x, -12, "Array detections", color=array_colour, fontsize=note_pt, ha="left", va="bottom", zorder=6)
    first_insar_step = float(windows.query("src == 'insar'").onset_lo.min())
    if detection_labels:
        ax.text(first_insar_step, 1.01, "InSAR detections", transform=ax.get_xaxis_transform(), color=onset_line_colour,
            fontsize=note_pt, ha="left", va="bottom")                           # above the dashed lines, at the 2017 line
    ts.ylabel_top(ax, "Cumulative slip (mm)")
    ax.set_xlabel("Year")
    year_axis(ax)
    # HRKT since 2015 as an inset, zeroed at its first survey (as cell 32)
    zoom_t0 = 2015.0
    recent = hrkt[hrkt.year >= zoom_t0]
    zero = float(recent.cum_mm.iloc[0])
    inset = ax.inset_axes([0.06, 0.50, 0.40, 0.46])
    inset.plot(recent.year, recent.cum_mm - zero, "o", ms=1.6 * LW, color=array_colour, lw=0.6 * LW, ls="-")
    inset.plot(hrkt_stack.date, hrkt_stack.slip_mm - zero, "-", lw=0.7 * LW, color=insar_colour)
    for step_epoch in windows.query("src == 'insar'").onset_lo:
        inset.axvline(step_epoch, color="0.7", lw=0.5 * LW, ls="--", zorder=0)
    inset.set_xlim(zoom_t0, data_end_yr)
    inset.set_xticks(list(inset_ticks))
    inset.set_yticks([0, 20, 40, 60])                  # the paper's inset ticks
    inset.tick_params(labelsize=note_pt, length=3, pad=2)
    for side in ("top", "right"):
        inset.spines[side].set_visible(True)
    inset.text(0.04, 0.95, "HRKT since 2015", transform=inset.transAxes, fontsize=note_pt, va="top")


def draw_onsets(fig, ax):
    """Paper panel B: onset windows on the water year over the 7-day rainfall."""
    rain_cmap = LinearSegmentedColormap.from_list("rain", list(rain_panel["rain_colours"]))
    density_max = float(rain_panel["density_max"])
    density_days = int(rain_panel["density_days"])
    mesh = ax.pcolormesh(rain_panel["x_edges"], np.arange(-0.5, 367.5), rain_panel["rain_grid"], cmap=rain_cmap, vmin=0,
                         vmax=density_max, shading="flat", rasterized=True, zorder=0)
    for window in windows.itertuples():
        bar_colour = "0.15" if window.src == "aa_dense" else insar_colour
        onset_bar(ax, window.onset_mid, window.dowy_lo, window.dowy_hi, bar_colour, 1.4 * LW)
    ax.set_ylim(366, 1)
    ax.set_yticks([1, 62, 124, 182, 244, 305, 366])
    ax.set_yticklabels(["Oct 1", "Dec 1", "Feb 1", "Apr 1", "Jun 1", "Aug 1", "Oct 1"])
    ax.set_xlabel("Year")
    ts.ylabel_top(ax, "Day of water year")
    ax.add_patch(plt.Rectangle((0.60, 0.03), 0.39, 0.29, transform=ax.transAxes, facecolor="white", edgecolor="none",
                               alpha=0.85, zorder=4))
    cax = ax.inset_axes([0.63, 0.10, 0.33, 0.045])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max")
    cb.set_label(f"Precipitation, {density_days}-day total (mm)", fontsize=NOTE_PT, labelpad=4)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=NOTE_PT, length=3, pad=2)
    ax.legend(handles=[Line2D([], [], color="0.15", lw=1.4 * LW, label="Alignment array onset window"),
                       Line2D([], [], color=insar_colour, lw=1.4 * LW, label="InSAR onset window")], loc="lower left", **LEGEND_KW)
    year_axis(ax)
    for side in ("top", "right"):                      # the rain grid fills the frame, as in the paper
        ax.spines[side].set_visible(True)


def draw_intervals(ax, letter=None, pad=TITLE_PAD):
    """Paper panel C: repeat-interval ranges per record, mean +- SD marked and written."""
    tick_labels = []
    for j, cat_name in enumerate(shown):
        shortest = interval_shortest[cat_name]
        longest = interval_longest[cat_name]
        rows_y = j + np.linspace(-0.15, 0.15, len(shortest))
        ax.hlines(rows_y, shortest, longest, color=colours[cat_name], lw=1.6 * LW)
        mean_yr = interval_stats[cat_name]["mean_yr"]
        sd_yr = interval_stats[cat_name]["sd_yr"]
        assert interval_stats[cat_name]["n_intervals"] == len(shortest)
        ax.plot([mean_yr, mean_yr], [j - 0.3, j + 0.3], "-", color=colours[cat_name], lw=1.5 * LW)
        ax.text(mean_yr, j + 0.36, f"{mean_yr:.2f} $\\pm$ {sd_yr:.2f} yr", ha="center", va="top", fontsize=ts.BASE_PT,
                color=colours[cat_name])
        tick_labels.append(f"{labels[cat_name]}\n(n = {len(shortest)})")
        print(f"Talk Fig 3C {labels[cat_name]}: {len(shortest)} intervals, mean {mean_yr:.3f} yr, SD {sd_yr:.3f} yr")
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels(tick_labels, fontsize=ts.BASE_PT, linespacing=1.1)
    for tick_label, cat_name in zip(ax.get_yticklabels(), shown):     # direct labels in the record's colour
        tick_label.set_color(colours[cat_name])
    ax.set_ylim(len(shown) - 0.35, -0.6)
    ax.set_xlim(0, 6)
    ax.set_xlabel("Repeat interval (yr)")
    title(ax, "SSE repeat intervals", letter, pad=pad)


def draw_forecast(ax, letter=None):
    """Paper panel D: BPT cumulative probability of the next SSE per record, last observation, wet season."""
    ax.axvspan(wet_years[0], wet_years[1], color=wet_shade_colour, alpha=0.15, lw=0)
    for cat_name in shown:
        ax.plot(grid, forecast_curves[cat_name], "-", color=colours[cat_name], lw=1.2 * LW, label=labels[cat_name])
    ax.axvline(last_obs_day_yr, color="0.3", lw=0.7 * LW, ls="-.")
    wet_text = f"Wet season\n{int(np.floor(wet_years[0]))}\u2013{str(int(np.floor(wet_years[1])))[-2:]}"    # Oct to Apr
    ax.text(wet_years[1] + 0.04, 0.955, wet_text, fontsize=NOTE_PT, color="0.3", ha="left", va="top")   # top right of the band
    ax.text(last_obs_day_yr - 0.08, 0.55, "Last\nobservation", fontsize=NOTE_PT, color="0.3", va="center", ha="right")
    ax.set_xlim(2025.5, 2030.0)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Year")
    ts.ylabel_top(ax, "Cumulative probability")
    title(ax, "Probability of the next SSE", letter)
    leg = ax.legend(loc="lower right", handlelength=1.2, handletextpad=0.5, borderpad=0.3, labelspacing=0.3, **LEGEND_KW)
    for text, cat_name in zip(leg.get_texts(), shown):
        text.set_color(colours[cat_name])


# ----------------------------------------------------------------- figures
W, H, HW = ts.FULL_W, ts.FULL_H, ts.HALF_W
BOTTOM = 0.85                          # x tick labels + x label
AX_H = H - BOTTOM - 0.85               # leaves room for the title line and the ylabel_top line

# 1. HRKT history (paper A), full width
fig = plt.figure(figsize=(W, H))
ax = place(fig, 0.75, BOTTOM, W - 0.95, AX_H)
draw_history(ax)
title(ax, "HRKT alignment array, detected events shaded")
save(fig, "fig3_hrkt_history")

# 2. onsets on the water year over the rain (paper B), full width
fig = plt.figure(figsize=(W, H))
ax = place(fig, 0.85, BOTTOM, W - 1.05, AX_H)
draw_onsets(fig, ax)
title(ax, "Onset windows on the water year, over 7-day rainfall")
save(fig, "fig3_onsets_rain")

# 3. repeat intervals (paper C), half width
fig = plt.figure(figsize=(HW, H))
ax = place(fig, 1.35, BOTTOM, HW - 1.55, AX_H + 0.35)          # no y label line above C: the axes take its room
draw_intervals(ax, pad=8)
save(fig, "fig3_intervals")

# 4. forecast (paper D), half width
fig = plt.figure(figsize=(HW, H))
ax = place(fig, 0.75, BOTTOM, HW - 1.15, AX_H)
draw_forecast(ax)
save(fig, "fig3_forecast")

# 5. intervals and forecast side by side, full width
fig = plt.figure(figsize=(W, H))
ax_c = place(fig, 1.35, BOTTOM, 4.45, AX_H)
ax_d = place(fig, 6.95, BOTTOM, W - 6.95 - 0.45, AX_H)
draw_intervals(ax_c, "A")
draw_forecast(ax_d, "B")
save(fig, "fig3_intervals_forecast")

# 6. HRKT history at its slot on the slide "SSEs at the HRKT alignment array since the 1980s" (Dani, 9 Dec: the
# full-width figure was squeezed into an 8.31 x 4.88 in box beside the text; drawn at that size, insert at 100 %)
SLOT_W, SLOT_H = 8.3, 4.9
fig = plt.figure(figsize=(SLOT_W, SLOT_H))
ax = place(fig, 0.75, BOTTOM, SLOT_W - 0.95, SLOT_H - BOTTOM - 0.85)
draw_history(ax, note_pt=ts.SMALL_PT, inset_ticks=(2016, 2020, 2024),
             detection_labels=False)                 # Dani 9 Dec: no "Array detections" / "InSAR detections" labels
title(ax, "HRKT alignment array, detected events shaded")
save(fig, "fig3_hrkt_history_slot")
