"""AGU 2026 talk: the paper's six-panel cross-fault series (figS_hovmoller_6panel) split into three slide figures.

Run from the repo root:
    TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig_hovmoller.py

Data, masking, colour map (Crameri vik, no data white), colour limits, the blank columns for gaps longer than 45 d, the
five Tule Pond onset arrows (on the paper's panels A, B, D, F, and in the talk also C) and the Tule Pond bar are those of
14_paper_figures.ipynb section 16 (cell 34). Only layout, size and text change. The dashed "Fig. 1B window" is not drawn.

Outputs (talk_style.OUT_DIR):
    hov_los_asc_desc   paper A, B: ascending and descending LOS, cumulative
    hov_up_fp          paper E, F: vertical and fault-parallel from the two-track decomposition
    hov_los_detrended  paper C, D: ascending and descending LOS, one line removed per crossing (backup)
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cmcrameri import cm as cmc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import creep_profiles as cp                                       # noqa: E402
import insar_utils as utils                                       # noqa: E402
from TulePond_filepaths import (common_paths, paths_out, insar_dic_list, max_interp_gap_days,  # noqa: E402
                                az_smooth_n)
from talk_style import (mpl_slide_style, ylabel_top, out_path, FULL_W, FULL_H, BASE_PT, TICK_PT, DPI)  # noqa: E402

for p in (paths_out["03_creep_timeseries"], paths_out["04_event_detection"], common_paths["fault_profiles"]):
    assert "FROZEN_" not in str(p), f"refusing to read the frozen release: {p}"

# ----------------------------------------------------------------- data: notebook 14 cell 34, unchanged
out03 = paths_out["03_creep_timeseries"]
hov_events = pd.read_csv(os.path.join(paths_out["04_event_detection"], "creep_events.csv"))
hov_events = hov_events[hov_events.segment == "TULEPOND"]
hov_onsets = hov_events.onset_lo.to_numpy(float)
assert len(hov_onsets) == 5, f"expected five Tule Pond onsets, found {len(hov_onsets)}"
hov_band = pd.read_csv(os.path.join(paths_out["04_event_detection"], "section_lengths.csv")).set_index("name").loc["tulepond_band90"]

asc_los = cp.read_creep_ts(os.path.join(out03, "creep_ts_LOS_ascending.csv"))
desc_los = cp.read_creep_ts(os.path.join(out03, "creep_ts_LOS_descending.csv"))
hov_grid = cp.common_grid(asc_los, desc_los, max_interp_gap_days)
hov_lats, hov_dates, hov_los = hov_grid["lats"], hov_grid["common_dates"], hov_grid["los_interp"]
hov_x_fault, _ = cp.load_crossings(common_paths["fault_profiles"], az_smooth_n)
hov_inc, hov_azi = {}, {}
for dic, key in zip(insar_dic_list, ("asc", "desc")):
    hov_inc[key], hov_azi[key] = cp.crossing_geometry(os.path.join(out03, f"creep_geom_{dic['ORBIT_DIRECTION']}.csv"), hov_lats, key)
hov_strike = cp.crossing_strike(hov_x_fault, hov_lats)
hov_up = np.full((len(hov_lats), len(hov_dates)), np.nan)
hov_fp = np.full_like(hov_up, np.nan)
for i in range(len(hov_lats)):
    a, d = hov_los["asc"].values[i], hov_los["desc"].values[i]
    ok = np.isfinite(a) & np.isfinite(d)
    if ok.any():
        hov_up[i, ok], hov_fp[i, ok] = utils.decompose_asc_desc(a[ok], d[ok], hov_inc["asc"][i], hov_azi["asc"][i],
                                                                hov_inc["desc"][i], hov_azi["desc"][i], hov_strike[i])
fp_archived = cp.read_creep_ts(os.path.join(out03, "fp_ts.csv"))
assert np.allclose(fp_archived.index.values, hov_lats) and np.allclose(fp_archived.columns.values.astype(float), hov_dates)
both_finite = np.isfinite(fp_archived.values) & np.isfinite(hov_fp)
assert np.allclose(hov_fp[both_finite], fp_archived.values[both_finite], atol=1e-6), "re-decomposed FP differs from fp_ts.csv"
print(f"{len(hov_lats)} crossings on both tracks, {len(hov_dates)} common dates {hov_dates[0]:.3f}-{hov_dates[-1]:.3f}; "
      f"FP equals fp_ts.csv; onsets {np.round(hov_onsets, 3)}; Tule Pond band {hov_band.km_lo:g}-{hov_band.km_hi:g} km")
to_km_hov = utils.lat_to_km_map(common_paths["fault_profiles"])


def hov_zero_rows(values):
    out = np.array(values, float)
    for i in range(out.shape[0]):
        finite = np.where(np.isfinite(out[i]))[0]
        if len(finite):
            out[i] -= out[i, finite[0]]
    return out


def hov_detrend_rows(t, values):
    out = np.full_like(values, np.nan, dtype=float)
    for i in range(values.shape[0]):
        ok = np.isfinite(values[i])
        if ok.sum() > 2:
            out[i, ok] = values[i, ok] - np.polyval(np.polyfit(t[ok], values[i, ok], 1), t[ok])
    return out


def hov_edges(c):
    c = np.asarray(c, float)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.r_[c[0] - (mid[0] - c[0]), mid, c[-1] + (c[-1] - mid[-1])]


def hov_time_cells(t, values, max_gap_d):
    """Time-cell edges with a blank column wherever two epochs are more than max_gap_d apart (notebook 14, cell 34)."""
    t = np.asarray(t, float)
    gap = np.diff(t) > max_gap_d / 365.25
    half = 0.5 * float(np.median(np.diff(t)))
    edges, cells = [t[0] - half], []
    for i in range(t.size):
        cells.append(values[:, i])
        if i == t.size - 1:
            edges.append(t[i] + half)
        elif gap[i]:
            edges += [t[i] + half, t[i + 1] - half]
            cells.append(np.full(values.shape[0], np.nan))
        else:
            edges.append(0.5 * (t[i] + t[i + 1]))
    return np.asarray(edges), np.column_stack(cells), int(gap.sum())


hov_panels = {"A": (asc_los.columns.values.astype(float), to_km_hov(asc_los.index.values), hov_zero_rows(asc_los.values)),
              "B": (desc_los.columns.values.astype(float), to_km_hov(desc_los.index.values), hov_zero_rows(desc_los.values))}
hov_panels["C"] = (hov_panels["A"][0], hov_panels["A"][1], hov_detrend_rows(hov_panels["A"][0], hov_panels["A"][2]))
hov_panels["D"] = (hov_panels["B"][0], hov_panels["B"][1], hov_detrend_rows(hov_panels["B"][0], hov_panels["B"][2]))
hov_panels["E"] = (hov_dates, to_km_hov(hov_lats), hov_zero_rows(hov_up))
hov_panels["F"] = (hov_dates, to_km_hov(hov_lats), hov_zero_rows(hov_fp))
hov_lim = {"A": 35, "B": 70, "C": 6, "D": 6, "E": 10, "F": 80}             # mm, the paper's limits
hov_cmap = cmc.vik.copy()
hov_cmap.set_bad("white")                                                 # no data white, as in the paper code
hov_arrow_panels = "ABCDF"   # the paper arrows A, B, D, F; the talk adds C (ascending detrended; Dani, 8 Dec)
hov_t_lim = (min(p[0][0] for p in hov_panels.values()) - 0.1, max(p[0][-1] for p in hov_panels.values()) + 0.1)
hov_y_lim = (to_km_hov([hov_lats.min()])[0] + 1, to_km_hov([hov_lats.max()])[0] - 1)   # north (0 km) at the top

# ----------------------------------------------------------------- talk text and ticks (layout only)
talk_title = {"A": "Ascending LOS", "B": "Descending LOS", "C": "Ascending LOS, detrended",
              "D": "Descending LOS, detrended", "E": "Vertical", "F": "Fault-parallel"}
talk_label = {"A": "LOS displacement (mm)", "B": "LOS displacement (mm)", "C": "Detrended LOS (mm)",
              "D": "Detrended LOS (mm)", "E": "Up (mm)", "F": "Fault-parallel (mm)"}
cbar_ticks = {"A": [-30, -15, 0, 15, 30], "B": [-60, -30, 0, 30, 60], "C": [-6, -3, 0, 3, 6], "D": [-6, -3, 0, 3, 6],
              "E": [-10, -5, 0, 5, 10], "F": [-80, -40, 0, 40, 80]}

# figure geometry (inches): two panels side by side, shared y; "Tule Pond" label to the right
left, right, gap = 0.75, 1.30, 0.30
top_pad, bottom = 0.80, 1.38
pw = (FULL_W - left - right - gap) / 2
ph = FULL_H - top_pad - bottom
cb_h, cb_drop = 0.18, 0.74                                                # colour bar height; axis bottom to bar top


def draw(keys, name):
    mpl_slide_style()
    fig = plt.figure(figsize=(FULL_W, FULL_H))
    axes = []
    for j, key in enumerate(keys):
        x0 = left + j * (pw + gap)
        ax = fig.add_axes([x0 / FULL_W, bottom / FULL_H, pw / FULL_W, ph / FULL_H])
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
        t_k, km_k, values_k = hov_panels[key]
        order = np.argsort(km_k)
        t_edges, cells_k, n_gaps = hov_time_cells(t_k, values_k[order], max_interp_gap_days)
        print(f"{name} paper panel {key}: {len(t_k)} epochs, {n_gaps} gaps > {max_interp_gap_days} d blank, "
              f"limit +/-{hov_lim[key]} mm")
        mesh = ax.pcolormesh(t_edges, hov_edges(km_k[order]), np.ma.masked_invalid(cells_k), cmap=hov_cmap,
                             vmin=-hov_lim[key], vmax=hov_lim[key], shading="flat", rasterized=True)
        ax.set_xlim(*hov_t_lim)
        ax.set_ylim(*hov_y_lim)
        ax.set_xticks([2018, 2020, 2022, 2024, 2026])
        ax.set_xlabel("Year", fontsize=BASE_PT)
        if j > 0:
            ax.tick_params(labelleft=False)
        if key in hov_arrow_panels:                                       # the five Tule Pond onsets (04 onset_lo)
            for lo in hov_onsets:
                ax.annotate("", xy=(lo, 0.10), xytext=(lo, -0.005), xycoords=("data", "axes fraction"),
                            textcoords=("data", "axes fraction"), annotation_clip=False, zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0, mutation_scale=16))
        # the Tule Pond bar (90 % band), as on the paper's F, but just outside the right edge of every panel
        ax.plot([1.0 + 0.06 / pw] * 2, [hov_band.km_lo, hov_band.km_hi], color="black", lw=6,
                solid_capstyle="butt", clip_on=False, zorder=6, transform=ax.get_yaxis_transform())
        # title: small bold letter top-left, then the title
        letter = "AB"[j]
        ax.text(0.0, 1.0 + 0.36 / ph, rf"$\bf{{{letter}}}$   {talk_title[key]}", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=BASE_PT + 2)
        # horizontal colour bar under the panel, its label horizontal to its left
        cb_w = 0.52 * pw
        cax = fig.add_axes([(x0 + pw - cb_w - 0.05) / FULL_W, (bottom - cb_drop - cb_h) / FULL_H, cb_w / FULL_W,
                            cb_h / FULL_H])
        cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=cbar_ticks[key])
        cbar.ax.tick_params(labelsize=TICK_PT)
        cbar.outline.set_linewidth(1.0)
        cax.text(-0.04, 0.5, talk_label[key], transform=cax.transAxes, ha="right", va="center", fontsize=BASE_PT)
        axes.append(ax)
    ylabel_top(axes[0], "Distance from Point Pinole (km)")
    axes[-1].text(1.0 + 0.14 / pw, (hov_band.km_lo + hov_band.km_hi) / 2, "Tule Pond", transform=axes[-1].get_yaxis_transform(),
                  ha="left", va="center", fontsize=BASE_PT, clip_on=False)
    for ext in ("png", "pdf"):
        fig.savefig(out_path(f"{name}.{ext}"), dpi=DPI)
    plt.close(fig)
    print("written:", out_path(f"{name}.png"))


# DISP-S1 ministack reference dates (Dani, 8 Dec): every distinct `reference_time` in each track's rebased stack
# (data_prep run01). The LOS Hovmollers are built from frame 09157 (ascending; 09156 only enters the velocity
# mosaic and has other reference dates) and 11115 (descending). Read-only; asserts the stack epochs are the series'.
ministack_frame = {"A": "09157", "B": "11115", "C": "09157", "D": "11115"}


def ministack_dates(key):
    import xarray as xr
    from TulePond_filepaths import frames
    stack_file = frames[ministack_frame[key]]["stack"]
    assert "FROZEN_" not in stack_file, stack_file
    with xr.open_dataset(stack_file) as ds:
        epochs = utils.decimal_years(ds["time"].values)
        refs = pd.DatetimeIndex(ds["reference_time"].values).normalize().unique().sort_values()
    t_k = hov_panels[key][0]
    assert epochs.size == t_k.size and np.max(np.abs(epochs - t_k)) < 2 / 365.25, f"{stack_file}: epochs differ from panel {key}"
    return utils.decimal_years(refs)


MINISTACK_COLOUR = "#D55E00"                                              # Okabe-Ito vermilion


def draw_beside_map(keys, name, W=9.4, H=4.6, ministack=False):
    """Dani's 8 Dec slide layout: the two panels sized to sit left of the tall fault map (map_fault_tall), the
    distance label written up the left side, no x label, a colour bar centred under each panel with its unit to
    the right, no Tule Pond bar (the map's SSE bracket shows where it is). ministack=True adds each track's DISP-S1
    ministack reference dates as vermilion ticks under the x axis, keyed left of panel A's colour bar."""
    mpl_slide_style()
    fig = plt.figure(figsize=(W, H))
    left, right, gap, top_pad, bottom = 1.0, 0.1, 0.3, 0.55, 1.15
    pw_, ph_ = (W - left - right - gap) / 2, H - top_pad - bottom
    cb_w_, cb_h_ = 0.55 * pw_, 0.2
    unit = {"A": "mm", "B": "mm", "C": "mm", "D": "mm", "E": "mm", "F": "mm"}
    axes = []
    for j, key in enumerate(keys):
        x0 = left + j * (pw_ + gap)
        ax = fig.add_axes([x0 / W, bottom / H, pw_ / W, ph_ / H])
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
        t_k, km_k, values_k = hov_panels[key]
        order = np.argsort(km_k)
        t_edges, cells_k, _ = hov_time_cells(t_k, values_k[order], max_interp_gap_days)
        mesh = ax.pcolormesh(t_edges, hov_edges(km_k[order]), np.ma.masked_invalid(cells_k), cmap=hov_cmap,
                             vmin=-hov_lim[key], vmax=hov_lim[key], shading="flat", rasterized=True)
        ax.set_xlim(*hov_t_lim)
        ax.set_ylim(*hov_y_lim)
        ax.set_xticks([2018, 2020, 2022, 2024, 2026])
        ax.set_yticks(range(0, 70, 10))                                    # every 10 km, as the map's axis
        if ministack:
            refs = ministack_dates(key)
            refs = refs[(refs >= hov_t_lim[0]) & (refs <= hov_t_lim[1])]
            print(f"{name} panel {key}: {refs.size} ministack reference dates (frame {ministack_frame[key]})")
            tick_len = 0.11 / ph_                                          # 0.11 in below the axis
            for r in refs:
                ax.plot([r, r], [0, -tick_len], color=MINISTACK_COLOUR, lw=2.0, transform=ax.get_xaxis_transform(),
                        clip_on=False, solid_capstyle="butt", zorder=6)
            ax.tick_params(axis="x", pad=11)                               # year labels clear of the ticks
        if j == 0:
            ax.set_ylabel("Distance from Point Pinole (km)", fontsize=BASE_PT)
        else:
            ax.tick_params(labelleft=False)
        if key in hov_arrow_panels:                                       # the five Tule Pond onsets (04 onset_lo)
            for lo in hov_onsets:
                ax.annotate("", xy=(lo, 0.10), xytext=(lo, -0.005), xycoords=("data", "axes fraction"),
                            textcoords=("data", "axes fraction"), annotation_clip=False, zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0, mutation_scale=16))
        ax.text(0.0, 1.0 + 0.2 / ph_, rf"$\bf{{{'AB'[j]}}}$   {talk_title[key]}", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=BASE_PT + 2)
        cax = fig.add_axes([(x0 + (pw_ - cb_w_) / 2) / W, 0.42 / H, cb_w_ / W, cb_h_ / H])
        cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=cbar_ticks[key])
        cbar.ax.tick_params(labelsize=TICK_PT)
        cbar.outline.set_linewidth(1.0)
        cax.text(1.04, 0.5, unit[key], transform=cax.transAxes, ha="left", va="center", fontsize=BASE_PT)
        if ministack and j == 0:                                           # key, left of A's colour bar
            kx = (x0 + (pw_ - cb_w_) / 2 - 0.15) / W
            ky = (0.42 + cb_h_ / 2) / H
            fig.text(kx, ky, "Ministack\nreference dates", ha="right", va="center", fontsize=13,
                     color=MINISTACK_COLOUR, linespacing=1.0)
        axes.append(ax)
    for ext in ("png", "pdf"):
        fig.savefig(out_path(f"{name}.{ext}"), dpi=DPI)
    plt.close(fig)
    print("written:", out_path(f"{name}.png"))


def draw_slot(key, name, W=4.1, H=5.85):
    """Dani's 8 Dec 'Five slow slip events' slide: one panel for the left slot beside fig1_slide_combo (same height,
    frame top and bottom level with B and E there, 16 pt heading), distance label up the left side, the five onset arrows,
    colour bar centred under the panel with its unit to the right."""
    mpl_slide_style()
    fig = plt.figure(figsize=(W, H))
    left, right, top_pad, bottom = 1.0, 0.15, 0.56, 0.98
    pw_, ph_ = W - left - right, H - top_pad - bottom
    ax = fig.add_axes([left / W, bottom / H, pw_ / W, ph_ / H])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    t_k, km_k, values_k = hov_panels[key]
    order = np.argsort(km_k)
    t_edges, cells_k, _ = hov_time_cells(t_k, values_k[order], max_interp_gap_days)
    mesh = ax.pcolormesh(t_edges, hov_edges(km_k[order]), np.ma.masked_invalid(cells_k), cmap=hov_cmap,
                         vmin=-hov_lim[key], vmax=hov_lim[key], shading="flat", rasterized=True)
    ax.set_xlim(*hov_t_lim)
    ax.set_ylim(*hov_y_lim)
    ax.set_xticks([2018, 2020, 2022, 2024, 2026])
    ax.set_yticks(range(0, 70, 10))
    ax.set_ylabel("Distance from Point Pinole (km)", fontsize=BASE_PT)
    for lo in hov_onsets:                                                 # the five Tule Pond onsets (04 onset_lo)
        ax.annotate("", xy=(lo, 0.10), xytext=(lo, -0.005), xycoords=("data", "axes fraction"),
                    textcoords=("data", "axes fraction"), annotation_clip=False, zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2.0, mutation_scale=16))
    ax.text(0.0, 1.0 + 0.3 / ph_, rf"$\bf{{A}}$   {talk_title[key]}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=BASE_PT)
    cb_w_ = 0.6 * pw_
    cax = fig.add_axes([(left + (pw_ - cb_w_) / 2) / W, 0.3 / H, cb_w_ / W, 0.18 / H])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=cbar_ticks[key])
    cbar.ax.tick_params(labelsize=TICK_PT)
    cbar.outline.set_linewidth(1.0)
    cax.text(1.04, 0.5, "mm", transform=cax.transAxes, ha="left", va="center", fontsize=BASE_PT)
    for ext in ("png", "pdf"):
        fig.savefig(out_path(f"{name}.{ext}"), dpi=DPI)
    plt.close(fig)
    print("written:", out_path(f"{name}.png"))


if len(sys.argv) > 1 and sys.argv[1] == "slot":
    draw_slot("F", "hov_fp_slot")
    sys.exit(0)
if len(sys.argv) > 1 and sys.argv[1] == "ministack":
    draw_beside_map("AB", "hov_los_asc_desc_besidemap", ministack=True)
    sys.exit(0)

draw("AB", "hov_los_asc_desc")
draw_beside_map("AB", "hov_los_asc_desc_besidemap", ministack=True)
draw_beside_map("EF", "hov_up_fp_besidemap")
draw_beside_map("CD", "hov_los_detrended_besidemap")
draw("EF", "hov_up_fp")
draw("CD", "hov_los_detrended")
