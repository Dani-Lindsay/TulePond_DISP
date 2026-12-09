"""Talk figure pair: the alignment arrays across Tule Pond, first alone, then with the InSAR stack (AGU 2026).

Notebook 11's supplementary figure (cell 11, figS_tulepond_arrays_insar_*), drawn twice so the two slides can be
flicked between (Dani, 8 Dec):
    arrays_only.png    the map and the six arrays since 2015; no InSAR line
    arrays_insar.png   the same, with each array's tied InSAR stack (notebook 11 section 3)
    arrays_only_wide.png / arrays_insar_wide.png   the pair at the full slide figure area (talk_style FULL_W x FULL_H,
                       12.3 x 5.6 in) with slide-sized text, to insert at 100 % (Dani, 9 Dec: slides 12-13 were
                       the 7.2 x 4.0 in paper layout scaled up, text too small, right quarter of the slide empty)
Everything that does not change between the two is pixel-identical: the map, the axes, the y limits (set from
both the array and the InSAR record, as notebook 11), the dashed lines at the five InSAR onsets (04 onset_lo), the
legend slot (the InSAR entry is drawn invisible on the first). The InSAR crossing count "(n = ...)" is added to
each panel title only on the second. Two changes from notebook 11 on both: the map's "SSE extent" text is dropped,
the bracket stays (as the other talk maps); no north arrow (Dani, 8 Dec).

The data code is notebook 11's cells 3, 5 and 7, copied without the file writes; the tied stacks are asserted
equal to notebook 11's saved aa_insar_stacks.csv. Reads the working data root only; never FROZEN_*; writes only to
talk_style.OUT_DIR (the map PNG and colour table go to a temporary directory).
Run (repo root):
    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig_arrays_reveal.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pygmt
import xarray as xr
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import insar_utils as utils
import creep_profiles as cp
from TulePond_filepaths import common_paths, creepmeters, paths_out, fault_map_strike_deg
from talk_style import out_path

for p in (common_paths["out_dir"], paths_out["03_creep_timeseries"], paths_out["04_event_detection"]):
    assert "FROZEN_" not in str(p), f"refusing to read the frozen release: {p}"

# ----------------------------------------------------------------- notebook 11 cell 3 (settings used here)
out11 = os.path.join(common_paths["out_dir"], "11_alignment_arrays")
stack_km = 0.5
zoom_t0 = 2015.0
array_codes = ["HAPP", "HGIL", "HRKT", "HHAN", "HUNI", "HPIN"]
max_trace_dist_m = 150.0
event_field_file = os.path.join(paths_out["06_event_field_geometry"], "fig2_inputs.npz")
lengths_file = os.path.join(paths_out["04_event_detection"], "section_lengths.csv")
strike_map = fault_map_strike_deg
map_h_cm = 9.2
map_u_km = (42.0, 70.0)
map_half_km = 4.5
event_lim = 5.0
array_label_gap_km = 2.3
fp_ts_file = os.path.join(paths_out["03_creep_timeseries"], "fp_ts.csv")
events_file = os.path.join(paths_out["04_event_detection"], "creep_events.csv")
aa_color = "#0072B2"
insar_color = "#D55E00"

# ----------------------------------------------------------------- notebook 11 cell 5
fp_ts = cp.read_creep_ts(fp_ts_file)
to_km = utils.lat_to_km_map(common_paths["fault_profiles"])
creep_events = pd.read_csv(events_file)
insar_events = creep_events[creep_events.segment == "TULEPOND"][["onset_lo", "onset_hi"]].sort_values("onset_lo").reset_index(drop=True)
assert len(insar_events) == 5
arrays = {code: utils.load_aa(common_paths["aa_dir"], code) for code in array_codes}
summary = utils.load_aa_summary(common_paths["aa_summary"]).set_index("site_code")
trace = pd.read_csv(common_paths["fault_profiles"])
km_per_deg_lat = 111.19
km_per_deg_lon = 111.19 * np.cos(np.radians(trace.ft_lat.mean()))
position_rows = []
for code in array_codes:
    lat = float(summary.loc[code, "lat_deg"])
    lon = float(summary.loc[code, "long_deg"])
    dist_km = np.hypot((trace.ft_lon.values - lon) * km_per_deg_lon, (trace.ft_lat.values - lat) * km_per_deg_lat)
    position_rows.append(dict(code=code, lat=lat, lon=lon, km=float(to_km([lat])[0]), dist_to_trace_m=1e3 * float(dist_km.min())))
array_pos = pd.DataFrame(position_rows).set_index("code")
assert (array_pos.dist_to_trace_m <= max_trace_dist_m).all()

# ----------------------------------------------------------------- notebook 11 cell 7 (no file write)
stacks = {}
crossing_km = to_km(fp_ts.index.values.astype(float))
for code, array in arrays.items():
    dates, slip, n_crossings = cp.stack_near(fp_ts, crossing_km, float(array_pos.km[code]), stack_km)
    in_window = array[(array.year >= dates.min()) & (array.year <= dates.max())]
    assert len(in_window) > 0
    offset = float(np.mean(in_window.cum_mm.values - np.interp(in_window.year.values, dates, slip)))
    stacks[code] = (dates, slip + offset, n_crossings)
saved = pd.read_csv(os.path.join(out11, "aa_insar_stacks.csv"))
for code, (dates, slip, n) in stacks.items():
    s = saved[saved.code == code]
    assert len(s) == len(dates) and np.allclose(s.date, dates) and np.allclose(s.slip_mm, slip, atol=1e-6) \
        and int(s.n_crossings.iloc[0]) == n, f"{code}: the tied stack differs from notebook 11's aa_insar_stacks.csv"
print("tied stacks equal notebook 11's aa_insar_stacks.csv;", {c: v[2] for c, v in stacks.items()})


def draw_map(tmp, font_pt=8, annot_pt=7, label_pt=6.5, square_cm=0.14, tag="", label_v_km=-2.6):
    """Notebook 11 cell 11, the map half, unchanged but for sse_label=False and the font sizes; written to tmp,
    returns the PNG."""
    event_fields = np.load(event_field_file)
    fp_event = np.asarray(event_fields["fp_event"], float)
    event_x = np.asarray(event_fields["X"], float)
    event_y = np.asarray(event_fields["Y"], float)
    x_step = float(event_x[0, 1] - event_x[0, 0])
    y_step = float(event_y[1, 0] - event_y[0, 0])
    frame = utils.strike_frame(int(event_fields["epsg"]), strike_map, trace.ft_lon.values, trace.ft_lat.values)
    _, _, corners = utils.fault_map_corners(frame, map_u_km, map_half_km)
    lon_axis, lat_axis, event_lonlat = utils.utm_grid_to_lonlat(fp_event, float(event_x[0, 0]), x_step, float(event_y[0, 0]), y_step,
                                                                frame["to_utm"], corners)
    lon_grid, lat_grid = np.meshgrid(lon_axis, lat_axis)
    trace_x = trace.ft_lon.values * km_per_deg_lon
    trace_y = trace.ft_lat.values * km_per_deg_lat
    node_x = lon_grid.ravel() * km_per_deg_lon
    node_y = lat_grid.ravel() * km_per_deg_lat
    nearest = cKDTree(np.c_[trace_x, trace_y]).query(np.c_[node_x, node_y])[1]
    ahead = np.clip(nearest + 1, 0, len(trace_x) - 1)
    behind = np.clip(nearest - 1, 0, len(trace_x) - 1)
    dir_x = trace_x[ahead] - trace_x[behind]
    dir_y = trace_y[ahead] - trace_y[behind]
    if trace.ft_lat.values[0] < trace.ft_lat.values[-1]:
        dir_x = -dir_x
        dir_y = -dir_y
    east_of_trace = (dir_x * (node_y - trace_y[nearest]) - dir_y * (node_x - trace_x[nearest]) > 0).reshape(lon_grid.shape)
    assert 0.2 < east_of_trace.mean() < 0.8
    event_west = np.nanmedian(event_lonlat[~east_of_trace])
    event_east = np.nanmedian(event_lonlat[east_of_trace])
    event_lonlat = event_lonlat - 0.5 * (event_west + event_east)
    grid_ll = xr.DataArray(event_lonlat, coords={"lat": lat_axis, "lon": lon_axis}, dims=("lat", "lon"))
    cpt_event = utils.write_cpt(os.path.join(tmp, "event_RdBu_r.cpt"), "RdBu_r", -event_lim, event_lim)
    array_u, array_v = utils.to_uv(frame, array_pos.lon.values, array_pos.lat.values)
    assert np.all(np.diff(array_u) > 0)
    array_label_u_km = np.mean(array_u) + array_label_gap_km * (np.arange(len(array_u)) - 0.5 * (len(array_u) - 1))
    array_symbols = []
    array_labels = []
    for code, u_array, v_array, u_label in zip(array_pos.index, array_u, array_v, array_label_u_km):
        leader_lon, leader_lat = utils.uv_to_lonlat(frame, [u_array, u_label], [v_array, label_v_km + 0.2])
        array_symbols.append(dict(x=leader_lon, y=leader_lat, pen="0.3p,gray30"))
        label_lon, label_lat = utils.uv_to_lonlat(frame, [u_label], [label_v_km])   # GMT clips text at the frame
        array_labels.append(dict(x=label_lon[0], y=label_lat[0], text=code, justify="RM", font=f"{label_pt}p,Helvetica"))
    array_symbols.append(dict(x=array_pos.lon.values, y=array_pos.lat.values, style=f"s{square_cm}c", fill="black", pen="0.3p,white"))
    section = pd.read_csv(lengths_file).set_index("name").loc["tulepond_creep_length"]
    map_png = os.path.join(tmp, f"arrays_map_panel{tag}.png")
    gmt_map = pygmt.Figure()
    with pygmt.config(FONT=f"{font_pt}p,Helvetica", FONT_ANNOT_PRIMARY=f"{annot_pt}p,Helvetica", FONT_LABEL=f"{annot_pt}p,Helvetica",
                      MAP_FRAME_TYPE="plain",
                      MAP_FRAME_PEN="0.6p", MAP_TICK_LENGTH_PRIMARY="2p", MAP_LABEL_OFFSET="4p", MAP_ANNOT_OFFSET="3p"):
        utils.fault_map_panel(gmt_map, frame, grid_ll, cpt_event, map_h_cm, trace.ft_lon.values, trace.ft_lat.values, creepmeters,
                              (section.km_lo, section.km_hi), letter=None, colorbar_frame="xa2f1+lFault-parallel displacement (mm)",
                              extra_symbols=array_symbols, extra_labels=array_labels, u_range_km=map_u_km, half_km=map_half_km,
                              scale_km=2, sse_label=False, north_arrow=False)
    gmt_map.savefig(map_png, dpi=600, crop="+gwhite")
    return map_png


PAPER = dict(fig_w_in=7.2, fig_h_in=4.0, base=7, title_pt=7, legend_pt=6, top_in=0.30, bottom_in=0.62, map_gap_in=0.55,
             gap_x_in=0.42, gap_y_in=0.55, ms=2.5, lw=0.8, elw=0.6, onset_lw=0.6, ticks=[2016, 2020, 2024],
             legend_loc="lower right")
WIDE = dict(fig_w_in=12.3, fig_h_in=5.6, base=13, title_pt=14, legend_pt=12, top_in=0.40, bottom_in=0.80, map_gap_in=0.95,
            gap_x_in=0.75, gap_y_in=0.80, ms=4.5, lw=1.4, elw=1.0, onset_lw=1.0, ticks=[2016, 2020, 2024],
            legend_loc="upper left")                # clear of the data, which rises to the right


def draw(map_png, with_insar, name, size=PAPER):
    """Notebook 11 cell 11, the figure half; with_insar=False draws the InSAR line invisible (keeps the legend).
    size: PAPER (the 7.2 x 4.0 in layout) or WIDE (the full slide figure area)."""
    map_image = plt.imread(map_png)
    dark_pixels = map_image[:, :, :3].mean(axis=2) < 0.25
    longest_run = (0, 0, 0)
    for column in range(dark_pixels.shape[1]):
        rows = np.flatnonzero(np.diff(np.r_[0, dark_pixels[:, column].astype(int), 0]))
        for first, last in zip(rows[::2], rows[1::2]):
            if last - first > longest_run[0]:
                longest_run = (last - first, first, last - 1)
    _, frame_top_px, frame_bottom_px = longest_run
    image_h_px, image_w_px = map_image.shape[:2]
    assert longest_run[0] > 0.6 * image_h_px
    fig_w_in, fig_h_in = size["fig_w_in"], size["fig_h_in"]
    frame_top_in, frame_bottom_in = fig_h_in - size["top_in"], size["bottom_in"]
    scale_in = (frame_top_in - frame_bottom_in) / (frame_bottom_px - frame_top_px)
    image_bottom_in = frame_bottom_in - (image_h_px - frame_bottom_px) * scale_in
    assert image_bottom_in >= 0.0
    map_w_in = image_w_px * scale_in
    utils.mpl_paper_style(base=size["base"])
    fig = plt.figure(figsize=(fig_w_in, fig_h_in))
    ax_map = fig.add_axes([0.02, image_bottom_in / fig_h_in, map_w_in / fig_w_in, image_h_px * scale_in / fig_h_in])
    ax_map.imshow(map_image)
    ax_map.axis("off")
    utils.panel_title(ax_map, "A", "Mean SSE displacement", size=size["title_pt"])
    panels_left_in = 0.02 * fig_w_in + map_w_in + size["map_gap_in"]
    panel_gap_x_in, panel_gap_y_in = size["gap_x_in"], size["gap_y_in"]
    panel_w_in = (fig_w_in - 0.08 - panels_left_in - 2 * panel_gap_x_in) / 3
    panel_h_in = (frame_top_in - frame_bottom_in - panel_gap_y_in) / 2
    for i, (code, array) in enumerate(arrays.items()):
        insar_dates, insar_slip, n_crossings = stacks[code]
        left_in = panels_left_in + (i % 3) * (panel_w_in + panel_gap_x_in)
        bottom_in = frame_top_in - panel_h_in if i < 3 else frame_bottom_in
        ax = fig.add_axes([left_in / fig_w_in, bottom_in / fig_h_in, panel_w_in / fig_w_in, panel_h_in / fig_h_in])
        recent = array.year >= zoom_t0
        ax.errorbar(array.year[recent], array.cum_mm[recent], yerr=array.std_mm[recent], fmt="o", ms=size["ms"], color=aa_color,
                    ecolor=aa_color, elinewidth=size["elw"], lw=size["lw"], ls="-", label="Alignment array")
        ax.plot(insar_dates, insar_slip, "-", lw=size["lw"], color=insar_color, alpha=1.0 if with_insar else 0.0,
                label="InSAR stack, tied" if with_insar else " ")
        for step_epoch in insar_events.onset_lo:
            ax.axvline(step_epoch, color="0.55", lw=size["onset_lw"], ls="--", zorder=0)
        ax.set_xlim(zoom_t0, 2026.2)
        ax.set_xticks(size["ticks"])
        y_lo = min(np.nanmin(insar_slip), array.cum_mm[recent].min())      # both records, on both slides
        y_hi = max(np.nanmax(insar_slip), array.cum_mm[recent].max())
        ax.set_ylim(y_lo - 3, y_hi + 3)
        if i % 3 == 0:
            ax.set_ylabel("Cumulative slip (mm)")
        if i >= 3:
            ax.set_xlabel("Year")
        if i == 0:
            ax.legend(fontsize=size["legend_pt"], loc=size["legend_loc"])
        title = f"{code}, km {array_pos.km[code]:.1f}" + (f" (n = {n_crossings})" if with_insar else "")
        utils.panel_title(ax, "BCDEFG"[i], title, size=size["title_pt"])
    for ext in ("png", "pdf"):
        fig.savefig(out_path(f"{name}.{ext}"), dpi=600)
    plt.close(fig)
    print("written:", out_path(f"{name}.png"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        map_png = draw_map(tmp)
        draw(map_png, False, "arrays_only")
        draw(map_png, True, "arrays_insar")
        map_png_wide = draw_map(tmp, font_pt=11, annot_pt=10, label_pt=7.5, square_cm=0.2, tag="_wide",
                                label_v_km=-1.5)
        draw(map_png_wide, False, "arrays_only_wide", WIDE)
        draw(map_png_wide, True, "arrays_insar_wide", WIDE)
