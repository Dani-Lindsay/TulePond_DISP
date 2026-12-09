"""AGU 2026 talk: paper Fig 1 split into three slide figures (branch agu2026-talk).

  fig1_map         paper panels A (rotated fault-parallel velocity map) and F (western US locator), laid out sideways
  fig1_steps       paper panels B (Tule Pond Hovmoller, earthquakes, repeaters) and E (InSAR stack, the five steps)
  fig1_slip_rates  paper panels C (slip per event along strike) and D (creep rates along strike)

Adapted from 14_paper_figures.ipynb, section 2 (code cells 4 and 5; imports cell 2). Same inputs (notebook 04's
fig1_inputs.npz, the NCEDC DD catalogue through notebook 04's selection, notebook 05's creepmeter CIs, notebook 04's
event_fraction_by_crossing.csv, PB2002), same colour tables, colour limits, symbols and legend text as the paper; only
the layout, the sizes and the text placement change (talk_style.py: slide sizes, >= 14 pt, no vertical text).
Nothing is computed that the paper figure does not compute, nothing is written outside talk_style.OUT_DIR (the GMT
colour tables go to a temporary directory), and the frozen release is never read.

Run from the repository root:
    TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig1_split.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import pygmt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the repository root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                        # talk_style

import insar_utils as utils
from TulePond_filepaths import common_paths, creepmeters, paths_out
from talk_style import FULL_W, FULL_H, GMT_FONT, DPI, out_path

assert "FROZEN" not in paths_out["04_event_detection"], "the talk figures must not read the frozen release"

# ===================================================================== inputs (= 14_paper_figures cell 4)
f_fig1_in = os.path.join(paths_out["04_event_detection"], "fig1_inputs.npz")
if not os.path.exists(f_fig1_in):
    raise FileNotFoundError(f"missing input {f_fig1_in}")
fig1_in = np.load(f_fig1_in)
print(str(fig1_in["provenance"]))

trace_lon = fig1_in["trace_lon"]
trace_lat = fig1_in["trace_lat"]
frame = utils.strike_frame(int(fig1_in["epsg"]), float(fig1_in["strike_map"]), trace_lon, trace_lat)
grid_ll = xr.DataArray(fig1_in["fp_lonlat"], coords={"lat": fig1_in["lat_axis"], "lon": fig1_in["lon_axis"]}, dims=("lat", "lon"))
len_lo = float(fig1_in["len_lo"])
len_hi = float(fig1_in["len_hi"])

grid_hov = xr.DataArray(fig1_in["hovmoller"], coords={"y": fig1_in["hov_km"], "x": fig1_in["t_regular"]}, dims=("y", "x"))
vmin = float(fig1_in["vmin"])
vmax = float(fig1_in["vmax"])
t0 = float(fig1_in["t0"])
t1 = float(fig1_in["t1"])
w_lo = float(fig1_in["w_lo"])
w_hi = float(fig1_in["w_hi"])
band_lo = float(fig1_in["band_lo"])
band_hi = float(fig1_in["band_hi"])
# B's earthquakes: the public NCEDC DD catalogue through notebook 04's selection (as the paper; 14 cell 4)
seis_max_dist_km = 2.0                             # = notebook 04's seis_max_dist_km
dd = utils.load_ncedc_dd_catalog(common_paths["dd_cat_ncedc"], bbox=common_paths["aoi_bbox"])
seis_window = utils.catalog_window(dd, common_paths["fault_profiles"], t0, t1, w_lo, w_hi, seis_max_dist_km)
print(f"B earthquakes: NCEDC DD, {len(seis_window)} in the window, depth {seis_window.Depth.min():.2f}-"
      f"{seis_window.Depth.max():.2f} km, M {seis_window.Mag.min():.2f}-{seis_window.Mag.max():.2f}")
cre_window = pd.DataFrame({"YYYY": fig1_in["cre_yr"], "km": fig1_in["cre_km"]})

cum_prof = fig1_in["cum_prof"]
cum_prof_raw = fig1_in["cum_prof_raw"]
km_window = fig1_in["km_window"]
step_epochs_tulepond = fig1_in["step_epochs"]

km_budget = fig1_in["km_budget"]
rate_lines = {}
rate_points = {}
for name in ("secular", "event_rate", "total"):
    rate_lines[name] = fig1_in[f"rate_line_{name}"]
    rate_points[name] = fig1_in[f"rate_point_{name}"]
aa_rates = pd.DataFrame({"km": fig1_in["aa_km"], "rate": fig1_in["aa_rate_longterm"]})
cm_rates = {}
for code, km_cm, rate_cm in zip(fig1_in["cm_codes"], fig1_in["cm_km"], fig1_in["cm_rate"]):
    cm_rates[str(code)] = (float(km_cm), float(rate_cm))
bars = utils.creepmeter_bar_half_widths(os.path.join(paths_out["05_validation"], "station_agreement.csv"), cm_rates)
cm_bar_half = {code: half for code, (half, _, _) in bars.items()}

dates = fig1_in["dates"]
band_main_stack = dict(mean=fig1_in["stack_mean"], std=fig1_in["stack_std"], n=int(fig1_in["stack_n"]),
                       secular=float(fig1_in["stack_secular"]), steps=fig1_in["stack_steps"])
model_full = fig1_in["model_full"]
is_event_epoch = fig1_in["is_event_epoch"]
event_epochs_wide = fig1_in["event_epochs_wide"]
assert band_main_stack["mean"].size == dates.size == model_full.size, "the stack and the dates differ in length"
crossings04 = pd.read_csv(os.path.join(paths_out["04_event_detection"], "event_fraction_by_crossing.csv"))
in_band = (crossings04.km >= band_lo - 1e-9) & (crossings04.km <= band_hi + 1e-9)
assert int(in_band.sum()) == band_main_stack["n"], f"{int(in_band.sum())} crossings in the band, the stack has {band_main_stack['n']}"
stack_n_data = int((in_band & crossings04.inter_event_rate.notna()).sum())
# E's "n": the submitted figure (Fig_1_DD_catalogue_v4_northarrow.png) reads n = 21 = the band crossings (stack_n);
# notebook 14 since c6a6e7c labels the crossings with data (20 of 21; one is landslide-flagged with no data). The talk
# follows the submitted figure; set N_LABEL_WITH_DATA = True for notebook 14's current label.
N_LABEL_WITH_DATA = True
stack_n_label = stack_n_data if N_LABEL_WITH_DATA else band_main_stack["n"]
print(f"E: {band_main_stack['n']} band crossings, {stack_n_data} with data; legend n = {stack_n_label}")

# the legend numbers of the paper figure: fail loud if the inputs changed
assert band_main_stack["n"] == 21 and stack_n_data == 20, (band_main_stack["n"], stack_n_data)
assert f"{band_main_stack['secular']:.1f}" == "1.1", band_main_stack["secular"]
assert f"{np.sum(band_main_stack['steps']):.0f}" == "52", np.sum(band_main_stack["steps"])
assert [f"{e:.2f}" for e in step_epochs_tulepond] == ["2017.10", "2019.19", "2021.11", "2023.08", "2024.99"], step_epochs_tulepond

# ===================================================================== style (paper colours; talk sizes)
green = "#009E73"                                # Okabe-Ito bluish green: inter-event rate
orange = "#E69F00"                               # Okabe-Ito orange: event-driven
gold = "#F0E442"                                 # Okabe-Ito yellow: creepmeters
aa_purple = "#CC79A7"                            # Okabe-Ito reddish purple: alignment arrays
vermilion = "#D55E00"                            # Okabe-Ito vermilion: the star at Hayward
SYM = 1.6                                        # symbol and pen scale from the 18.3 cm paper page to the 31 cm slide
HEAD_FONT = "18p,Helvetica"                      # panel headings (bold letter + title)
LABEL_FONT = "16p,Helvetica"                     # axis labels written horizontally above the axis
NOTE_FONT = "14p,Helvetica"                      # in-plot labels
LETTERS = {"map": ("A", "B"), "steps": ("A", "B"), "slip_rates": ("A", "B")}   # paper A/F, B/E, C/D relettered per slide
vel_lim = 4.0                                    # map colour range +/- this (mm/yr), as the paper

tmp_dir = tempfile.TemporaryDirectory()          # GMT colour tables: transient, nothing written into the data tree
cpt_vel = utils.write_cpt(os.path.join(tmp_dir.name, "vel_vik.cpt"), "RdBu_r", -vel_lim, vel_lim)
cpt_hov = utils.write_cpt(os.path.join(tmp_dir.name, "hov_reds.cpt"), "Reds", vmin, vmax)
cpt_dep = utils.write_cpt(os.path.join(tmp_dir.name, "depth_plasma_r.cpt"), "plasma_r", 0, 12)


def new_figure():
    fig = pygmt.Figure()
    pygmt.config(**GMT_FONT, MAP_FRAME_TYPE="plain", MAP_TICK_LENGTH_PRIMARY="4p", MAP_LABEL_OFFSET="6p",
                 MAP_ANNOT_OFFSET="4p")
    return fig


def heading(fig, letter, title, dx="0i", dy="0.1i"):
    """Bold panel letter and its title, horizontal, above the top-left corner of the current frame."""
    fig.text(position="TL", text=f"@%Helvetica-Bold%{letter}@%%  {title}", justify="BL", offset=f"{dx}/{dy}",
             font=HEAD_FONT, no_clip=True)


def top_label(fig, text, dx="-0.55i", dy="0.08i"):
    """A y-axis label written horizontally above the axis (ten rules: no vertical text)."""
    fig.text(position="TL", text=text, justify="BL", offset=f"{dx}/{dy}", font=LABEL_FONT, no_clip=True)


def map_size_in(region, projection):
    """Width and height (in) of a region/projection pair (utils.gmt_map_size returns GMT's default unit, cm)."""
    w_cm, h_cm = utils.gmt_map_size(region, projection)
    return w_cm / 2.54, h_cm / 2.54


def colorbar(fig, length_in, **kw):
    """A horizontal colour bar length_in long whose annotations and label print at 14 / 16 pt. GMT 6.6 shrinks
    colour-bar text on bars shorter than 15 cm by sqrt(length / 15 cm) (measured in the PDFs: 0.64 at 2.45 in,
    0.70 at 2.85 in), so the requested sizes are divided by that factor."""
    shrink = min(1.0, np.sqrt(length_in * 2.54 / 15.0))
    with pygmt.config(FONT_ANNOT_PRIMARY=f"{14 / shrink:.1f}p,Helvetica", FONT_LABEL=f"{16 / shrink:.1f}p,Helvetica"):
        fig.colorbar(**kw)


def save(fig, name):
    for ext in ("png", "pdf"):
        f = out_path(f"{name}.{ext}")
        fig.savefig(str(f), dpi=DPI, transparent=False, crop="+gwhite", anti_alias=True, show=False)
        print("saved", f)


# ===================================================================== locator (= 14 cell 5, F)
def read_pb2002(path):
    """Segments of the PB2002 plate boundaries (Bird 2003): (name, front option, lon/lat array); as 14 cell 5."""
    segments, name, front, points = [], None, "", []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(">"):
            text = line[1:].strip()
            if text.startswith("-S"):
                front = text
                continue
            if points:
                segments.append((name, front, np.array(points)))
            name, front, points = text, "", []
            continue
        lon, lat = line.split()[:2]
        points.append([float(lon), float(lat)])
    if points:
        segments.append((name, front, np.array(points)))
    return segments


def locator_region(width_in, height_in):
    """The paper's western-US region with its southern edge moved so the locator is height_in tall at width_in
    (the paper's bisection rule, here against the map height instead of E's)."""
    region = [-133.0, -102.0, 30.0, 50.0]
    lat_lo, lat_hi = 10.0, 45.0
    for _ in range(40):
        lat_mid = 0.5 * (lat_lo + lat_hi)
        if map_size_in([region[0], region[1], lat_mid, region[3]], f"M{width_in}i")[1] > height_in:
            lat_lo = lat_mid
        else:
            lat_hi = lat_mid
    region[2] = round(0.5 * (lat_lo + lat_hi), 3)
    return region


def draw_locator(fig, region, width_in, letter):
    hayward_city_lonlat = (-122.0808, 37.6688)               # Hayward city hall
    pb2002 = [seg for seg in read_pb2002(common_paths["pb2002"])
              if ((seg[2][:, 0] >= region[0] - 5) & (seg[2][:, 0] <= region[1] + 5)
                  & (seg[2][:, 1] >= region[2] - 5) & (seg[2][:, 1] <= region[3] + 5)).any()]
    assert sum("+t" in seg[1] for seg in pb2002) > 0, "no subduction segment (Cascadia) in the locator region"
    projection = f"M{width_in:.3f}i"
    fig.basemap(region=region, projection=projection, frame=["lbrt"])
    fig.coast(shorelines="0.4p,gray30", land="lightgray", water="white", borders=["1/0.8p,gray15", "2/0.4p,gray40"], resolution="i")
    for name, front, lonlat in pb2002:
        if "+t" in front:
            side = "+l" if "+l" in front else "+r"
            fig.plot(x=lonlat[:, 0], y=lonlat[:, 1], style=f"f{0.3 * SYM:.2f}c/{0.09 * SYM:.2f}c{side}+t", pen=f"{0.75 * SYM:.2f}p,black", fill="black")
        else:
            fig.plot(x=lonlat[:, 0], y=lonlat[:, 1], pen=f"{0.75 * SYM:.2f}p,black")
    fig.plot(x=[hayward_city_lonlat[0]], y=[hayward_city_lonlat[1]], style=f"a{0.3 * SYM:.2f}c", fill=vermilion, pen="0.6p,black")
    fig.basemap(region=region, projection=projection, frame=["lbrt"])
    fig.text(position="TL", text=f"@%Helvetica-Bold%{letter}@%%", font=HEAD_FONT, offset="0.08i/-0.08i", fill="white", clearance="0.03i")


# ===================================================================== fig1_map: A (sideways) + F
def fault_map_sideways(fig, map_w_in, letter, title):
    """The paper's rotated fault map (utils.fault_map_panel) laid on its side: the same rectangle of the strike frame
    (u -3..70 km, v +/-10.9 km), oblique Mercator with its equator along the strike, so Point Pinole is at the left,
    Fremont at the right and the east (Diablo) side up; true scale, map_w_in wide. Same field, colours, trace,
    creepmeters, cities, SSE bracket, north arrow, scale bar and distance axis as the paper; horizontal text at slide
    size (cities above the trace, creepmeter codes below, the bracket and its one-line label above the cities).
    Returns the map height (in)."""
    u_north, u_south = utils.FAULT_MAP_U_KM
    half_km = utils.FAULT_MAP_HALF_KM
    lon_ll, lat_ll = utils.uv_to_lonlat(frame, u_north, -half_km)      # lower-left = Point Pinole end, west side
    lon_ur, lat_ur = utils.uv_to_lonlat(frame, u_south, half_km)       # upper-right = south end, east side
    lon_c, lat_c = utils.uv_to_lonlat(frame, 0.5 * (u_north + u_south), 0.0)
    region = f"{float(lon_ll)}/{float(lat_ll)}/{float(lon_ur)}/{float(lat_ur)}+r"
    projection = f"Oa{float(lon_c)}/{float(lat_c)}/{frame['strike_deg']}/{map_w_in:.3f}i"
    map_w, map_h = map_size_in([region], projection)
    print(f"A: map {map_w:.2f} x {map_h:.2f} in at true scale")
    km_per_in = (u_south - u_north) / map_w

    trace_u_km, trace_v_km = utils.to_uv(frame, trace_lon, trace_lat)
    u_creepmeter, _ = utils.creepmeter_u_km(frame, trace_lon, trace_lat, creepmeters)
    city_u = {"Berkeley": float(utils.to_uv(frame, [-122.2727], [37.8716])[0][0]),
              "Oakland": 0.5 * (u_creepmeter["CTM1"] + u_creepmeter["COZ1"]),
              "Hayward": u_creepmeter["CHP1"],
              "Union City": float(utils.to_uv(frame, [-122.0439], [37.5934])[0][0]),
              "Fremont": max(float(utils.to_uv(frame, [-121.9886], [37.5485])[0][0]), len_hi + 2.0)}   # as the paper

    fig.basemap(region=region, projection=projection, frame=["lrtb"])
    fig.grdimage(grid=grid_ll, cmap=cpt_vel, nan_transparent=True, interpolation="c")
    fig.plot(x=trace_lon, y=trace_lat, pen="1.0p,black")
    # the creepmeter codes below the trace (west side), centred under each triangle
    for code, lat, lon, name in creepmeters:
        utils.text_backed(fig, x=lon, y=lat, text=code, justify="TC", offset="0i/-0.16i", font=NOTE_FONT + ",black")
    # the SSE extent bracket (len_lo..len_hi, as the paper) on the east side, above the city labels, short ticks
    bracket_v_km = 4.2
    bracket_lon, bracket_lat = utils.uv_to_lonlat(frame, [len_lo, len_hi], [bracket_v_km, bracket_v_km])
    fig.plot(x=bracket_lon, y=bracket_lat, pen="1.8p,black")
    for u_tick in (len_lo, len_hi):
        tick_lon, tick_lat = utils.uv_to_lonlat(frame, [u_tick, u_tick], [bracket_v_km - 1.0, bracket_v_km])
        fig.plot(x=tick_lon, y=tick_lat, pen="1.8p,black")
    label_lon, label_lat = utils.uv_to_lonlat(frame, [0.5 * (len_lo + len_hi)], [bracket_v_km + 0.6])
    utils.text_backed(fig, x=label_lon[0], y=label_lat[0], text="SSE extent", justify="BC", font="16p,Helvetica,black")
    # the cities above the trace (east side), centred on the city's stretch of the fault (labels only)
    for city, u_city in city_u.items():
        nearest_vertex = int(np.argmin(np.abs(trace_u_km - u_city)))
        city_lon, city_lat = utils.uv_to_lonlat(frame, [u_city], [trace_v_km[nearest_vertex] + 1.3])
        utils.text_backed(fig, x=city_lon[0], y=city_lat[0], text=city, justify="BC", font=NOTE_FONT.replace("Helvetica", "Helvetica-Oblique") + ",black")
    for code, lat, lon, name in creepmeters:             # triangles on top, as the paper
        fig.plot(x=[lon], y=[lat], style=f"i{0.32 * SYM:.2f}c", fill=gold, pen="0.8p,black")
    heading(fig, letter, title)
    with pygmt.config(FONT_ANNOT_PRIMARY="14p,Helvetica", FONT_LABEL="14p,Helvetica"):
        fig.basemap(region=region, projection=projection, frame=["lrtb"], map_scale="jBL+w5k+o0.2i/0.3i")
    # north arrow (a 4 km geovector, true on the oblique map), top left on a translucent white box, "N" under its tail.
    # North in the strike frame is (u, v) = (cos s, sin s): it leans left (toward Point Pinole) and up.
    arrow_km = 4.0
    s = np.radians(frame["strike_deg"])
    du, dv = arrow_km * np.cos(s), arrow_km * np.sin(s)
    assert du < 0 and dv > 0, "the arrow layout assumes north leans left of page-up"
    pad_km, label_km = 0.8, 2.6
    u0 = u_north + 1.0 + pad_km - du                      # tail: the box's left edge 1 km inside the frame
    v0 = half_km - 1.0 - pad_km - dv                      # tip: the box's top edge 1 km inside the frame
    box_u = [u0 + du - pad_km, u0 + du - pad_km, u0 + pad_km, u0 + pad_km]
    box_v = [v0 - label_km, v0 + dv + pad_km, v0 + dv + pad_km, v0 - label_km]
    box_lon, box_lat = utils.uv_to_lonlat(frame, box_u, box_v)
    fig.plot(x=box_lon, y=box_lat, close=True, fill="white", transparency=30)
    arrow_lon, arrow_lat = utils.uv_to_lonlat(frame, [u0], [v0])
    fig.plot(data=np.array([[arrow_lon[0], arrow_lat[0], 0.0, arrow_km]]), style="=0.45c+e+gblack+h0.5", pen="2p,black")
    fig.text(x=arrow_lon[0], y=arrow_lat[0], text="N", justify="TC", offset="0i/-0.06i", font="16p,Helvetica-Bold,black")

    # the distance from Point Pinole along the bottom edge: a linear axis over the same box reads u directly
    # (checked against GMT's own page x of the creepmeters, as the paper's 0.16 km check)
    with pygmt.clib.Session() as lib, pygmt.helpers.GMTTempFile() as page_xy:
        with pygmt.helpers.GMTTempFile() as lonlat_file:
            np.savetxt(lonlat_file.name, [[lon, lat] for code, lat, lon, name in creepmeters])
            lib.call_module("mapproject", f"{lonlat_file.name} -R{region} -J{projection} ->{page_xy.name}")
        page_x = np.loadtxt(page_xy.name, ndmin=2)[:, 0] / 2.54          # GMT default unit cm -> in
    axis_x = np.array([map_w * (u_creepmeter[c[0]] - u_north) / (u_south - u_north) for c in creepmeters])
    axis_error_km = float(np.max(np.abs(page_x - axis_x))) * km_per_in
    assert axis_error_km < 0.16, f"distance axis off the map by {axis_error_km:.3f} km"
    fig.basemap(region=[u_north, u_south, 0, 1], projection=f"X{map_w:.3f}i/{map_h:.3f}i",
                frame=["S", "xa10f5+lDistance from Point Pinole (km)"])
    return map_w, map_h


def draw_map():
    fig = new_figure()
    map_w_target = 8.9
    gap = 0.45
    loc_w = FULL_W - map_w_target - gap - 0.2
    map_w, map_h = fault_map_sideways(fig, map_w_target, LETTERS["map"][0], "Hayward Fault")
    fig.shift_origin(xshift=f"{map_w + gap:.3f}i")
    region = locator_region(loc_w, map_h)
    print(f"locator {loc_w:.2f} in wide, region {region}")
    draw_locator(fig, region, loc_w, LETTERS["map"][1])
    cb_w = loc_w - 0.3
    colorbar(fig, cb_w, cmap=cpt_vel, position=f"x{0.5 * (loc_w - cb_w):.2f}i/-0.3i+w{cb_w:.2f}i/0.16i+h+jTL",
                 frame="xa2f1+lFault-parallel velocity (mm/yr)")
    save(fig, "fig1_map")


# ===================================================================== fig1_steps: B (Hovmoller) over E (stack)
def draw_steps():
    fig = new_figure()
    plot_w = 8.25
    hov_h = 2.55
    stack_h = 1.45
    gap_be = 0.5                                       # B's bottom to E's top: holds E's heading
    col_x = plot_w + 0.35                              # the right column: colour bars, symbol legend, E's legend
    col_w = FULL_W - 0.6 - col_x
    letter_b, letter_e = LETTERS["steps"]

    # E (bottom), drawn first so the origin is its bottom-left corner
    ok_stack = np.isfinite(band_main_stack["mean"])
    region_stack = [t0, t1, -3, float(np.nanmax(band_main_stack["mean"] + band_main_stack["std"])) * 1.08]
    proj_stack = f"X{plot_w}i/{stack_h}i"
    fig.basemap(region=region_stack, projection=proj_stack, frame=["WStr", "xa2f1+lYear", "ya20"])
    envelope_x = np.r_[dates[ok_stack], dates[ok_stack][::-1]]
    envelope_y = np.r_[(band_main_stack["mean"] + band_main_stack["std"])[ok_stack], (band_main_stack["mean"] - band_main_stack["std"])[ok_stack][::-1]]
    fig.plot(x=envelope_x, y=envelope_y, fill="gray@55", close=True)
    for step_epoch in step_epochs_tulepond:
        fig.plot(x=[step_epoch, step_epoch], y=[region_stack[2], region_stack[3]], pen=f"{0.5 * SYM:.2f}p," + orange + "@60")
    fig.plot(x=dates[ok_stack], y=band_main_stack["mean"][ok_stack], pen=f"{0.9 * SYM:.2f}p,black", label=f"InSAR stack (n = {stack_n_label})")
    fig.plot(x=dates, y=np.where(is_event_epoch, np.nan, model_full), pen=f"{1.2 * SYM:.2f}p," + green, label=f"Inter-event {band_main_stack['secular']:.1f} mm/yr")
    fig.plot(x=dates, y=np.where(event_epochs_wide, model_full, np.nan), pen=f"{1.2 * SYM:.2f}p," + orange,
             label=f"{step_epochs_tulepond.size} events (sum {np.sum(band_main_stack['steps']):.0f} mm)")
    fig.basemap(region=region_stack, projection=proj_stack, frame=["WStr", "xa2f1", "ya20"])
    heading(fig, letter_e, "InSAR stack: cumulative fault-parallel slip (mm)", dx="-0.55i")
    fig.legend(position=f"x{col_x:.2f}i/{stack_h:.2f}i+jTL", box=False)

    # B (top)
    fig.shift_origin(yshift=f"{stack_h + gap_be:.2f}i")
    region_hov = [t0, t1, w_lo, w_hi]
    proj_hov = f"X{plot_w}i/-{hov_h}i"
    fig.basemap(region=region_hov, projection=proj_hov, frame=["WStr", "xf1", "ya2.5"])
    fig.grdimage(grid=grid_hov, cmap=cpt_hov, nan_transparent=True)
    fig.plot(x=seis_window.YYYY.values, y=seis_window.km.values, style="c",
             size=SYM * (0.05 + 0.05 * np.clip(seis_window.Mag.values, 0, 5)),
             fill=seis_window.Depth.values, cmap=cpt_dep, pen=f"{0.3 * SYM:.2f}p,white")
    fig.plot(x=cre_window.YYYY.values, y=cre_window.km.values, style=f"s{0.16 * SYM:.3f}c", fill="white", pen=f"{0.6 * SYM:.2f}p,black")
    for band_edge_km in (band_lo, band_hi):
        fig.plot(x=[t0, t1], y=[band_edge_km, band_edge_km], pen=f"{0.7 * SYM:.2f}p,gray25,6_4")
    fig.basemap(region=region_hov, projection=proj_hov, frame=["WStr", "xf1", "ya2.5"])
    top_label(fig, "Distance from Point Pinole (km)", dx="-0.55i", dy="0.06i")
    heading(fig, letter_b, "Tule Pond, slip above the inter-event rate", dx="-0.55i", dy="0.38i")
    # symbol legend of B (in the paper, under C with D's legend): plotted off-region, so only the legend records them
    fig.plot(x=[t0 - 50], y=[w_lo], style=f"c{0.13 * SYM:.3f}c", pen=f"{0.6 * SYM:.2f}p,black", label="Earthquakes")
    fig.plot(x=[t0 - 50], y=[w_lo], style=f"s{0.16 * SYM:.3f}c", fill="white", pen=f"{0.6 * SYM:.2f}p,black", label="Repeaters")
    # B's two colour bars and the symbol legend, stacked in the right column (B's frame: y measured up from its bottom)
    cb_w = col_w - 0.25
    colorbar(fig, cb_w, cmap=cpt_hov, position=f"x{col_x + 0.1:.2f}i/{hov_h + 0.25:.2f}i+w{cb_w:.2f}i/0.16i+h+jTL",
                 frame="xa20f10+lCumulative displacement (mm)")
    colorbar(fig, cb_w, cmap=cpt_dep, position=f"x{col_x + 0.1:.2f}i/{hov_h - 0.75:.2f}i+w{cb_w:.2f}i/0.16i+h+jTL",
                 frame="xa4f2+lEarthquake depth (km)")
    fig.legend(position=f"x{col_x:.2f}i/{hov_h - 1.85:.2f}i+jTL", box=False)
    save(fig, "fig1_steps")


# ===================================================================== fig1_slip_rates: C and D side by side
def draw_slip_rates():
    fig = new_figure()
    panel_w = 4.4
    panel_h = 4.25
    gap_cd = 0.35
    letter_c, letter_d = LETTERS["slip_rates"]
    blues = plt.get_cmap("Blues")

    # C: cumulative slip per event, as the paper
    xmax_profile = float(np.nanmax(cum_prof_raw)) * 1.05
    region_c = [-2, xmax_profile, w_lo, w_hi]
    proj = f"X{panel_w}i/-{panel_h}i"
    fig.basemap(region=region_c, projection=proj, frame=["WStr", "xa20f10+lEvent slip (mm)", "ya2.5"])
    fig.plot(x=[-2, xmax_profile, xmax_profile, -2], y=[band_lo, band_lo, band_hi, band_hi], fill="gray@75", close=True)
    fig.plot(x=[0, 0], y=[w_lo, w_hi], pen="0.6p,gray70")
    n_profiles = step_epochs_tulepond.size
    for i, step_epoch in enumerate(step_epochs_tulepond):
        colour = "/".join(str(int(255 * v)) for v in blues(0.35 + 0.55 * i / (n_profiles - 1))[:3])
        has_dot = np.isfinite(cum_prof_raw[i])
        fig.plot(x=cum_prof_raw[i][has_dot], y=km_window[has_dot], style=f"c{0.045 * SYM:.3f}c", fill=f"{colour}@70")
        fig.plot(x=cum_prof[i], y=km_window, pen=f"{0.9 * SYM:.2f}p,{colour}", label=f"{step_epoch:.2f}")
    fig.basemap(region=region_c, projection=proj, frame=["WStr", "xa20f10", "ya2.5"])
    fig.legend(position="JBR+jBR+o0.12i/0.12i", box=False)
    top_label(fig, "Distance from Point Pinole (km)", dx="-0.55i", dy="0.06i")
    heading(fig, letter_c, "Slip per event", dx="-0.55i", dy="0.38i")

    # D: creep rates, its y axis shared with C
    fig.shift_origin(xshift=f"{panel_w + gap_cd}i")
    region_d = [-1, 10, w_lo, w_hi]
    fig.basemap(region=region_d, projection=proj, frame=["wStr", "xa2f1+lCreep rate (mm/yr)", "ya2.5"])
    fig.plot(x=[-1, 10, 10, -1], y=[band_lo, band_lo, band_hi, band_hi], fill="gray@75", close=True)
    fig.plot(x=[0, 0], y=[w_lo, w_hi], pen="0.6p,gray70")
    rate_style = {"total": ("black", f"{1.5 * SYM:.2f}p,black"), "secular": (green, f"{1.2 * SYM:.2f}p," + green),
                  "event_rate": (orange, f"{1.2 * SYM:.2f}p," + orange)}
    for name in ("total", "secular", "event_rate"):
        has_dot = np.isfinite(rate_points[name])
        fig.plot(x=rate_points[name][has_dot], y=km_budget[has_dot], style=f"c{0.045 * SYM:.3f}c", fill=rate_style[name][0] + "@70")
    rate_labels = {"total": "Sum", "secular": "Inter-event", "event_rate": "Event-driven"}
    for name in ("total", "secular", "event_rate"):
        fig.plot(x=rate_lines[name], y=km_budget, pen=rate_style[name][1])
    for name in ("secular", "event_rate", "total"):
        fig.plot(x=[-50, -49], y=[w_lo, w_lo], pen=rate_style[name][1], label=rate_labels[name])
    arrays_window = aa_rates[(aa_rates.km >= w_lo) & (aa_rates.km <= w_hi) & aa_rates.rate.notna()]
    fig.plot(x=arrays_window.rate.values, y=arrays_window.km.values, style=f"d{0.13 * SYM:.3f}c", pen=f"{0.7 * SYM:.2f}p," + aa_purple,
             label="Alignment arrays")
    creepmeter_legend_done = False
    for code, (km_cm, rate_cm) in cm_rates.items():
        if w_lo <= km_cm <= w_hi:
            legend_label = None if creepmeter_legend_done else "Creepmeters"
            creepmeter_legend_done = True
            fig.plot(data=[[rate_cm, km_cm, cm_bar_half[code]]], error_bar=f"x+p{0.6 * SYM:.2f}p,black+w{0.08 * SYM:.3f}c",
                     style=f"i{0.25 * SYM:.2f}c", fill=gold, pen="0.8p,black", label=legend_label)
            fig.text(x=rate_cm, y=km_cm, text=code, justify="LM", offset="0.2i/0i", font=NOTE_FONT, no_clip=True)   # right of the triangle (paper: left, over the green line)
    fig.basemap(region=region_d, projection=proj, frame=["wStr", "xa2f1", "ya2.5"])
    heading(fig, letter_d, "Creep rates", dy="0.38i")
    fig.legend(position=f"x{panel_w + 0.3:.2f}i/{panel_h:.2f}i+jTL", box=False)
    save(fig, "fig1_slip_rates")


# ===================================================================== fig1_slide_combo: Dani's 8 Dec slide layout
def write_spec(path, lines, ncol=1):
    with open(path, "w") as f:
        f.write(f"N {ncol}\n")
        for line in lines:
            f.write(line + "\n")
    return path


def bar_h(fig, length_in, cmap, x, y, frame, annot_pt=13, label_pt=14):
    """Horizontal colour bar, top-left at (x, y) in, text at the requested on-slide sizes (GMT shrink undone)."""
    shrink = min(1.0, np.sqrt(length_in * 2.54 / 15.0))
    with pygmt.config(FONT_ANNOT_PRIMARY=f"{annot_pt / shrink:.1f}p,Helvetica", FONT_LABEL=f"{label_pt / shrink:.1f}p,Helvetica"):
        fig.colorbar(cmap=cmap, position=f"x{x:.2f}i/{y:.2f}i+w{length_in:.2f}i/0.14i+h+jTL", frame=frame)


def profile_colour(i):
    """C's blue for event i of the five (as the paper: Blues 0.35-0.90)."""
    n = step_epochs_tulepond.size
    return "/".join(str(int(255 * v)) for v in plt.get_cmap("Blues")(0.35 + 0.55 * i / (n - 1))[:3])


def year_lines():
    return [f"S 0.17i - 0.3i - {0.9 * SYM:.2f}p,{profile_colour(i)} 0.38i {e:.2f}"
            for i, e in enumerate(step_epochs_tulepond)]


def draw_slide_combo():
    """The right two-thirds of the 'Five slow slip events' slide, beside hov_fp_slot (A): the paper's B (Tule Pond
    Hovmoller), C (slip per event) and D (creep rates) side by side on one distance axis, E (the stack) under B,
    and every key in the space right of E. Paper data, colours and legend text; headings shortened to fit."""
    fig = new_figure()
    hov_w, slip_w, rate_w = 3.7, 1.6, 1.6
    gap_hs, gap_sr = 0.25, 0.22
    hov_h, stack_h, gap_be = 2.2, 1.5, 0.6
    head = "16p,Helvetica"
    tmp = tmp_dir.name

    # E: the stack (origin = its bottom-left corner)
    ok_stack = np.isfinite(band_main_stack["mean"])
    region_stack = [t0, t1, -3, float(np.nanmax(band_main_stack["mean"] + band_main_stack["std"])) * 1.25]   # headroom for the key
    proj_stack = f"X{hov_w}i/{stack_h}i"
    fig.basemap(region=region_stack, projection=proj_stack, frame=["WStr", "xa2f1+lYear", "ya20"])
    envelope_x = np.r_[dates[ok_stack], dates[ok_stack][::-1]]
    envelope_y = np.r_[(band_main_stack["mean"] + band_main_stack["std"])[ok_stack], (band_main_stack["mean"] - band_main_stack["std"])[ok_stack][::-1]]
    fig.plot(x=envelope_x, y=envelope_y, fill="gray@55", close=True)
    for step_epoch in step_epochs_tulepond:
        fig.plot(x=[step_epoch, step_epoch], y=[region_stack[2], region_stack[3]], pen=f"{0.5 * SYM:.2f}p," + orange + "@60")
    fig.plot(x=dates[ok_stack], y=band_main_stack["mean"][ok_stack], pen=f"{0.9 * SYM:.2f}p,black")
    fig.plot(x=dates, y=np.where(is_event_epoch, np.nan, model_full), pen=f"{1.2 * SYM:.2f}p," + green)
    fig.plot(x=dates, y=np.where(event_epochs_wide, model_full, np.nan), pen=f"{1.2 * SYM:.2f}p," + orange)
    fig.basemap(region=region_stack, projection=proj_stack, frame=["WStr", "xa2f1", "ya20"])
    fig.text(position="TL", text="@%Helvetica-Bold%E@%%  Cumulative fault-parallel slip (mm)", justify="BL",
             offset="-0.55i/0.1i", font=head, no_clip=True)
    stack_spec = write_spec(os.path.join(tmp, "stack_leg.txt"), [
        f"S 0.17i - 0.3i - {0.9 * SYM:.2f}p,black 0.38i InSAR stack (n = {stack_n_label})",
        f"S 0.17i - 0.3i - {1.2 * SYM:.2f}p,{green} 0.38i Inter-event {band_main_stack['secular']:.1f} mm/yr",
        f"S 0.17i - 0.3i - {1.2 * SYM:.2f}p,{orange} 0.38i {step_epochs_tulepond.size} events (sum {np.sum(band_main_stack['steps']):.0f} mm)"])
    with pygmt.config(FONT_ANNOT_PRIMARY="13p,Helvetica"):
        fig.legend(spec=stack_spec, position="JTL+jTL+o0.03i/0.03i", box=False)

    # B: Tule Pond Hovmoller
    fig.shift_origin(yshift=f"{stack_h + gap_be:.2f}i")
    region_hov = [t0, t1, w_lo, w_hi]
    proj_hov = f"X{hov_w}i/-{hov_h}i"
    fig.basemap(region=region_hov, projection=proj_hov, frame=["WStr", "xf1", "ya2.5"])
    fig.grdimage(grid=grid_hov, cmap=cpt_hov, nan_transparent=True)
    fig.plot(x=seis_window.YYYY.values, y=seis_window.km.values, style="c",
             size=SYM * (0.05 + 0.05 * np.clip(seis_window.Mag.values, 0, 5)),
             fill=seis_window.Depth.values, cmap=cpt_dep, pen=f"{0.3 * SYM:.2f}p,white")
    fig.plot(x=cre_window.YYYY.values, y=cre_window.km.values, style=f"s{0.16 * SYM:.3f}c", fill="white", pen=f"{0.6 * SYM:.2f}p,black")
    for band_edge_km in (band_lo, band_hi):
        fig.plot(x=[t0, t1], y=[band_edge_km, band_edge_km], pen=f"{0.7 * SYM:.2f}p,gray25,6_4")
    fig.basemap(region=region_hov, projection=proj_hov, frame=["WStr", "xf1", "ya2.5"])
    top_label(fig, "Distance from Point Pinole (km)", dx="-0.55i", dy="0.06i")
    fig.text(position="TL", text="@%Helvetica-Bold%B@%%  Slip above the inter-event rate", justify="BL",
             offset="-0.55i/0.4i", font=head, no_clip=True)

    # keys, in the space right of E (coordinates from B's bottom-left corner)
    kx = hov_w + gap_hs
    rate_spec = write_spec(os.path.join(tmp, "rate_leg.txt"), [
        f"S 0.17i - 0.3i - {1.2 * SYM:.2f}p,{green} 0.38i Inter-event",
        f"S 0.17i - 0.3i - {1.2 * SYM:.2f}p,{orange} 0.38i Event-driven",
        f"S 0.17i - 0.3i - {1.5 * SYM:.2f}p,black 0.38i Sum"])
    year_spec = write_spec(os.path.join(tmp, "year_leg.txt"), ["H 13p,Helvetica C: Event dates (decimal year)", "N 3"] + year_lines(), ncol=1)
    point_spec = write_spec(os.path.join(tmp, "point_leg.txt"), [
        f"S 0.17i d {0.13 * SYM / 2.54:.3f}i - {0.7 * SYM:.2f}p,{aa_purple} 0.38i Alignment arrays",
        f"S 0.17i i {0.25 * SYM / 2.54:.3f}i {gold} 0.8p,black 0.38i Creepmeter CFW1",
        f"S 0.17i c {0.13 * SYM / 2.54:.3f}i - {0.6 * SYM:.2f}p,black 0.38i Earthquakes",
        f"S 0.17i s {0.16 * SYM / 2.54:.3f}i white {0.6 * SYM:.2f}p,black 0.38i Repeaters"])
    with pygmt.config(FONT_ANNOT_PRIMARY="13p,Helvetica"):
        fig.legend(spec=rate_spec, position=f"x{kx:.2f}i/-0.72i+jTL", box=False)
        fig.legend(spec=point_spec, position=f"x{kx + 1.55:.2f}i/-0.72i+jTL", box=False)
        fig.legend(spec=year_spec, position=f"x{kx:.2f}i/-1.66i+jTL+w3.3i", box=False)
    bar_h(fig, 1.45, cpt_hov, kx + 0.05, -2.5, "xa20f10+lSlip (mm)")
    bar_h(fig, 1.45, cpt_dep, kx + 1.75, -2.5, "xa4f2+lEarthquake depth (km)")

    # C: slip per event
    fig.shift_origin(xshift=f"{hov_w + gap_hs:.2f}i")
    xmax_profile = float(np.nanmax(cum_prof_raw)) * 1.05
    region_c = [-2, xmax_profile, w_lo, w_hi]
    proj_c = f"X{slip_w}i/-{hov_h}i"
    fig.basemap(region=region_c, projection=proj_c, frame=["wStr", "xa20f10+lSlip (mm)", "ya2.5"])
    fig.plot(x=[-2, xmax_profile, xmax_profile, -2], y=[band_lo, band_lo, band_hi, band_hi], fill="gray@75", close=True)
    fig.plot(x=[0, 0], y=[w_lo, w_hi], pen="0.6p,gray70")
    for i, step_epoch in enumerate(step_epochs_tulepond):
        colour = profile_colour(i)
        has_dot = np.isfinite(cum_prof_raw[i])
        fig.plot(x=cum_prof_raw[i][has_dot], y=km_window[has_dot], style=f"c{0.045 * SYM:.3f}c", fill=f"{colour}@70")
        fig.plot(x=cum_prof[i], y=km_window, pen=f"{0.9 * SYM:.2f}p,{colour}")
    fig.basemap(region=region_c, projection=proj_c, frame=["wStr", "xa20f10", "ya2.5"])
    fig.text(position="TL", text="@%Helvetica-Bold%C@%%  Slip per event", justify="BL", offset="0i/0.4i",
             font=head, no_clip=True)

    # D: creep rates
    fig.shift_origin(xshift=f"{slip_w + gap_sr:.2f}i")
    region_d = [-1, 10, w_lo, w_hi]
    proj_d = f"X{rate_w}i/-{hov_h}i"
    fig.basemap(region=region_d, projection=proj_d, frame=["wStr", "xa4f2+lRate (mm/yr)", "ya2.5"])
    fig.plot(x=[-1, 10, 10, -1], y=[band_lo, band_lo, band_hi, band_hi], fill="gray@75", close=True)
    fig.plot(x=[0, 0], y=[w_lo, w_hi], pen="0.6p,gray70")
    rate_style = {"total": ("black", f"{1.5 * SYM:.2f}p,black"), "secular": (green, f"{1.2 * SYM:.2f}p," + green),
                  "event_rate": (orange, f"{1.2 * SYM:.2f}p," + orange)}
    for name in ("total", "secular", "event_rate"):
        has_dot = np.isfinite(rate_points[name])
        fig.plot(x=rate_points[name][has_dot], y=km_budget[has_dot], style=f"c{0.045 * SYM:.3f}c", fill=rate_style[name][0] + "@70")
    for name in ("total", "secular", "event_rate"):
        fig.plot(x=rate_lines[name], y=km_budget, pen=rate_style[name][1])
    arrays_window = aa_rates[(aa_rates.km >= w_lo) & (aa_rates.km <= w_hi) & aa_rates.rate.notna()]
    fig.plot(x=arrays_window.rate.values, y=arrays_window.km.values, style=f"d{0.13 * SYM:.3f}c", pen=f"{0.7 * SYM:.2f}p," + aa_purple)
    in_window = [code for code, (km_cm, _) in cm_rates.items() if w_lo <= km_cm <= w_hi]
    assert in_window == ["CFW1"], f"the key names CFW1 only; creepmeters in the window: {in_window}"
    for code in in_window:
        km_cm, rate_cm = cm_rates[code]
        fig.plot(data=[[rate_cm, km_cm, cm_bar_half[code]]], error_bar=f"x+p{0.6 * SYM:.2f}p,black+w{0.08 * SYM:.3f}c",
                 style=f"i{0.25 * SYM:.2f}c", fill=gold, pen="0.8p,black")
    fig.basemap(region=region_d, projection=proj_d, frame=["wStr", "xa4f2", "ya2.5"])
    fig.text(position="TL", text="@%Helvetica-Bold%D@%%  Creep rate", justify="BL", offset="0i/0.4i",
             font=head, no_clip=True)
    save(fig, "fig1_slide_combo")


if __name__ == "__main__":
    which = sys.argv[1:] or ["map", "steps", "slip_rates"]
    for name in which:
        {"map": draw_map, "steps": draw_steps, "slip_rates": draw_slip_rates, "combo": draw_slide_combo}[name]()
    tmp_dir.cleanup()
