"""AGU 2026 talk: paper Fig 2 split into three slide-sized figures (branch agu2026-talk).

    fig2_interevent   row A-D: inter-event rate, fault-parallel and vertical maps, X-X' and Y-Y' profiles
    fig2_mean_event   row E-H: mean event of the 5 SSEs, same layout, homogeneous and 3D model lines on the profiles
    fig2_mean_event_nomodel   the same row without the model lines and their legend (data only; Dani, 8 Dec)
    fig2_model        row I-L: 3D model map, residual map, cross-fault step along strike, slip at depth with Mw

Adapted from 14_paper_figures.ipynb sections 3 to 14 (code cells 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 29). The data,
colour maps, colour limits, profile lines, site symbols, model colours and Mw text are the paper's; only the layout,
size and text change (talk rules: no vertical text, labels capitalised, fonts >= 13 pt at slide size).

Replots existing outputs of notebooks 04, 06, 07, 08, 09 (and the PyLith GreensFns run 09 used, for the 3D vertical
of panel H, read only) from the working data root; never reads FROZEN_*. Run from the repo root:

    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig2_split.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pygmt
import pyproj
import xarray as xr
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo root (notebook modules)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # talk_style

import insar_utils as utils
import model_config as cfg
import model_utils
from TulePond_filepaths import (alameda_creek_trace_lonlat, lake_elizabeth_trace_lonlat, common_paths, creepmeters,
                                paths_out, paths_gps, des11115_dic, fig2_map_centre_km, fig2_map_half_km,
                                fig2_map_extra_km)
import talk_style as ts

for name, path in common_paths.items():
    assert "FROZEN_" not in str(path), f"{name} points into a frozen release: {path}"

# ----------------------------------------------------------------- constants (cell 7), colours unchanged
median_bin_m = 150.0
median_col = "black"
grey = "gray55"
homog_col = "#0072B2"           # homogeneous model (Okabe-Ito blue), as in the paper
hetero_col = "#D55E00"          # 3D (SFSVM) model (Okabe-Ito vermillion), as in the paper
model_col = hetero_col
aa_labelled = ["HRKT"]

f_fig2_in = os.path.join(paths_out["06_event_field_geometry"], "fig2_inputs.npz")
aa_file = common_paths["aa_summary"]
selected_file = os.path.join(paths_out["09_model_3d"], "selected_model.npz")
homogeneous_file = os.path.join(paths_out["08_model_homogeneous"], "homogeneous_model.npz")
model_data_file = os.path.join(paths_out["07_model_data"], "model_data.npz")
crossings_file = os.path.join(paths_out["04_event_detection"], "event_fraction_by_crossing.csv")
profile_half_width_m = 300.0
for path in (f_fig2_in, selected_file, homogeneous_file, model_data_file, crossings_file):
    assert os.path.exists(path), f"missing input {path}: stop (this script only replots existing outputs)"
    assert "FROZEN_" not in path, path

cpt_dir = str(ts.out_path("gmt_helpers_fig2"))   # this script's own CPTs and legend specs (not notebook 14's)
os.makedirs(cpt_dir, exist_ok=True)

# ----------------------------------------------------------------- talk fonts
F_TITLE = "18p,Helvetica-Bold"
F_HEAD = "16p,Helvetica-Bold"
F_LETTER = "16p,Helvetica-Bold"
F_LABEL = "16p,Helvetica"
F_ANNOT = "14p,Helvetica"
F_SMALL = "13p,Helvetica"          # site / place names on the maps, legends (talk_style SMALL_PT)
F_LINE = "14p,Helvetica-Bold"      # X, X', Y, Y'
F_LEGEND_PT = "14p"

# ----------------------------------------------------------------- loading (cell 9)
fig2_in = np.load(f_fig2_in)
print(str(fig2_in["provenance"]))
grid_x = fig2_in["X"]
grid_y = fig2_in["Y"]
n_rows, n_cols = grid_x.shape
strike = float(fig2_in["strike"])
cross_m = float(fig2_in["cross_m"])
line_names = [str(name) for name in fig2_in["names"]]
n_mean = int(fig2_in["n_events"])


def unpack(field):
    """Profiles of one field of notebook 06 (as cell 9)."""
    out = {}
    for line in line_names:
        profile = {}
        for key in ("d", "v", "de", "ve", "ends"):
            profile[key] = fig2_in[f"prof_{field}_{line}_{key}"]
        out[line] = profile
    return out


fp_profiles = unpack("fp")
up_profiles = unpack("up")
epsg = int(fig2_in["epsg"])
to_utm = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
to_ll = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
dx = float(grid_x[0, 1] - grid_x[0, 0])
dy = float(grid_y[1, 0] - grid_y[0, 0])
assert np.allclose(np.diff(grid_x, axis=1), dx) and np.allclose(np.diff(grid_y, axis=0), dy), "the 06 grid is not regular"
x_origin = float(grid_x[0, 0]) - 0.5 * dx
y_origin = float(grid_y[0, 0]) - 0.5 * dy

prof = pd.read_csv(common_paths["fault_profiles"])
trace_x, trace_y = to_utm.transform(prof.ft_lon.values, prof.ft_lat.values)
trace_tree = cKDTree(np.c_[trace_x, trace_y])
east_normal = np.array([np.sin(np.deg2rad(strike - 90)), np.cos(np.deg2rad(strike - 90))])


def running_median(dist, values, bin_m=median_bin_m):
    """Binned median on each side of the fault (as cell 9)."""
    out = []
    for side_sign in (-1, 1):
        edges = np.sort(side_sign * np.arange(0.0, cross_m + bin_m, bin_m))
        bin_index = np.digitize(dist, edges)
        centres = []
        medians = []
        for i in range(1, len(edges)):
            in_bin = (bin_index == i) & (side_sign * dist > 0)
            if in_bin.sum() >= 3:
                centres.append(0.5 * (edges[i - 1] + edges[i]))
                medians.append(np.median(values[in_bin]))
        out.append((np.array(centres), np.array(medians)))
    return out


# ----------------------------------------------------------------- map window (cell 11)
km_of = utils.lat_to_km_map(common_paths["fault_profiles"])
centre_index = int(np.argmin(np.abs(km_of(prof.ft_lat.values) - fig2_map_centre_km)))
centre_x, centre_y = to_utm.transform(prof.ft_lon[centre_index], prof.ft_lat[centre_index])
centre_x = float(centre_x)
centre_y = float(centre_y)
half_ns_km = fig2_map_half_km + fig2_map_extra_km
lon_w, lat_s = to_ll.transform(centre_x - fig2_map_half_km * 1e3, centre_y - half_ns_km * 1e3)
lon_e, lat_n = to_ll.transform(centre_x + fig2_map_half_km * 1e3, centre_y + half_ns_km * 1e3)
region_map = [lon_w, lon_e, lat_s, lat_n]

lat_q = np.arange(lat_s - 0.002, lat_n + 0.002, 0.00025)
lon_q = np.arange(lon_w - 0.002, lon_e + 0.002, 0.0003)
lon_grid, lat_grid = np.meshgrid(lon_q, lat_q)
east_q, north_q = to_utm.transform(lon_grid, lat_grid)
col_q = np.round((east_q - x_origin) / dx - 0.5).astype(int)
row_q = np.round((north_q - y_origin) / dy - 0.5).astype(int)
on_06_grid = (col_q >= 0) & (col_q < n_cols) & (row_q >= 0) & (row_q < n_rows)
_, nearest_trace = trace_tree.query(np.c_[east_q.ravel(), north_q.ravel()])
offset_from_trace = np.c_[east_q.ravel(), north_q.ravel()] - np.c_[trace_x, trace_y][nearest_trace]
side_q = np.dot(offset_from_trace, east_normal).reshape(east_q.shape)


def to_grid(field_map, balance):
    """Resample one map of notebook 06 to the regular lon/lat grid (as cell 11)."""
    values = np.full(lon_grid.shape, np.nan)
    values[on_06_grid] = field_map[row_q[on_06_grid], col_q[on_06_grid]]
    if balance:
        values -= 0.5 * (np.nanmedian(values[side_q < 0]) + np.nanmedian(values[side_q > 0]))
    return xr.DataArray(values, coords={"lat": lat_q, "lon": lon_q}, dims=("lat", "lon"))


lines_ll = {}
for line, profile in fp_profiles.items():
    x_west, y_west, x_east, y_east = profile["ends"]
    lines_ll[line] = to_ll.transform(np.array([x_west, x_east]), np.array([y_west, y_east]))
cfw_rows = [meter for meter in creepmeters if meter[0] == "CFW1"]
assert len(cfw_rows) == 1, "CFW1 must appear once in TulePond_filepaths.creepmeters"
cfw = cfw_rows[0]
aa = utils.load_aa_summary(aa_file)
aa = aa[(aa.long_deg > lon_w) & (aa.long_deg < lon_e) & (aa.lat_deg > lat_s) & (aa.lat_deg < lat_n)]

# ----------------------------------------------------------------- sites (cell 13)
rain_gauges = {}
for station_id, name in (("USC00043244", "Fremont"),):
    head = pd.read_csv(os.path.join(common_paths["ghcn_dir"], f"{station_id}.csv"), nrows=1)
    rain_gauges[name] = (float(head.LATITUDE.iloc[0]), float(head.LONGITUDE.iloc[0]))
gauge_col = "white"
gnss_name = common_paths["ref_station"]
sta_list_file = paths_gps["StaList"].format(frame=des11115_dic["Frame"])
sta_list = pd.read_csv(sta_list_file, sep=r"\s+", header=None, names=["site", "lat", "lon", "start_yr", "end_yr"])
gnss_rows = sta_list[sta_list.site == gnss_name]
assert len(gnss_rows) == 1, f"{gnss_name} must appear once in {sta_list_file}"
gnss_lat = float(gnss_rows.lat.iloc[0])
gnss_lon = float(gnss_rows.lon.iloc[0])
gnss_col = "black"

# ----------------------------------------------------------------- talk layout (cm)
Hm = 9.6                                            # map height (the paper: 3.95 cm)
_, map_h_4cm = utils.gmt_map_size(region_map, "M4c")
Wm = 4.0 * Hm / map_h_4cm
proj_map = f"M{Wm:.3f}c"
paper_Hm = 2 * 1.85 + 0.25                          # the paper's map height, to scale its cm offsets
s_map = Hm / paper_Hm
gap_map = 0.35
gap_pair = 0.65                                     # room for the -10 and 10 annotations
Hp = 0.5 * (Hm - gap_pair)                          # one profile panel
Wp = 5.3
gap_col = 0.95                                      # room for the 2 and -2 annotations
x_prof = 2 * Wm + gap_map + 1.75                    # left edge of the profiles (room for the y annotation)
y_top_label = 0.15                                  # panel letters and horizontal y labels sit this far above a panel
y_heading = 0.95                                    # column headings
y_title = 1.85                                      # figure title
cb_h = 0.4                                          # colour-bar thickness
lim_prof_fpup = {"rate": 10.0, "event": 10.0}       # as the paper
print(f"map {Wm:.2f} x {Hm:.2f} cm; profiles {Wp} x {Hp:.2f} cm; right edge {x_prof + 2 * Wp + gap_col:.1f} cm")

gmt_settings = dict(FONT="16p,Helvetica", FONT_ANNOT_PRIMARY=F_ANNOT, FONT_LABEL=F_LABEL, MAP_FRAME_TYPE="plain",
                    MAP_FRAME_PEN="1.2p", MAP_TICK_PEN_PRIMARY="1.2p", MAP_TICK_LENGTH_PRIMARY="4p",
                    MAP_LABEL_OFFSET="6p", MAP_ANNOT_OFFSET="4p", FORMAT_GEO_MAP="ddd.xx")


def bar_font(length_cm, pt):
    """Size to ask GMT for so a colour bar's text shows at `pt`: GMT scales colour-bar text by sqrt(length / 15 cm)
    (bars shorter than 15 cm; tested on GMT 6.6)."""
    return f"{pt / np.sqrt(min(length_cm, 15.0) / 15.0):.3g}p"


def colour_bar_h(fig, cpt, lim, label, x_centre, length):
    """Horizontal colour bar under the two maps, label underneath (horizontal)."""
    with pygmt.config(FONT_ANNOT_PRIMARY=bar_font(length, 14), FONT_LABEL=bar_font(length, 16)):
        fig.colorbar(cmap=cpt, position=f"x{x_centre}c/-0.35c+w{length}c/{cb_h}c+jTC+h",
                     frame=f"xa{max(1, round(lim / 2)):g}+l{label}")


def heading(fig, x, y, text, font=F_HEAD, justify="BC"):
    """Text at page position (x, y) cm from the current origin."""
    fig.text(x=x, y=y, text=text, font=font, justify=justify, no_clip=True,
             region=[0, 1, 0, 1], projection="X1c/1c")


def title(fig, text):
    heading(fig, 0.0, Hm + y_title, text, font=F_TITLE, justify="BL")


def profile_line_labels(fig):
    for line, (line_lon, line_lat) in lines_ll.items():
        fig.text(x=line_lon[0], y=line_lat[0], text=line, justify="RM", offset="-0.15c/0c", font=F_LINE)
        fig.text(x=line_lon[1], y=line_lat[1], text=line + "'", justify="LM", offset="0.15c/0c", font=F_LINE)


def map_frame_scale(fig):
    with pygmt.config(MAP_ANNOT_OFFSET="9p"):         # "2 km" clear of the scale-bar ticks
        fig.basemap(region=region_map, projection=proj_map, frame=["lrtb"], map_scale="jBL+w2k+o0.6c/1.1c")


def map_base(fig, grid, cpt, letter, stations=False, places=False):
    """One map, north up, as cell 17 (sizes scaled to the slide)."""
    fig.basemap(region=region_map, projection=proj_map, frame=["lrtb"])
    fig.grdimage(grid=grid, cmap=cpt, nan_transparent=True)
    fig.plot(x=prof.ft_lon.values, y=prof.ft_lat.values, pen="1.4p,black")
    for line_lon, line_lat in lines_ll.values():
        fig.plot(x=line_lon, y=line_lat, pen="2.0p,black")
    profile_line_labels(fig)
    if places:
        line_h = 0.5                               # cm between the two label lines (13 pt)
        map_places = [(("Alameda", "Creek"), -121.980765, 37.572280, 0.3, 0.45),
                      (("Lake", "Elizabeth"), -121.962053, 37.549023, 0.4, 0.12),
                      (("Tule", "Pond"), -121.975545, 37.558686, -0.35, -0.45)]   # cell 13, leaders scaled below
        for (first, second), place_lon, place_lat, leader_dx, leader_dy in map_places:
            leader_dx *= s_map
            leader_dy *= s_map
            if leader_dy > 0:
                near_line, far_line, far_dy, justify = second, first, leader_dy + line_h, "B"
            else:
                near_line, far_line, far_dy, justify = first, second, leader_dy - line_h, "T"
            justify += "L" if leader_dx >= 0 else "R"
            fig.text(x=place_lon, y=place_lat, text=near_line, justify=justify,
                     offset=f"{leader_dx:.3f}c/{leader_dy:.3f}c+v1.0p,black", font=F_SMALL)
            for text, text_dy in ((near_line, leader_dy), (far_line, far_dy)):
                utils.text_backed(fig, x=place_lon, y=place_lat, text=text, justify=justify,
                                  offset=f"{leader_dx:.3f}c/{text_dy:.3f}c", font=F_SMALL)
    if stations:
        used = aa.site_code.isin(aa_labelled)
        fig.plot(x=aa.long_deg.values[used], y=aa.lat_deg.values[used], style="s0.36c", fill="black", pen="0.8p,white")
        for _, array_row in aa[used].iterrows():
            utils.text_backed(fig, x=array_row.long_deg, y=array_row.lat_deg, text=array_row.site_code,
                              justify="LM", offset="0.3c/0.25c", font=F_SMALL)
        fig.plot(x=[cfw[2]], y=[cfw[1]], style="i0.45c", fill="#F0E442", pen="1.0p,black")
        utils.text_backed(fig, x=cfw[2], y=cfw[1], text="CFW1", justify="RM", offset="-0.3c/0c", font=F_SMALL)
        for name, (gauge_lat, gauge_lon) in rain_gauges.items():
            fig.plot(x=[gauge_lon], y=[gauge_lat], style="d0.45c", fill=gauge_col, pen="1.2p,black")
            utils.text_backed(fig, x=gauge_lon, y=gauge_lat, text=name, justify="LM", offset="0.32c/0c", font=F_SMALL)
        fig.plot(x=[gnss_lon], y=[gnss_lat], style="a0.34c", fill=gnss_col, pen="0.6p,white")
        utils.text_backed(fig, x=gnss_lon, y=gnss_lat, text=gnss_name, justify="BC", offset="-0.2c/0.32c", font=F_SMALL)
    fig.text(position="TL", text=letter, justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER, no_clip=True)
    map_frame_scale(fig)


def two_maps(fig, field, balance, tag, letters, cb_label, cols, stations_on=(), places_on=()):
    """The two maps of a row with headings and one horizontal colour bar under them (cell 17, los_maps).
    Same colour limit rule as the paper: 98th percentile of |value| over both maps, rounded up to 0.5, min 0.3."""
    grids = {}
    lim = 0.3
    for col in cols:
        grids[col] = to_grid(field[col], balance)
        finite = grids[col].values[np.isfinite(grids[col].values)]
        lim = max(lim, float(np.nanpercentile(np.abs(finite), 98)))
    lim = float(np.ceil(lim * 2) / 2)
    cpt = utils.write_cpt(os.path.join(cpt_dir, f"fp_up_{tag}.cpt"), "RdBu_r", -lim, lim)
    for k, col in enumerate(cols):
        if k:
            fig.shift_origin(xshift=f"{Wm + gap_map}c")
        map_base(fig, grids[col], cpt, letters[k], stations=letters[k] in stations_on, places=letters[k] in places_on)
        heading(fig, 0.5 * Wm, Hm + y_heading, col.capitalize())
    fig.shift_origin(xshift=f"-{Wm + gap_map}c")
    colour_bar_h(fig, cpt, lim, cb_label, Wm + 0.5 * gap_map, 0.62 * (2 * Wm + gap_map))
    print(f"[{tag}] map colour limit +/- {lim:g}")
    return lim


def profile_pairs(fig, value_key, dist_key, lim, letters, ylab, prof_set, cols, model_lines=None):
    """X above Y for each column (cell 17, los_profile_pairs), drawn from (x_prof, 0). Horizontal y label after the
    letter above the first column; x label under both lower panels."""
    cross_km = cross_m / 1e3
    for k, col in enumerate(cols):
        for j, line in enumerate(line_names):
            x0 = x_prof + k * (Wp + gap_col)
            y0 = (1 - j) * (Hp + gap_pair)
            fig.shift_origin(xshift=f"{x0}c", yshift=f"{y0}c")
            profile = prof_set[col][line]
            dist = profile[dist_key]
            values = profile[value_key]
            x_frame = "xa1f0.2"
            sides = ("W" if k == 0 else "w") + ("Srt" if j == 1 else "srt")
            fig.basemap(region=[-cross_km, cross_km, -lim, lim], projection=f"X{Wp}c/{Hp}c",
                        frame=[sides, x_frame, f"ya{lim / 2:g}"])
            fig.plot(x=np.asarray(dist) / 1e3, y=values, style="c0.05c", fill=grey, transparency=30)
            if model_lines is not None:
                for lines_by_key, line_col, _ in model_lines:
                    if (col, line) not in lines_by_key:
                        continue
                    model_dist, model_values = lines_by_key[(col, line)]
                    for side_sign in (-1, 1):
                        on_side = side_sign * model_dist > 0
                        order = np.argsort(model_dist[on_side])
                        fig.plot(x=model_dist[on_side][order] / 1e3, y=model_values[on_side][order], pen="2.2p," + line_col)
            for median_x, median_values in running_median(dist, values):
                fig.plot(x=np.asarray(median_x) / 1e3, y=median_values, pen="2.2p," + median_col)
            fig.plot(x=[0, 0], y=[-lim, lim], pen="1.0p,gray50")
            if model_lines is not None and len(model_lines) > 1 and k == 0 and j == 1:
                legend_file = os.path.join(cpt_dir, "legend_models.txt")
                with open(legend_file, "w") as handle:
                    for _, line_col, line_label in model_lines:
                        handle.write(f"S 0.3c - 0.6c - 2.2p,{line_col} 0.75c {line_label}\n")
                with pygmt.config(FONT_ANNOT_PRIMARY=F_LEGEND_PT):
                    fig.legend(spec=legend_file, position="jBC+o0c/0.12c", box="+gwhite+c0.1c/0.06c")
            fig.text(position="TL", text=line, font=F_LINE, offset="0.15c/-0.12c")
            fig.text(position="TR", text=line + "'", font=F_LINE, offset="-0.15c/-0.12c")
            if j == 0:
                fig.text(position="TL", text=letters[k], justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER,
                         no_clip=True)
                if k == 0:                         # horizontal y label, right of the letter
                    fig.text(position="TL", text=ylab, justify="BL", offset=f"0.55c/{y_top_label}c", font=F_LABEL,
                             no_clip=True)
                heading(fig, 0.5 * Wp, Hp + y_heading, col.capitalize())
            fig.shift_origin(xshift=f"-{x0}c", yshift=f"-{y0}c")
    heading(fig, x_prof + Wp + 0.5 * gap_col, -0.85, "Cross-fault distance (km)", font=F_LABEL, justify="TC")   # one x label


def save(fig, stem):
    path = ts.out_path(stem)
    fig.savefig(str(path) + ".png", dpi=ts.DPI, transparent=False, crop="+gwhite", anti_alias=True, show=False)
    fig.savefig(str(path) + ".pdf", transparent=False, crop="+gwhite", anti_alias=True, show=False)
    print("Saved to:", str(path) + ".png")


# ----------------------------------------------------------------- model products (cells 19, 21)
model = np.load(selected_file)
compare = np.load(homogeneous_file)
model_data = np.load(model_data_file)
for product, product_file in ((model, selected_file), (compare, homogeneous_file)):
    assert np.array_equal(product["sample_lon"], model_data["sample_lon"]) and \
        np.array_equal(product["sample_lat"], model_data["sample_lat"]), f"{product_file} is not on the samples of 07"
assert np.array_equal(model["keep"], compare["keep"]), "the two models have different fitted samples"
model_with_plane_mm = model["model_mm"] + model["plane_mm"]
assert np.allclose(model_data["data_mm"] - model_with_plane_mm, model["residual_mm"], atol=1e-6), "E - I != J"
mw_text = (f"M@-w@- {float(model['Mw_30gpa']):.2f} (30 GPa), {float(model['Mw_sfcvm']):.2f} "
           f"({float(model['mu_effective_gpa']):.1f} GPa, USGS SFSVM)")
print("Mw text:", mw_text)


def profile_dots(product):
    """A model's fault-parallel values at the samples near each profile line (cell 19)."""
    dots = {}
    modelled = product["model_mm"] + product["plane_mm"]
    for line in line_names:
        ends = fp_profiles[line]["ends"]
        on_line, along_m = model_utils.profile_samples(model_data["sample_lon"], model_data["sample_lat"], ends, epsg,
                                                       profile_half_width_m)
        on_line &= model["keep"]
        half_length_m = 0.5 * np.hypot(ends[2] - ends[0], ends[3] - ends[1])
        dots[("fault-parallel", line)] = (along_m[on_line] - half_length_m, modelled[on_line])
    return dots


def vertical_dots(product):
    """The 3D model's vertical at the samples near each profile line (cell 19), from the existing PyLith GreensFns
    output (read only), with the same consistency asserts as the notebook."""
    gnpz = np.load(os.path.join(cfg.gf_gf_dir, f"G_{cfg.gf_run}.npz"))
    assert np.array_equal(gnpz["sample_lon"], model_data["sample_lon"]) and \
        np.array_equal(gnpz["sample_lat"], model_data["sample_lat"]), f"G_{cfg.gf_run} is not on the samples of 07"
    assert np.allclose(gnpz["fault_xyz"][gnpz["vertex_index"]], product["imp_xyz"], atol=1e-6), "impulse order differs"
    _, _, slip, point_xyz, disp = model_utils.read_gf_run(cfg.gf_pylith_output_dir, cfg.gf_run)
    left_lateral = slip[:, :, 1]
    k_vertex = np.argmax(np.abs(left_lateral), axis=1)
    assert np.array_equal(k_vertex, gnpz["vertex_index"]), "impulse -> vertex differs from the stored G"
    sign = np.sign(left_lateral[np.arange(k_vertex.size), k_vertex]) * float(gnpz["sign_rl"])
    dist, order = cKDTree(point_xyz[:, :2]).query(np.c_[gnpz["sample_x"], gnpz["sample_y"]])
    assert dist.max() < 1e-3, "a sample has no PyLith output point within 1 mm"
    G_fp = np.einsum("kpc,c->pk", disp[:, order, :], gnpz["look"]) * sign[None, :]
    assert np.allclose(G_fp, gnpz["G_rl_m_per_m"], rtol=0, atol=1e-12), "rebuilt fault-parallel G differs"
    assert np.allclose(G_fp @ product["slip_mm"], product["model_mm"], rtol=0, atol=1e-9), "rebuilt model differs"
    up_mm = (disp[:, order, 2].T * sign[None, :]) @ product["slip_mm"]
    dots = {}
    for line in line_names:
        ends = up_profiles[line]["ends"]
        assert np.allclose(ends, fp_profiles[line]["ends"]), f"{line}: the vertical and fault-parallel lines differ"
        on_line, along_m = model_utils.profile_samples(model_data["sample_lon"], model_data["sample_lat"], ends, epsg,
                                                       profile_half_width_m)
        on_line &= product["keep"]
        half_length_m = 0.5 * np.hypot(ends[2] - ends[0], ends[3] - ends[1])
        dots[("vertical", line)] = (along_m[on_line] - half_length_m, up_mm[on_line])
    return dots


model_lines = [(profile_dots(compare), homog_col, "Homogeneous"),
               ({**profile_dots(model), **vertical_dots(model)}, hetero_col, "3D (SFSVM)")]

crossings04 = pd.read_csv(crossings_file)
assert np.array_equal(np.asarray(model["crossing_km"], float), crossings04.km.values.astype(float)), "09's crossings are not 04's"
assert float(model["step_inner_km"]) == 0.06 and float(model["step_outer_km"]) == 0.15, "panel K steps must be 60-150 m"
k_line_km = np.asarray(model["crossing_km"], float)
k_data_mm = np.asarray(model["data_step_mm"], float)
k_model_mm = np.asarray(model["model_step_mm"], float)
finite_k = np.isfinite(k_data_mm) & np.isfinite(k_model_mm)

# ----------------------------------------------------------------- the fields (cell 29)
cols = ["fault-parallel", "vertical"]
fpup_rate = {"fault-parallel": fig2_in["fp_rate"], "vertical": fig2_in["up_rate"]}
fpup_event = {"fault-parallel": fig2_in["fp_event"], "vertical": fig2_in["up_event"]}
fpup_profiles = {"fault-parallel": fp_profiles, "vertical": up_profiles}


def fig_interevent():
    fig = pygmt.Figure()
    pygmt.config(**gmt_settings)
    title(fig, "Inter-event rate")
    two_maps(fig, fpup_rate, True, "rate", ["A", "B"], "Rate (mm/yr)", cols, stations_on=("B",))
    profile_pairs(fig, "v", "d", lim_prof_fpup["rate"], ["C", "D"], "Rate (mm/yr)", fpup_profiles, cols)
    save(fig, "fig2_interevent")


def fig_mean_event(with_models=True, stem="fig2_mean_event"):
    """Row E-H. with_models=False (Dani, 8 Dec): the same figure without the homogeneous and 3D model lines and
    their legend, i.e. the data only (maps, profile dots, running median)."""
    fig = pygmt.Figure()
    pygmt.config(**gmt_settings)
    title(fig, f"Mean event ({n_mean} events)")
    lim_event = two_maps(fig, fpup_event, False, "event", ["E", "F"], "Displacement (mm)", cols, places_on=("F",))
    profile_pairs(fig, "ve", "de", lim_prof_fpup["event"], ["G", "H"], "Displacement (mm)", fpup_profiles, cols,
                  model_lines=model_lines if with_models else None)
    save(fig, stem)
    return lim_event


def fig_model(lim):
    """Row I-L (cell 23, model_row), I and J on the colour scale of E and F."""
    fig = pygmt.Figure()
    pygmt.config(**gmt_settings)
    title(fig, "Model (fault-parallel)")
    cpt = utils.write_cpt(os.path.join(cpt_dir, "model_fp.cpt"), "RdBu_r", -lim, lim)
    block_area = np.ptp(model["block_lon"], axis=1) * np.ptp(model["block_lat"], axis=1)
    for k, (letter, values, panel_title) in enumerate((("I", model_with_plane_mm, "Model"),
                                                       ("J", model["residual_mm"], "Residual"))):
        if k:
            fig.shift_origin(xshift=f"{Wm + gap_map}c")
        fig.basemap(region=region_map, projection=proj_map, frame=["lrtb"])
        blocks_file = os.path.join(cpt_dir, f"blocks_{letter}.txt")
        with open(blocks_file, "w") as handle:
            for block in np.argsort(-block_area):
                if "keep" in model.files and not bool(model["keep"][block]):
                    continue
                handle.write(f"> -Z{values[block]:.4f}\n")
                for corner_lon, corner_lat in zip(model["block_lon"][block], model["block_lat"][block]):
                    handle.write(f"{corner_lon:.6f} {corner_lat:.6f}\n")
        fig.plot(data=blocks_file, fill="+z", cmap=cpt, close=True)
        fig.plot(x=prof.ft_lon.values, y=prof.ft_lat.values, pen="1.4p,black")
        for line_lon, line_lat in lines_ll.values():
            fig.plot(x=line_lon, y=line_lat, pen="2.0p,black")
        profile_line_labels(fig)
        fig.text(position="TL", text=letter, justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER, no_clip=True)
        heading(fig, 0.5 * Wm, Hm + y_heading, panel_title)
        map_frame_scale(fig)
    fig.shift_origin(xshift=f"-{Wm + gap_map}c")
    colour_bar_h(fig, cpt, lim, "Displacement (mm)", Wm + 0.5 * gap_map, 0.62 * (2 * Wm + gap_map))

    # K and L to the right of the maps, sharing the along-strike axis
    x_k = x_prof + 0.6                                   # room for the "0.5 km" depth ticks
    Wk = 9.8                                            # leaves room right of L for its colour bar
    Hk = 4.3                                             # tall enough for a one-row legend over the K peak
    gap_kl = 1.4                                        # the L label and the two-line Mw text
    Hl = Hm - Hk - gap_kl
    km_view = [54.0, 65.0]
    # K
    fig.shift_origin(xshift=f"{x_k}c", yshift=f"{Hl + gap_kl}c")
    k_view = (k_line_km >= km_view[0]) & (k_line_km <= km_view[1]) & finite_k
    highest_mm = max(np.nanmax(k_data_mm[k_view]), np.nanmax(k_model_mm[k_view]))
    lowest_mm = min(0.0, np.nanmin(k_data_mm[k_view]), np.nanmin(k_model_mm[k_view]))
    slip_top = float(np.ceil(highest_mm / 2 + 1) * 2)
    slip_bottom = float(np.floor(lowest_mm / 2) * 2)
    region_k = km_view + [slip_bottom, slip_top]
    fig.basemap(region=region_k, projection=f"X{Wk}c/{Hk}c", frame=["Wsrt", "xa2f1", f"ya{slip_top / 2:g}"])
    fig.plot(x=km_view, y=[0, 0], pen="0.8p,gray60")
    k_plot = np.where(finite_k, 1.0, np.nan)
    fig.plot(x=k_line_km[finite_k], y=k_data_mm[finite_k], style="c0.12c", fill=median_col)
    fig.plot(x=k_line_km, y=k_model_mm * k_plot, pen="2.2p," + model_col)
    legend_file = os.path.join(cpt_dir, "legend_k.txt")
    with open(legend_file, "w") as handle:
        handle.write("N 5.0 3.6\n")                         # one row: clear of the data under the top axis
        handle.write(f"S 0.3c c 0.16c {median_col} - 0.75c InSAR (60-150 m)\n")
        handle.write(f"S 0.3c - 0.6c - 2.2p,{model_col} 0.75c 3D (SFSVM)\n")
    with pygmt.config(FONT_ANNOT_PRIMARY=F_LEGEND_PT):
        fig.legend(spec=legend_file, position="jTL+o0.1c/0.08c+w8.6c", box=False)
    mm_per_cm = (slip_top - slip_bottom) / Hk
    for name, ends in (("Alameda Creek", alameda_creek_trace_lonlat), ("Lake Elizabeth", lake_elizabeth_trace_lonlat)):
        ends_km = km_of(np.array([lat for _, lat in ends]))
        nearest_m = [111e3 * np.min(np.hypot((prof.ft_lon - lon) * np.cos(np.radians(lat)), prof.ft_lat - lat))
                     for lon, lat in ends]
        assert max(nearest_m) < 100, f"{name}: a point is {max(nearest_m):.0f} m from the fault-profile trace"
        bar_cm = abs(ends_km[1] - ends_km[0]) * Wk / (km_view[1] - km_view[0])
        fig.plot(data=np.array([[float(np.mean(ends_km)), slip_top + 0.12 * mm_per_cm, bar_cm, 0.14]]), style="r",
                 fill="#56B4E9", no_clip=True)     # on the top axis, as in the paper
        if name == "Alameda Creek":                # ends at its bar; Lake Elizabeth starts at its bar (centred, they overlap)
            fig.text(x=float(max(ends_km)), y=slip_top + 0.25 * mm_per_cm, text=name, font=F_ANNOT, justify="RB",
                     no_clip=True)
        else:
            fig.text(x=float(min(ends_km)), y=slip_top + 0.25 * mm_per_cm, text=name, font=F_ANNOT, justify="LB",
                     no_clip=True)
    # after the data-coordinate text (heading resets -R -J); the letter K on the heading line, clear of the names
    heading(fig, 0.0, Hk + y_heading, "K", font=F_LETTER, justify="BL")
    heading(fig, 0.5 * Wk, Hk + y_heading, "Cross-fault step (mm)")
    # L
    fig.shift_origin(yshift=f"-{Hl + gap_kl}c")
    z_max = 1.0
    z_axis = np.arange(0.00625, z_max, 0.0125)
    km_axis = np.arange(km_view[0], km_view[1] + 1e-9, 0.025)
    km_mesh, z_mesh = np.meshgrid(km_axis, z_axis)
    slip_grid = griddata(np.c_[model["imp_km"], model["imp_depth_km"]], model["slip_mm"], (km_mesh, z_mesh),
                         method="linear")
    grid_l = xr.DataArray(slip_grid, coords=dict(depth=z_axis, km=km_axis), dims=("depth", "km"))
    slip_max = float(np.nanmax(slip_grid))
    cpt_l = utils.write_cpt(os.path.join(cpt_dir, "slip.cpt"), "magma", 0.0, slip_max)
    region_l = km_view + [0.0, z_max]
    proj_l = f"X{Wk}c/-{Hl}c"
    fig.basemap(region=region_l, projection=proj_l, frame=["WSrt", "xa2f1+lDistance from Point Pinole (km)", "ya0.5f0.25+u km"])
    fig.grdimage(grid=grid_l, cmap=cpt_l, nan_transparent=True)
    fig.basemap(region=region_l, projection=proj_l, frame=["WSrt", "xa2f1", "ya0.5f0.25+u km"])   # depth unit on the ticks
    fig.text(position="TL", text="L", justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER, no_clip=True)
    mw_first, mw_second = mw_text.split("), ", 1)              # the paper's text on two lines (it is wider than L)
    fig.text(position="TR", text=mw_first + "),", justify="BR", offset=f"0c/{y_top_label + 0.62}c", font=F_ANNOT,
             no_clip=True)
    fig.text(position="TR", text=mw_second, justify="BR", offset=f"0c/{y_top_label}c", font=F_ANNOT, no_clip=True)
    fig.text(position="BL", text="North", justify="BL", offset="0.2c/0.2c", font="14p,Helvetica,white")
    fig.text(position="BR", text="South", justify="BR", offset="-0.2c/0.2c", font="14p,Helvetica,white")
    bar_l = Hl - 1.15                                    # the bar, with its label above it, as tall as L
    with pygmt.config(FONT_ANNOT_PRIMARY=bar_font(bar_l, 14)):
        fig.colorbar(cmap=cpt_l, position=f"x{Wk + 0.35}c/0c+w{bar_l}c/{cb_h}c+jBL",
                     frame=[f"xa{max(1, round(slip_max / 3)):g}"])
    heading(fig, Wk + 0.3, bar_l + 0.15, "(mm)", font=F_LABEL, justify="BL")
    heading(fig, Wk + 0.3, bar_l + 0.72, "Slip", font=F_LABEL, justify="BL")
    fig.shift_origin(xshift=f"-{x_k}c")
    print(f"K/L {Wk:.2f} cm wide; K {Hk:.2f} cm, L {Hl:.2f} cm; slip max {slip_max:.2f} mm")
    save(fig, "fig2_model")


if __name__ == "__main__":
    if sys.argv[1:] == ["mean_nomodel"]:
        fig_mean_event(with_models=False, stem="fig2_mean_event_nomodel")
        sys.exit(0)
    fig_interevent()
    lim_event = fig_mean_event()
    fig_mean_event(with_models=False, stem="fig2_mean_event_nomodel")
    fig_model(lim_event)
