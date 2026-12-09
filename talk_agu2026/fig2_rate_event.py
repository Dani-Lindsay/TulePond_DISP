"""AGU 2026 talk: paper Fig 2 rows A-H (inter-event rate and mean SSE) as one slide figure, 2 rows x 3 columns.

Dani, 9 Dec: row names ("Inter-event", "SSE displacement") on the left instead of titles above; then (later) "just drop
the vertical panels" (the vertical profiles) and size it for the "Tule Pond Displacement Fields" slide, where it sits
left of the three schematics: about 6 x 5.6 in at 100 %, maps as large as on that slide, text at slide-figure size
(10-13 pt, smaller than the other talk figures).
Rows: inter-event rate (A-C) and the mean of the five SSEs (D-F), no model lines. Columns: fault-parallel map,
vertical map, fault-parallel profiles (X-X' over Y-Y'); the three columns the same width and height.
The profile y labels run up the profile axis; one colour bar per row under its maps.

Data, colour maps, colour-limit rule, profile lines, site symbols and running medians are fig2_split.py's (= paper
notebook 14), imported from it; only the layout, sizes and fonts change. Run from the repo root:

    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig2_rate_event.py
"""
import os
import sys

import numpy as np
import pygmt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_split as f2                                   # loads notebook 06's fig2_inputs (no figures drawn)
import insar_utils as utils

# ----------------------------------------------------------------- fonts (pt): sized for this slide, not 14-16 pt
PT_ANNOT, PT_LABEL, PT_SMALL = 11, 12, 10
f2.F_SMALL = f"{PT_SMALL}p,Helvetica"                     # site / place names (fig2_split reads these at call time)
f2.F_LINE = "11p,Helvetica-Bold"                          # X, X', Y, Y'
f2.F_LETTER = "13p,Helvetica-Bold"
F_HEAD = "13p,Helvetica-Bold"
F_LABEL = f"{PT_LABEL}p,Helvetica"
F_ROW = "14p,Helvetica-Bold"
gmt_settings = dict(f2.gmt_settings, FONT=F_LABEL, FONT_ANNOT_PRIMARY=f"{PT_ANNOT}p,Helvetica", FONT_LABEL=F_LABEL,
                    MAP_FRAME_PEN="1.0p", MAP_TICK_PEN_PRIMARY="1.0p", MAP_TICK_LENGTH_PRIMARY="3p",
                    MAP_LABEL_OFFSET="4p", MAP_ANNOT_OFFSET="3p")

# ----------------------------------------------------------------- layout (cm); every column W x H
H = 5.3                                                   # map height = profile column height
_, map_h_4cm = utils.gmt_map_size(f2.region_map, "M4c")
W = 4.0 * H / map_h_4cm                                   # map width at that height = every column's width
f2.Hm, f2.Wm, f2.proj_map, f2.s_map = H, W, f"M{W:.3f}c", H / f2.paper_Hm
f2.y_top_label = 0.1
gap_map = 0.3                                             # between the two maps
gap_mp = 1.45                                             # maps -> profiles: room for the y annotations and label
gap_pair = 0.45                                           # X panel -> Y panel
Hp = 0.5 * (H - gap_pair)
row_gap = 1.75                                            # holds the top row's colour bar and the lower letters
col_x = [0.0, W + gap_map, 2 * W + gap_map + gap_mp]
LIM_PROF = f2.lim_prof_fpup["rate"]
assert f2.lim_prof_fpup["event"] == LIM_PROF
print(f"columns {W:.2f} x {H:.2f} cm; width {col_x[2] + W:.1f} cm + row names")


def heading(fig, x, y, text, font=F_HEAD, justify="BC"):
    f2.heading(fig, x, y, text, font=font, justify=justify)


def map_small(fig, grid, cpt, letter, stations=False, places=False):
    """fig2_split.map_base at slide-figure size: same symbols and text at smaller sizes, label positions moved so they
    stay on the map and clear of the X/Y labels (ZOA1 right of its star, Fremont under its diamond, CFW1 right of
    its triangle, HRKT above its square, Tule Pond above-left and Lake Elizabeth below-left of their points)."""
    fig.basemap(region=f2.region_map, projection=f2.proj_map, frame=["lrtb"])
    fig.grdimage(grid=grid, cmap=cpt, nan_transparent=True)
    fig.plot(x=f2.prof.ft_lon.values, y=f2.prof.ft_lat.values, pen="1.1p,black")
    for line_lon, line_lat in f2.lines_ll.values():
        fig.plot(x=line_lon, y=line_lat, pen="1.6p,black")
    for line, (line_lon, line_lat) in f2.lines_ll.items():
        fig.text(x=line_lon[0], y=line_lat[0], text=line, justify="RM", offset="-0.1c/0c", font=f2.F_LINE)
        fig.text(x=line_lon[1], y=line_lat[1], text=line + "'", justify="LM", offset="0.1c/0c", font=f2.F_LINE)
    if places:
        line_h = 0.38
        map_places = [(("Alameda", "Creek"), -121.980765, 37.572280, 0.35, 0.5),    # notebook 14 cell 13 points
                      (("Lake", "Elizabeth"), -121.962053, 37.549023, -0.12, -0.1),
                      (("Tule", "Pond"), -121.975545, 37.558686, -0.35, 0.4)]       # leader offsets in cm
        for (first, second), place_lon, place_lat, leader_dx, leader_dy in map_places:
            if leader_dy > 0:
                near_line, far_line, far_dy, justify = second, first, leader_dy + line_h, "B"
            else:
                near_line, far_line, far_dy, justify = first, second, leader_dy - line_h, "T"
            justify += "L" if leader_dx >= 0 else "R"
            fig.text(x=place_lon, y=place_lat, text=near_line, justify=justify,
                     offset=f"{leader_dx:.3f}c/{leader_dy:.3f}c+v0.8p,black", font=f2.F_SMALL)
            for text, text_dy in ((near_line, leader_dy), (far_line, far_dy)):
                utils.text_backed(fig, x=place_lon, y=place_lat, text=text, justify=justify,
                                  offset=f"{leader_dx:.3f}c/{text_dy:.3f}c", font=f2.F_SMALL)
    if stations:
        aa = f2.aa
        used = aa.site_code.isin(f2.aa_labelled)
        fig.plot(x=aa.long_deg.values[used], y=aa.lat_deg.values[used], style="s0.28c", fill="black", pen="0.6p,white")
        for _, array_row in aa[used].iterrows():
            utils.text_backed(fig, x=array_row.long_deg, y=array_row.lat_deg, text=array_row.site_code,
                              justify="BC", offset="0c/0.22c", font=f2.F_SMALL)
        fig.plot(x=[f2.cfw[2]], y=[f2.cfw[1]], style="i0.36c", fill="#F0E442", pen="0.8p,black")
        utils.text_backed(fig, x=f2.cfw[2], y=f2.cfw[1], text="CFW1", justify="LM", offset="0.18c/0c", font=f2.F_SMALL,
                          no_clip=True)
        for name, (gauge_lat, gauge_lon) in f2.rain_gauges.items():
            fig.plot(x=[gauge_lon], y=[gauge_lat], style="d0.36c", fill=f2.gauge_col, pen="1.0p,black")
            utils.text_backed(fig, x=gauge_lon, y=gauge_lat, text=name, justify="TL", offset="-0.2c/-0.27c",
                              font=f2.F_SMALL)
        fig.plot(x=[f2.gnss_lon], y=[f2.gnss_lat], style="a0.27c", fill=f2.gnss_col, pen="0.5p,white")
        utils.text_backed(fig, x=f2.gnss_lon, y=f2.gnss_lat, text=f2.gnss_name, justify="LM", offset="0.24c/0c",
                          font=f2.F_SMALL)
    fig.text(position="TL", text=letter, justify="BL", offset=f"0c/{f2.y_top_label}c", font=f2.F_LETTER, no_clip=True)
    with pygmt.config(MAP_ANNOT_OFFSET="6p", FONT_ANNOT_PRIMARY=f2.F_SMALL, FONT_LABEL=f2.F_SMALL):
        fig.basemap(region=f2.region_map, projection=f2.proj_map, frame=["lrtb"], map_scale="jBL+w2k+o0.35c/0.6c")


def colour_bar(fig, cpt, lim, unit):
    """Horizontal bar centred under the two maps, unit right of the bar (current origin = map 1 bottom-left)."""
    length = 0.62 * (2 * W + gap_map)
    with pygmt.config(FONT_ANNOT_PRIMARY=f2.bar_font(length, PT_ANNOT), FONT_LABEL=f2.bar_font(length, PT_ANNOT)):
        fig.colorbar(cmap=cpt, position=f"x{W + 0.5 * gap_map:.3f}c/-0.25c+w{length:.3f}c/0.3c+jTC+h",
                     frame=[f"xa{max(1, round(lim / 2)):g}", f"y+l{unit}"])


def maps(fig, field, balance, tag, letters, unit, top_row, stations_on=(), places_on=()):
    """The row's two maps, fig2_split.two_maps's colour rule (98th percentile of |value|, up to 0.5, min 0.3)."""
    grids = {col: f2.to_grid(field[col], balance) for col in f2.cols}
    lim = 0.3
    for grid in grids.values():
        lim = max(lim, float(np.nanpercentile(np.abs(grid.values[np.isfinite(grid.values)]), 98)))
    lim = float(np.ceil(lim * 2) / 2)
    cpt = utils.write_cpt(os.path.join(f2.cpt_dir, f"fp_up_{tag}_slide.cpt"), "RdBu_r", -lim, lim)
    for k, col in enumerate(f2.cols):
        fig.shift_origin(xshift=f"{col_x[k]:.3f}c")
        map_small(fig, grids[col], cpt, letters[k], stations=letters[k] in stations_on, places=letters[k] in places_on)
        if top_row:
            heading(fig, 0.5 * W, H + 0.62, col.capitalize())
        fig.shift_origin(xshift=f"-{col_x[k]:.3f}c")
    colour_bar(fig, cpt, lim, unit)
    print(f"[{tag}] map colour limit +/- {lim:g}")


def profiles(fig, value_key, dist_key, letter, ylab, top_row):
    """X over Y, fault-parallel only (fig2_split.profile_pairs's data and medians); y label up the left axis."""
    cross_km = f2.cross_m / 1e3
    col = "fault-parallel"
    for j, line in enumerate(f2.line_names):
        x0, y0 = col_x[2], (1 - j) * (Hp + gap_pair)
        fig.shift_origin(xshift=f"{x0:.3f}c", yshift=f"{y0:.3f}c")
        profile = f2.fpup_profiles[col][line]
        sides = "W" + ("S" if (j == 1 and not top_row) else "s") + "rt"
        fig.basemap(region=[-cross_km, cross_km, -LIM_PROF, LIM_PROF], projection=f"X{W:.3f}c/{Hp:.3f}c",
                    frame=[sides, "xa1f0.2", f"ya{LIM_PROF / 2:g}f{LIM_PROF / 4:g}"])
        fig.plot(x=np.asarray(profile[dist_key]) / 1e3, y=profile[value_key], style="c0.03c", fill=f2.grey,
                 transparency=30)
        for median_x, median_values in f2.running_median(profile[dist_key], profile[value_key]):
            fig.plot(x=np.asarray(median_x) / 1e3, y=median_values, pen="1.6p," + f2.median_col)
        fig.plot(x=[0, 0], y=[-LIM_PROF, LIM_PROF], pen="0.8p,gray50")
        fig.text(position="TL", text=line, font=f2.F_LINE, offset="0.1c/-0.08c")
        fig.text(position="TR", text=line + "'", font=f2.F_LINE, offset="-0.1c/-0.08c")
        if j == 0:
            fig.text(position="TL", text=letter, justify="BL", offset=f"0c/{f2.y_top_label}c", font=f2.F_LETTER,
                     no_clip=True)
            if top_row:
                heading(fig, 0.5 * W, Hp + 0.62, "Fault-parallel")
        fig.shift_origin(xshift=f"-{x0:.3f}c", yshift=f"-{y0:.3f}c")
    fig.text(x=col_x[2] - 1.0, y=0.5 * H, text=ylab, angle=90, justify="BC", font=F_LABEL, no_clip=True,
             region=[0, 1, 0, 1], projection="X1c/1c")


def row_name(fig, text):
    """Drawn before the row's maps: a rotated text after the maps does not show (GMT state)."""
    fig.text(position="LM", text=text, angle=90, justify="BC", offset="-0.3c/0c", font=F_ROW,
             no_clip=True, region=[0, 1, 0, 1], projection=f"X{W:.3f}c/{H:.3f}c")


def main():
    fig = pygmt.Figure()
    pygmt.config(**gmt_settings)
    # bottom row first: the mean of the five SSEs (D-F), data only
    row_name(fig, "SSE displacement")
    maps(fig, f2.fpup_event, False, "event", ["D", "E"], "mm", False, places_on=("E",))
    profiles(fig, "ve", "de", "F", "Displacement (mm)", False)
    heading(fig, col_x[2] + 0.5 * W, -0.62, "Cross-fault distance (km)", font=F_LABEL, justify="TC")
    # top row: inter-event rate (A-C)
    fig.shift_origin(yshift=f"{H + row_gap:.3f}c")
    row_name(fig, "Inter-event")
    maps(fig, f2.fpup_rate, True, "rate", ["A", "B"], "mm/yr", True, stations_on=("B",))
    profiles(fig, "v", "d", "C", "Rate (mm/yr)", True)
    f2.save(fig, "fig2_rate_event")


if __name__ == "__main__":
    main()
