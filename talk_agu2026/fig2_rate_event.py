"""AGU 2026 talk: paper Fig 2 rows A-H (inter-event rate and mean SSE) as one slide figure, 2 rows x 4 equal columns.

Dani, 9 Dec: "remake this with the 'interevent' and 'SSE disp' labels on the y-axis. make all 4 columns the same size".
Rows: inter-event rate (A-D) and the mean of the five SSEs (E-H), no model lines. Columns: fault-parallel map,
vertical map, fault-parallel profiles (X-X' over Y-Y'), vertical profiles; every column the same width and height.
Row names run up the left side; the profile y labels run up the profile axis; one colour bar per row under its maps.

Data, colour maps, colour-limit rule, profile lines, site symbols and running medians are fig2_split.py's (= paper
notebook 14), imported from it; only the layout changes. Run from the repo root:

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

# ----------------------------------------------------------------- layout (cm); every column W x H
H = 5.2                                                   # map height = profile column height
_, map_h_4cm = utils.gmt_map_size(f2.region_map, "M4c")
W = 4.0 * H / map_h_4cm                                   # map width at that height = every column's width
f2.Hm, f2.Wm, f2.proj_map, f2.s_map = H, W, f"M{W:.3f}c", H / f2.paper_Hm   # map_base draws at this size
gap_map = 0.35                                            # between the two maps
gap_prof = 0.6                                            # between the two profile columns (the 2 and -2 ticks)
gap_mp = 2.0                                              # maps -> profiles: room for the y annotations and label
gap_pair = 0.65                                           # X panel -> Y panel
Hp = 0.5 * (H - gap_pair)
row_gap = 2.3                                             # holds the top row's colour bar and the lower letters
col_x = [0.0, W + gap_map, 2 * W + gap_map + gap_mp, 3 * W + gap_map + gap_mp + gap_prof]
LIM_PROF = f2.lim_prof_fpup["rate"]
assert f2.lim_prof_fpup["event"] == LIM_PROF
print(f"columns {W:.2f} x {H:.2f} cm; width {col_x[3] + W:.1f} cm + labels")


def map_small(fig, grid, cpt, letter, stations=False, places=False):
    """fig2_split.map_base at this smaller map size: same symbols and text, label positions moved so they stay on
    the map and clear of the X/Y labels (ZOA1 right of its star, Fremont under its diamond, CFW1 right of its triangle, HRKT above its square, Tule Pond above-left and
    Lake Elizabeth below-left of their points)."""
    fig.basemap(region=f2.region_map, projection=f2.proj_map, frame=["lrtb"])
    fig.grdimage(grid=grid, cmap=cpt, nan_transparent=True)
    fig.plot(x=f2.prof.ft_lon.values, y=f2.prof.ft_lat.values, pen="1.4p,black")
    for line_lon, line_lat in f2.lines_ll.values():
        fig.plot(x=line_lon, y=line_lat, pen="2.0p,black")
    f2.profile_line_labels(fig)
    if places:
        line_h = 0.5
        map_places = [(("Alameda", "Creek"), -121.980765, 37.572280, 0.39, 0.59),   # notebook 14 cell 13 points
                      (("Lake", "Elizabeth"), -121.962053, 37.549023, -0.15, -0.12),
                      (("Tule", "Pond"), -121.975545, 37.558686, -0.45, 0.5)]       # leader offsets in cm
        for (first, second), place_lon, place_lat, leader_dx, leader_dy in map_places:
            if leader_dy > 0:
                near_line, far_line, far_dy, justify = second, first, leader_dy + line_h, "B"
            else:
                near_line, far_line, far_dy, justify = first, second, leader_dy - line_h, "T"
            justify += "L" if leader_dx >= 0 else "R"
            fig.text(x=place_lon, y=place_lat, text=near_line, justify=justify,
                     offset=f"{leader_dx:.3f}c/{leader_dy:.3f}c+v1.0p,black", font=f2.F_SMALL)
            for text, text_dy in ((near_line, leader_dy), (far_line, far_dy)):
                utils.text_backed(fig, x=place_lon, y=place_lat, text=text, justify=justify,
                                  offset=f"{leader_dx:.3f}c/{text_dy:.3f}c", font=f2.F_SMALL)
    if stations:
        aa = f2.aa
        used = aa.site_code.isin(f2.aa_labelled)
        fig.plot(x=aa.long_deg.values[used], y=aa.lat_deg.values[used], style="s0.36c", fill="black", pen="0.8p,white")
        for _, array_row in aa[used].iterrows():
            utils.text_backed(fig, x=array_row.long_deg, y=array_row.lat_deg, text=array_row.site_code,
                              justify="BC", offset="0c/0.3c", font=f2.F_SMALL)
        fig.plot(x=[f2.cfw[2]], y=[f2.cfw[1]], style="i0.45c", fill="#F0E442", pen="1.0p,black")
        utils.text_backed(fig, x=f2.cfw[2], y=f2.cfw[1], text="CFW1", justify="LM", offset="0.22c/0c", font=f2.F_SMALL,
                          no_clip=True)                 # may reach just past the map edge
        for name, (gauge_lat, gauge_lon) in f2.rain_gauges.items():
            fig.plot(x=[gauge_lon], y=[gauge_lat], style="d0.45c", fill=f2.gauge_col, pen="1.2p,black")
            utils.text_backed(fig, x=gauge_lon, y=gauge_lat, text=name, justify="TL", offset="-0.25c/-0.36c", font=f2.F_SMALL)
        fig.plot(x=[f2.gnss_lon], y=[f2.gnss_lat], style="a0.34c", fill=f2.gnss_col, pen="0.6p,white")
        utils.text_backed(fig, x=f2.gnss_lon, y=f2.gnss_lat, text=f2.gnss_name, justify="LM", offset="0.3c/0c",
                          font=f2.F_SMALL)
    fig.text(position="TL", text=letter, justify="BL", offset=f"0c/{f2.y_top_label}c", font=f2.F_LETTER, no_clip=True)
    with pygmt.config(MAP_ANNOT_OFFSET="9p"):         # scale bar lower than fig2_split's (room for the site labels)
        fig.basemap(region=f2.region_map, projection=f2.proj_map, frame=["lrtb"], map_scale="jBL+w2k+o0.45c/0.75c")


def colour_bar(fig, cpt, lim, unit):
    """Horizontal bar centred under the two maps, unit right of the bar (current origin = map 1 bottom-left)."""
    length = 0.62 * (2 * W + gap_map)
    with pygmt.config(FONT_ANNOT_PRIMARY=f2.bar_font(length, 14), FONT_LABEL=f2.bar_font(length, 14)):
        fig.colorbar(cmap=cpt, position=f"x{W + 0.5 * gap_map:.3f}c/-0.35c+w{length:.3f}c/{f2.cb_h}c+jTC+h",
                     frame=[f"xa{max(1, round(lim / 2)):g}", f"y+l{unit}"])


def maps(fig, field, balance, tag, letters, unit, top_row, stations_on=(), places_on=()):
    """The row's two maps, fig2_split.two_maps's colour rule (98th percentile of |value|, up to 0.5, min 0.3)."""
    grids = {col: f2.to_grid(field[col], balance) for col in f2.cols}
    lim = 0.3
    for grid in grids.values():
        lim = max(lim, float(np.nanpercentile(np.abs(grid.values[np.isfinite(grid.values)]), 98)))
    lim = float(np.ceil(lim * 2) / 2)
    cpt = utils.write_cpt(os.path.join(f2.cpt_dir, f"fp_up_{tag}_4col.cpt"), "RdBu_r", -lim, lim)
    for k, col in enumerate(f2.cols):
        fig.shift_origin(xshift=f"{col_x[k]:.3f}c")
        map_small(fig, grids[col], cpt, letters[k], stations=letters[k] in stations_on, places=letters[k] in places_on)
        if top_row:
            f2.heading(fig, 0.5 * W, H + 0.95, col.capitalize())
        fig.shift_origin(xshift=f"-{col_x[k]:.3f}c")
    colour_bar(fig, cpt, lim, unit)
    print(f"[{tag}] map colour limit +/- {lim:g}")


def profiles(fig, value_key, dist_key, letters, ylab, top_row):
    """X over Y in each profile column, fig2_split.profile_pairs's data and medians; y label up the left axis."""
    cross_km = f2.cross_m / 1e3
    for k, col in enumerate(f2.cols):
        for j, line in enumerate(f2.line_names):
            x0, y0 = col_x[2 + k], (1 - j) * (Hp + gap_pair)
            fig.shift_origin(xshift=f"{x0:.3f}c", yshift=f"{y0:.3f}c")
            profile = f2.fpup_profiles[col][line]
            sides = ("W" if k == 0 else "w") + ("S" if (j == 1 and not top_row) else "s") + "rt"
            fig.basemap(region=[-cross_km, cross_km, -LIM_PROF, LIM_PROF], projection=f"X{W:.3f}c/{Hp:.3f}c",
                        frame=[sides, "xa1f0.2", f"ya{LIM_PROF:g}f{LIM_PROF / 2:g}"])
            fig.plot(x=np.asarray(profile[dist_key]) / 1e3, y=profile[value_key], style="c0.04c", fill=f2.grey,
                     transparency=30)
            for median_x, median_values in f2.running_median(profile[dist_key], profile[value_key]):
                fig.plot(x=np.asarray(median_x) / 1e3, y=median_values, pen="2.0p," + f2.median_col)
            fig.plot(x=[0, 0], y=[-LIM_PROF, LIM_PROF], pen="1.0p,gray50")
            fig.text(position="TL", text=line, font=f2.F_LINE, offset="0.12c/-0.1c")
            fig.text(position="TR", text=line + "'", font=f2.F_LINE, offset="-0.12c/-0.1c")
            if j == 0:
                fig.text(position="TL", text=letters[k], justify="BL", offset=f"0c/{f2.y_top_label}c",
                         font=f2.F_LETTER, no_clip=True)
                if top_row:
                    f2.heading(fig, 0.5 * W, Hp + 0.95, col.capitalize())
            fig.shift_origin(xshift=f"-{x0:.3f}c", yshift=f"-{y0:.3f}c")
    fig.text(x=col_x[2] - 1.35, y=0.5 * H, text=ylab, angle=90, justify="BC", font=f2.F_LABEL, no_clip=True,
             region=[0, 1, 0, 1], projection="X1c/1c")


def row_name(fig, text):
    fig.text(position="LM", text=text, angle=90, justify="BC", offset="-0.45c/0c", font="17p,Helvetica-Bold",
             no_clip=True, region=[0, 1, 0, 1], projection=f"X{W:.3f}c/{H:.3f}c")


def main():
    fig = pygmt.Figure()
    pygmt.config(**f2.gmt_settings)
    # bottom row first: the mean of the five SSEs (E-H), data only
    row_name(fig, "SSE displacement")       # drawn first: a rotated text after the maps does not show (GMT state)
    maps(fig, f2.fpup_event, False, "event", ["E", "F"], "mm", False, places_on=("F",))
    profiles(fig, "ve", "de", ["G", "H"], "Displacement (mm)", False)
    f2.heading(fig, col_x[2] + W + 0.5 * gap_prof, -0.85, "Cross-fault distance (km)", font=f2.F_LABEL, justify="TC")
    # top row: inter-event rate (A-D)
    fig.shift_origin(yshift=f"{H + row_gap:.3f}c")
    row_name(fig, "Inter-event")
    maps(fig, f2.fpup_rate, True, "rate", ["A", "B"], "mm/yr", True, stations_on=("B",))
    profiles(fig, "v", "d", ["C", "D"], "Rate (mm/yr)", True)
    f2.save(fig, "fig2_rate_event")


if __name__ == "__main__":
    main()
