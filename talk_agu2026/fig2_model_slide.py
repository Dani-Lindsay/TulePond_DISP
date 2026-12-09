"""AGU 2026 talk: paper Fig 2 row I-L (3D model, residual, cross-fault step, slip at depth) for the slide
"Slip in the top few hundred metres, Mw 3.9".

Dani, 9 Dec: "update the proportions of this fig and remove some of the labels". Sized to the slide as she laid it
out (her screenshot): maps 2.9 in wide, the step and slip panels 4.6 in wide to their right, text ~11-12 pt at
100 % (the slide's map labels; the old K/L text was 14-16 pt). Removed: the "Model (fault-parallel)" title (the slide
title says it), the two-line Mw text (half hidden on the slide; the title gives Mw 3.9) and the Alameda Creek / Lake
Elizabeth bars above the step panel. Panels relettered A-D for this slide.

Data, colour maps and limits, blocks, profile lines and the slip grid are fig2_split.py's (= paper notebook 14
cells 19-23), imported from it. Run from the repo root:

    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig2_model_slide.py
"""
import os
import sys

import numpy as np
import pygmt
import xarray as xr
from scipy.interpolate import griddata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_split as f2                                   # loads the model products and asserts as fig2_split
import insar_utils as utils
import model_config as cfg
import pandas as pd

# ----------------------------------------------------------------- fonts (pt) at 100 % on the slide
PT_ANNOT, PT_LABEL = 11, 12
F_LINE = "11p,Helvetica-Bold"
F_LETTER = "12p,Helvetica-Bold"
F_HEAD = "12p,Helvetica-Bold"
F_LABEL = f"{PT_LABEL}p,Helvetica"
F_SMALL = f"{PT_ANNOT}p,Helvetica"
gmt_settings = dict(f2.gmt_settings, FONT=F_LABEL, FONT_ANNOT_PRIMARY=F_SMALL, FONT_LABEL=F_LABEL,
                    MAP_FRAME_PEN="0.9p", MAP_TICK_PEN_PRIMARY="0.9p", MAP_TICK_LENGTH_PRIMARY="3p",
                    MAP_LABEL_OFFSET="4p", MAP_ANNOT_OFFSET="3p")

# ----------------------------------------------------------------- layout (cm), from Dani's slide
Wm = 7.35                                                 # map width (2.9 in)
_, map_h_4cm = utils.gmt_map_size(f2.region_map, "M4c")
Hm = Wm * map_h_4cm / 4.0
proj_map = f"M{Wm:.3f}c"
gap_map = 0.35
x_k = 2 * Wm + gap_map + 2.3                              # step / slip panels: room for "0.5" and "Depth (km)"
Wk = 11.7                                                 # 4.6 in
gap_kl = 0.55
Hk = 3.0
Hl = Hm - Hk - gap_kl
y_top_label = 0.08
y_heading = 0.55
print(f"maps {Wm:.2f} x {Hm:.2f} cm; K/L {Wk} cm wide, K {Hk} cm, L {Hl:.2f} cm")


def heading(fig, x, y, text, font=F_HEAD, justify="BC"):
    f2.heading(fig, x, y, text, font=font, justify=justify)


def model_maps(fig, lim):
    """A (model) and B (residual) on the colour scale of the mean-event maps, as notebook 14 cell 23."""
    cpt = utils.write_cpt(os.path.join(f2.cpt_dir, "model_fp_slide.cpt"), "RdBu_r", -lim, lim)
    block_area = np.ptp(f2.model["block_lon"], axis=1) * np.ptp(f2.model["block_lat"], axis=1)
    for k, (letter, values, panel_title) in enumerate((("A", f2.model_with_plane_mm, "Model"),
                                                       ("B", f2.model["residual_mm"], "Residual"))):
        if k:
            fig.shift_origin(xshift=f"{Wm + gap_map:.3f}c")
        fig.basemap(region=f2.region_map, projection=proj_map, frame=["lrtb"])
        blocks_file = os.path.join(f2.cpt_dir, f"blocks_slide_{letter}.txt")
        with open(blocks_file, "w") as handle:
            for block in np.argsort(-block_area):
                if "keep" in f2.model.files and not bool(f2.model["keep"][block]):
                    continue
                handle.write(f"> -Z{values[block]:.4f}\n")
                for corner_lon, corner_lat in zip(f2.model["block_lon"][block], f2.model["block_lat"][block]):
                    handle.write(f"{corner_lon:.6f} {corner_lat:.6f}\n")
        fig.plot(data=blocks_file, fill="+z", cmap=cpt, close=True)
        fig.plot(x=f2.prof.ft_lon.values, y=f2.prof.ft_lat.values, pen="1.1p,black")
        for line, (line_lon, line_lat) in f2.lines_ll.items():
            fig.plot(x=line_lon, y=line_lat, pen="1.5p,black")
            fig.text(x=line_lon[0], y=line_lat[0], text=line, justify="RM", offset="-0.1c/0c", font=F_LINE)
            fig.text(x=line_lon[1], y=line_lat[1], text=line + "'", justify="LM", offset="0.1c/0c", font=F_LINE)
        fig.text(position="TL", text=letter, justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER, no_clip=True)
        heading(fig, 0.5 * Wm, Hm + y_heading, panel_title)
        with pygmt.config(MAP_ANNOT_OFFSET="5p", FONT_ANNOT_PRIMARY=F_SMALL, FONT_LABEL=F_SMALL):
            fig.basemap(region=f2.region_map, projection=proj_map, frame=["lrtb"], map_scale="jBL+w2k+o0.45c/0.7c")
    fig.shift_origin(xshift=f"-{Wm + gap_map:.3f}c")
    length = 0.62 * (2 * Wm + gap_map)
    with pygmt.config(FONT_ANNOT_PRIMARY=f2.bar_font(length, PT_ANNOT), FONT_LABEL=f2.bar_font(length, PT_LABEL)):
        fig.colorbar(cmap=cpt, position=f"x{Wm + 0.5 * gap_map:.3f}c/-0.25c+w{length:.3f}c/0.3c+jTC+h",
                     frame=[f"xa{max(1, round(lim / 2)):g}", "y+lmm"])


def depth_scan_range_km():
    """Notebook 10's fixed-depth forward-model scan, noise test 16th-84th percentile of the best depth (registry)."""
    registry = pd.read_csv(os.path.join(os.path.dirname(cfg.sensitivity_dir), "outputs", "registry.csv"), comment="#")
    value = dict(zip(registry.iloc[:, 0], registry.iloc[:, 1]))
    top_m, bottom_m = float(value["10_depth_scan_noise_p16_m"]), float(value["10_depth_scan_noise_p84_m"])
    assert (round(top_m), round(bottom_m)) == (500, 616), (top_m, bottom_m)     # the paper's 500-616 m
    return top_m / 1e3, bottom_m / 1e3


def basin_base_km():
    """SFSVM sediment / basement contact on the west side of the fault (scripts/sensitivity/basement_depth.py):
    median over the 50-500 m points west of the trace at each crossing, km along strike and depth in km."""
    table = pd.read_csv(os.path.join(cfg.sensitivity_dir, "basement_depth.csv"))
    west = table[table.side == "west"].groupby("km").basement_top_m.median()
    band = west[west.index.to_series().between(58.2, 60.2)]
    assert band.median() == 700.0, band.median()          # registry 10_basement_west_band_median_m
    return west.index.values.astype(float), west.values / 1e3


def step_and_slip(fig):
    """C: the 60-150 m cross-fault step along strike, InSAR vs 3D model; D: slip at depth (cells 21-23)."""
    km_view = [54.0, 65.0]
    k_km, k_data, k_model, finite_k = f2.k_line_km, f2.k_data_mm, f2.k_model_mm, f2.finite_k
    fig.shift_origin(xshift=f"{x_k:.3f}c", yshift=f"{Hl + gap_kl:.3f}c")
    k_view = (k_km >= km_view[0]) & (k_km <= km_view[1]) & finite_k
    highest_mm = max(np.nanmax(k_data[k_view]), np.nanmax(k_model[k_view]))
    lowest_mm = min(0.0, np.nanmin(k_data[k_view]), np.nanmin(k_model[k_view]))
    slip_top = float(np.ceil(highest_mm / 2 + 1) * 2)
    slip_bottom = float(np.floor(lowest_mm / 2) * 2)
    region_k = km_view + [slip_bottom, slip_top]
    fig.basemap(region=region_k, projection=f"X{Wk}c/{Hk}c", frame=["Wsrt", "xa2f1", f"ya{slip_top / 2:g}"])
    fig.plot(x=km_view, y=[0, 0], pen="0.7p,gray60")
    fig.plot(x=k_km[finite_k], y=k_data[finite_k], style="c0.1c", fill=f2.median_col)
    fig.plot(x=k_km, y=k_model * np.where(finite_k, 1.0, np.nan), pen="1.8p," + f2.model_col)
    legend_file = os.path.join(f2.cpt_dir, "legend_k_slide.txt")
    with open(legend_file, "w") as handle:
        handle.write("N 4.2 3.6\n")
        handle.write(f"S 0.25c c 0.13c {f2.median_col} - 0.6c InSAR (60-150 m)\n")
        handle.write(f"S 0.25c - 0.5c - 1.8p,{f2.model_col} 0.6c 3D (SFSVM)\n")
    with pygmt.config(FONT_ANNOT_PRIMARY=f"{PT_ANNOT}p"):
        fig.legend(spec=legend_file, position="jTL+o0.1c/0.05c+w7.8c", box=False)
    fig.text(position="TL", text="C", justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER, no_clip=True)
    heading(fig, 0.5 * Wk, Hk + 0.12, "Cross-fault step (mm)")
    # D
    fig.shift_origin(yshift=f"-{Hl + gap_kl:.3f}c")
    z_max = 1.0
    z_axis = np.arange(0.00625, z_max, 0.0125)
    km_axis = np.arange(km_view[0], km_view[1] + 1e-9, 0.025)
    km_mesh, z_mesh = np.meshgrid(km_axis, z_axis)
    slip_grid = griddata(np.c_[f2.model["imp_km"], f2.model["imp_depth_km"]], f2.model["slip_mm"], (km_mesh, z_mesh),
                         method="linear")
    grid_l = xr.DataArray(slip_grid, coords=dict(depth=z_axis, km=km_axis), dims=("depth", "km"))
    slip_max = float(np.nanmax(slip_grid))
    cpt_l = utils.write_cpt(os.path.join(f2.cpt_dir, "slip_slide.cpt"), "magma", 0.0, slip_max)
    region_l = km_view + [0.0, z_max]
    proj_l = f"X{Wk}c/-{Hl:.3f}c"
    frame_l = ["WSrt", "xa2f1+lDistance from Point Pinole (km)", "ya0.5f0.25+lDepth (km)"]
    fig.basemap(region=region_l, projection=proj_l, frame=frame_l)
    fig.grdimage(grid=grid_l, cmap=cpt_l, nan_transparent=True)
    # Dani, 9 Dec: light white cross-hatch over the forward-model (fixed-depth scan) noise-test depth range, and the
    # SFSVM basin base on the west side of the fault as a thick white line
    hatch_top, hatch_bottom = depth_scan_range_km()
    hatch_file = os.path.join(f2.cpt_dir, "hatch_slide.txt")
    km_per_cm = (km_view[1] - km_view[0]) / Wk
    depth_per_cm = z_max / Hl
    band_cm = (hatch_bottom - hatch_top) / depth_per_cm
    with open(hatch_file, "w") as handle:
        for direction in (1, -1):                         # two diagonal families = cross hatch, 45 deg on the page
            for x0_cm in np.arange(-band_cm, Wk + band_cm, 0.22):
                x_ends = np.array([x0_cm, x0_cm + direction * band_cm])
                handle.write(">\n")
                handle.write(f"{km_view[0] + x_ends[0] * km_per_cm:.4f} {hatch_bottom:.4f}\n")
                handle.write(f"{km_view[0] + x_ends[1] * km_per_cm:.4f} {hatch_top:.4f}\n")
    fig.plot(data=hatch_file, pen="0.5p,white@35")
    basin_km, basin_km_depth = basin_base_km()
    fig.plot(x=basin_km, y=basin_km_depth, pen="3p,white")
    fig.text(x=float(basin_km[0]) + 0.1, y=float(basin_km_depth[0]) - 0.04, text="Basin base (SFSVM)", justify="LB",
             font=f"{PT_ANNOT}p,Helvetica,white")
    # Dani, 9 Dec: basement from the Alameda Creek seismic profile, drawn only where the line crosses the fault.
    # Williams et al. 2005 (GRL, doi:10.1029/2005GL023113) p. 2: basal reflector F (top of Franciscan, west of the
    # fault) "at about 500 m depth"; a gravity profile coincident with the seismic line gives "flat-lying basement
    # ... at roughly 460 to 500 m depth, with little or no change in basement depth ... across the fault".
    seis_top_km, seis_bottom_km = 0.46, 0.50
    creek_km = f2.km_of(np.array([lat for _, lat in f2.alameda_creek_trace_lonlat]))
    creek_lo, creek_hi = float(creek_km.min()), float(creek_km.max())
    fig.plot(x=[creek_lo, creek_hi, creek_hi, creek_lo], y=[seis_top_km, seis_top_km, seis_bottom_km, seis_bottom_km],
             fill="white", pen="0.6p,black", close=True)
    fig.text(x=creek_lo - 0.12, y=0.5 * (seis_top_km + seis_bottom_km) - 0.02, text="Seismic line", justify="RM",
             font=f"{PT_ANNOT}p,Helvetica,white")
    fig.text(x=km_view[1] - 0.25, y=hatch_top - 0.03, text=f"Forward-model depth {1e3 * hatch_top:.0f}-{1e3 * hatch_bottom:.0f} m",
             justify="RB", font=f"{PT_ANNOT}p,Helvetica,white")          # right end: clear of the basin line
    fig.basemap(region=region_l, projection=proj_l, frame=["WSrt", "xa2f1", "ya0.5f0.25"])
    fig.text(position="TL", text="D", justify="BL", offset=f"0c/{y_top_label}c", font=F_LETTER, no_clip=True)
    fig.text(position="BL", text="North", justify="BL", offset="0.15c/0.15c", font=f"{PT_ANNOT}p,Helvetica,white")
    fig.text(position="BR", text="South", justify="BR", offset="-0.15c/0.15c", font=f"{PT_ANNOT}p,Helvetica,white")
    bar_l = Hl - 0.95                                     # the bar, with "Slip (mm)" above it, as tall as D
    with pygmt.config(FONT_ANNOT_PRIMARY=f2.bar_font(bar_l, PT_ANNOT)):
        fig.colorbar(cmap=cpt_l, position=f"x{Wk + 0.3:.3f}c/0c+w{bar_l:.3f}c/0.3c+jBL",
                     frame=[f"xa{max(1, round(slip_max / 3)):g}"])
    heading(fig, Wk + 0.25, bar_l + 0.12, "(mm)", font=F_LABEL, justify="BL")
    heading(fig, Wk + 0.25, bar_l + 0.55, "Slip", font=F_LABEL, justify="BL")
    fig.shift_origin(xshift=f"-{x_k:.3f}c")
    print(f"slip max {slip_max:.2f} mm")


def main():
    fig = pygmt.Figure()
    pygmt.config(**gmt_settings)
    lim = 4.5                                             # the mean-event maps' limit (fig2_split two_maps rule)
    event_lim = 0.3
    for col in f2.cols:
        grid = f2.to_grid(f2.fpup_event[col], False).values
        event_lim = max(event_lim, float(np.nanpercentile(np.abs(grid[np.isfinite(grid)]), 98)))
    assert float(np.ceil(event_lim * 2) / 2) == lim, "the mean-event colour limit changed: update lim"
    model_maps(fig, lim)
    step_and_slip(fig)
    f2.save(fig, "fig2_model_slide")


if __name__ == "__main__":
    main()
