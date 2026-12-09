"""AGU 2026 talk: one clean figure for the Conclusions slide (Dani, 9 Dec: "can you give me a clean combo figure for the
final slide"; her slide had three pasted crops headed When? / Where? / How big?).

    When?    the Tule Pond peak-zone stack with the joint model (fig1_split: paper Fig 1E data and legend text)
    Where?   the mean of the five SSEs, fault-parallel (fig2_split: paper Fig 2E data and colour rule, limit 4.5 mm)
    How big? right-lateral slip on the fault in the 3D (SFSVM) model, with the forward-model depth hatch and the
             Williams et al. 2005 basement box (as fig2_model_slide panel D)

Sized for the right half of the slide above the decorative blocks: about 5.6 x 4.6 in, insert at 100 %. Text 11-12 pt
(as fig2_model_slide), headings 14 pt bold. Cleaned against the pasted crops: no panel letters, no profile lines or
X/Y labels on the map, one colour bar per field, horizontal headings only.

Data are imported from fig1_split and fig2_split (no recomputation). Run from the repo root:
    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig_conclusions.py
"""
import os
import sys

import numpy as np
import pygmt
import xarray as xr
from scipy.interpolate import griddata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig1_split as f1                                   # the stack (fig1_inputs.npz)
import fig2_split as f2                                   # the event field and the 3D model
import fig2_model_slide as ms                             # depth_scan_range_km (registry 500-616 m)
import insar_utils as utils

PT_ANNOT, PT_LABEL = 11, 12
F_HEAD = "14p,Helvetica-Bold"
F_SMALL = f"{PT_ANNOT}p,Helvetica"
gmt_settings = dict(f2.gmt_settings, FONT=f"{PT_LABEL}p,Helvetica", FONT_ANNOT_PRIMARY=F_SMALL,
                    FONT_LABEL=f"{PT_LABEL}p,Helvetica", MAP_FRAME_PEN="0.9p", MAP_TICK_PEN_PRIMARY="0.9p",
                    MAP_TICK_LENGTH_PRIMARY="3p", MAP_LABEL_OFFSET="4p", MAP_ANNOT_OFFSET="3p")

# ----------------------------------------------------------------- layout (cm), origin = bottom-left of How big?
W_SLIP, H_SLIP = 10.6, 3.9
H_TOP = 4.3                                               # stack and map height
_, map_h_4cm = utils.gmt_map_size(f2.region_map, "M4c")
W_MAP = 4.0 * H_TOP / map_h_4cm
GAP_SM = 0.45                                             # stack -> map
W_STACK = W_SLIP - GAP_SM - W_MAP                         # right edges of map and slip panel line up
Y_TOP = H_SLIP + 1.85                             # room for the stack year ticks and the How big? heading
EVENT_LIM = 4.5                                           # fig2_split two_maps rule for the mean event (asserted)
print(f"stack {W_STACK:.2f} x {H_TOP} cm, map {W_MAP:.2f} x {H_TOP} cm, slip {W_SLIP} x {H_SLIP} cm")


def heading(fig, x, y, text):
    f2.heading(fig, x, y, text, font=F_HEAD, justify="BC")


def when(fig):
    """The Tule Pond stack: InSAR mean +/- 1 sd, inter-event model (green), events (orange)."""
    stack = f1.band_main_stack
    ok = np.isfinite(stack["mean"])
    region = [f1.t0, f1.t1, -3, float(np.nanmax(stack["mean"] + stack["std"])) * 1.35]       # headroom for the key
    proj = f"X{W_STACK:.3f}c/{H_TOP}c"
    fig.basemap(region=region, projection=proj, frame=["WStr", "xa2f1", "ya20f10+lSlip (mm)"])
    fig.plot(x=np.r_[f1.dates[ok], f1.dates[ok][::-1]],
             y=np.r_[(stack["mean"] + stack["std"])[ok], (stack["mean"] - stack["std"])[ok][::-1]], fill="gray@55", close=True)
    for step_epoch in f1.step_epochs_tulepond:
        fig.plot(x=[step_epoch, step_epoch], y=region[2:], pen="0.7p," + f1.orange + "@60")
    fig.plot(x=f1.dates[ok], y=stack["mean"][ok], pen="1.2p,black")
    fig.plot(x=f1.dates, y=np.where(f1.is_event_epoch, np.nan, f1.model_full), pen="1.8p," + f1.green)
    fig.plot(x=f1.dates, y=np.where(f1.event_epochs_wide, f1.model_full, np.nan), pen="1.8p," + f1.orange)
    fig.basemap(region=region, projection=proj, frame=["WStr", "xa2f1", "ya20f10"])
    spec = f1.write_spec(os.path.join(f2.cpt_dir, "conclusions_stack_leg.txt"), [
        f"S 0.3c - 0.5c - 1.2p,black 0.65c InSAR stack (n = {f1.stack_n_label})",
        f"S 0.3c - 0.5c - 1.8p,{f1.green} 0.65c Inter-event {stack['secular']:.1f} mm/yr",
        f"S 0.3c - 0.5c - 1.8p,{f1.orange} 0.65c {f1.step_epochs_tulepond.size} events (sum {np.sum(stack['steps']):.0f} mm)"])
    with pygmt.config(FONT_ANNOT_PRIMARY=f"{PT_ANNOT - 1}p,Helvetica"):
        fig.legend(spec=spec, position="jTL+o0.1c/0.08c", box=False)
    heading(fig, 0.5 * W_STACK, H_TOP + 0.25, "When?")


def where(fig):
    """The mean SSE, fault-parallel, on fig2_split's map frame; fault trace and CFW1, no profile lines."""
    grids = {col: f2.to_grid(f2.fpup_event[col], False) for col in f2.cols}
    lim = 0.3
    for grid in grids.values():
        lim = max(lim, float(np.nanpercentile(np.abs(grid.values[np.isfinite(grid.values)]), 98)))
    assert float(np.ceil(lim * 2) / 2) == EVENT_LIM, "the mean-event colour limit changed: update EVENT_LIM"
    cpt = utils.write_cpt(os.path.join(f2.cpt_dir, "conclusions_event.cpt"), "RdBu_r", -EVENT_LIM, EVENT_LIM)
    proj = f"M{W_MAP:.3f}c"
    fig.basemap(region=f2.region_map, projection=proj, frame=["lrtb"])
    fig.grdimage(grid=grids["fault-parallel"], cmap=cpt, nan_transparent=True)
    fig.plot(x=f2.prof.ft_lon.values, y=f2.prof.ft_lat.values, pen="1.0p,black")
    fig.plot(x=[f2.cfw[2]], y=[f2.cfw[1]], style="i0.3c", fill="#F0E442", pen="0.6p,black")
    utils.text_backed(fig, x=f2.cfw[2], y=f2.cfw[1], text="CFW1", justify="LM", offset="0.16c/0c", font=F_SMALL)
    with pygmt.config(MAP_ANNOT_OFFSET="4p", FONT_ANNOT_PRIMARY=F_SMALL, FONT_LABEL=F_SMALL):
        fig.basemap(region=f2.region_map, projection=proj, frame=["lrtb"], map_scale="jBL+w2k+o0.3c/0.5c")
    heading(fig, 0.5 * W_MAP, H_TOP + 0.25, "Where?")
    bar_len = H_TOP - 1.0
    with pygmt.config(FONT_ANNOT_PRIMARY=f2.bar_font(bar_len, PT_ANNOT)):
        fig.colorbar(cmap=cpt, position=f"x{W_MAP + 0.3:.3f}c/0c+w{bar_len:.3f}c/0.3c+jBL",
                     frame=[f"xa{round(EVENT_LIM / 2):g}"])
    f2.heading(fig, W_MAP + 0.25, bar_len + 0.12, "(mm)", font=f"{PT_LABEL}p,Helvetica", justify="BL")
    f2.heading(fig, W_MAP + 0.25, bar_len + 0.55, "SSE", font=f"{PT_LABEL}p,Helvetica", justify="BL")


def how_big(fig):
    """Slip on the fault in the 3D model, km 54-65 to 1 km depth (fig2_model_slide panel D)."""
    km_view = [54.0, 65.0]
    z_max = 1.0
    z_axis = np.arange(0.00625, z_max, 0.0125)
    km_axis = np.arange(km_view[0], km_view[1] + 1e-9, 0.025)
    km_mesh, z_mesh = np.meshgrid(km_axis, z_axis)
    slip_grid = griddata(np.c_[f2.model["imp_km"], f2.model["imp_depth_km"]], f2.model["slip_mm"], (km_mesh, z_mesh),
                         method="linear")
    grid = xr.DataArray(slip_grid, coords=dict(depth=z_axis, km=km_axis), dims=("depth", "km"))
    slip_max = float(np.nanmax(slip_grid))
    cpt = utils.write_cpt(os.path.join(f2.cpt_dir, "conclusions_slip.cpt"), "magma", 0.0, slip_max)
    region = km_view + [0.0, z_max]
    proj = f"X{W_SLIP}c/-{H_SLIP}c"
    fig.basemap(region=region, projection=proj, frame=["WSrt", "xa2f1+lDistance from Point Pinole (km)",
                                                        "ya0.5f0.25+lDepth (km)"])
    fig.grdimage(grid=grid, cmap=cpt, nan_transparent=True)
    hatch_top, hatch_bottom = ms.depth_scan_range_km()
    km_per_cm = (km_view[1] - km_view[0]) / W_SLIP
    band_cm = (hatch_bottom - hatch_top) / (z_max / H_SLIP)
    hatch_file = os.path.join(f2.cpt_dir, "conclusions_hatch.txt")
    with open(hatch_file, "w") as handle:
        for direction in (1, -1):
            for x0_cm in np.arange(-band_cm, W_SLIP + band_cm, 0.22):
                x_ends = np.array([x0_cm, x0_cm + direction * band_cm])
                handle.write(">\n")
                handle.write(f"{km_view[0] + x_ends[0] * km_per_cm:.4f} {hatch_bottom:.4f}\n")
                handle.write(f"{km_view[0] + x_ends[1] * km_per_cm:.4f} {hatch_top:.4f}\n")
    fig.plot(data=hatch_file, pen="0.5p,white@35")
    seis_top_km, seis_bottom_km = 0.46, 0.50              # Williams et al. 2005 basement at Alameda Creek
    creek_km = f2.km_of(np.array([lat for _, lat in f2.alameda_creek_trace_lonlat]))
    creek_lo, creek_hi = float(creek_km.min()), float(creek_km.max())
    fig.plot(x=[creek_lo, creek_hi, creek_hi, creek_lo], y=[seis_top_km, seis_top_km, seis_bottom_km, seis_bottom_km],
             fill="white", pen="0.6p,black", close=True)
    fig.text(x=creek_hi, y=seis_top_km - 0.03, text="Williams et al. 2005", justify="RB", font=f"{PT_ANNOT}p,Helvetica,white")
    fig.text(x=km_view[1] - 0.25, y=hatch_bottom + 0.03, text=f"Forward-model depth {1e3 * hatch_top:.0f}-{1e3 * hatch_bottom:.0f} m",
             justify="RT", font=f"{PT_ANNOT}p,Helvetica,white")
    fig.text(position="BL", text="North", justify="BL", offset="0.15c/0.15c", font=f"{PT_ANNOT}p,Helvetica,white")
    fig.text(position="BR", text="South", justify="BR", offset="-0.15c/0.15c", font=f"{PT_ANNOT}p,Helvetica,white")
    fig.basemap(region=region, projection=proj, frame=["WSrt", "xa2f1", "ya0.5f0.25"])
    heading(fig, 0.5 * W_SLIP, H_SLIP + 0.25, "How big?")
    bar_len = H_SLIP - 1.0
    with pygmt.config(FONT_ANNOT_PRIMARY=f2.bar_font(bar_len, PT_ANNOT)):
        fig.colorbar(cmap=cpt, position=f"x{W_SLIP + 0.3:.3f}c/0c+w{bar_len:.3f}c/0.3c+jBL",
                     frame=[f"xa{max(1, round(slip_max / 3)):g}"])
    f2.heading(fig, W_SLIP + 0.25, bar_len + 0.12, "(mm)", font=f"{PT_LABEL}p,Helvetica", justify="BL")
    f2.heading(fig, W_SLIP + 0.25, bar_len + 0.55, "Slip", font=f"{PT_LABEL}p,Helvetica", justify="BL")


def main():
    fig = pygmt.Figure()
    pygmt.config(**gmt_settings)
    how_big(fig)
    fig.shift_origin(yshift=f"{Y_TOP:.3f}c")
    when(fig)
    fig.shift_origin(xshift=f"{W_STACK + GAP_SM:.3f}c")
    where(fig)
    f2.save(fig, "conclusions_combo")


if __name__ == "__main__":
    main()
