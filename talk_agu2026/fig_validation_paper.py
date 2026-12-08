"""Talk figure: the paper's creepmeter validation figure (notebook 05, cell 26) without its profile column (AGU 2026).

Drawn with notebook 05's own code, fonts and sizes: the map (utils.fault_map_panel), the cumulative creep column and
the detrended creep column, five rows north to south. Changes for the slide (Dani, 8 Dec):
  - the cross-fault profile column (paper B-F) is left out, and the two remaining columns share its width;
  - panels relettered A (map), B-F (cumulative), G-K (detrended);
  - the SSE bracket on the map keeps its place but loses its "SSE extent" text (fault_map_panel sse_label=False);
  - one key (creepmeter, InSAR, InSAR detection) under the two data columns instead of inside panels I and K.
The series and rates come from fig_validation.load_inputs, which asserts they equal notebook 05's saved values.

Reads the working data root only (TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP); never FROZEN_*.
Run (repo root):
    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig_validation_paper.py
"""
import os
import sys
import tempfile

import numpy as np
import pygmt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import insar_utils as utils
import fig_validation as fv
from TulePond_filepaths import creepmeters
from talk_style import out_path

# ----------------------------------------------------------------- notebook 05 cell 4 layout, unchanged
fp_clim = fv.fp_clim
fig_width_cm = 18.1
row_height_cm = 2.1
gap_row_cm = 0.35
map_axis_cm = 0.9
gap_map_cm = 0.9
gap_col_cm = 0.6
annot_offset_cm = 0.1
legend_clearance_cm = 0.02
legend_baseline_cm = 0.04
legend_offset_cm = annot_offset_cm - legend_clearance_cm - legend_baseline_cm
cm_blue = "#0072B2"
insar_grey = "gray55"
onset_orange = "#E69F00"


def runs(mask):
    """Index pairs of the contiguous True runs of a boolean mask (notebook 05 cell 26)."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return list(zip(edges[::2], edges[1::2]))


def main():
    data_root = os.environ.get("TULEPOND_DATA_DIR", "")
    assert data_root and "FROZEN_" not in data_root, "set TULEPOND_DATA_DIR to the working data root ~/work/proj_TulePond_DISP"
    d = fv.load_inputs()
    t0, t1 = d["t0"], d["t1"]
    n_rows = len(creepmeters)
    map_h_cm = n_rows * row_height_cm + (n_rows - 1) * gap_row_cm
    letters_cumulative, letters_detrended = "BCDEF", "GHIJK"
    column_titles = ("Cumulative creep (mm)", "Detrended creep (mm)")
    onset_pen = f"0.9p,{onset_orange},6_3:0p"

    with tempfile.TemporaryDirectory() as tmp:
        cpt_vel = utils.write_cpt(os.path.join(tmp, "fp_rdbu.cpt"), "RdBu_r", -fp_clim, fp_clim)
        legend_file = os.path.join(tmp, "event_lines_legend.txt")
        with open(legend_file, "w") as spec:
            spec.write("N 3\n")                                 # one row: creepmeter, InSAR, detection
            spec.write(f"S 0.3c - 0.5c - 1.0p,{cm_blue} 0.65c Creepmeter\n")
            spec.write(f"S 0.3c - 0.5c - 1.1p,{insar_grey} 0.65c InSAR (dots: detrended)\n")
            spec.write(f"S 0.3c - 0.5c - {onset_pen} 0.65c InSAR detection\n")
        fig = pygmt.Figure()
        pygmt.config(FONT="8p,Helvetica", FONT_ANNOT_PRIMARY="7p,Helvetica", FONT_LABEL="7p,Helvetica", MAP_FRAME_TYPE="plain",
                     MAP_FRAME_PEN="0.6p", MAP_TICK_LENGTH_PRIMARY="2p", MAP_LABEL_OFFSET="4p", MAP_ANNOT_OFFSET="3p")

        map_w_cm = utils.fault_map_panel(fig, d["frame"], d["grid"], cpt_vel, map_h_cm, d["trace_lon"], d["trace_lat"],
                                         creepmeters, d["sse"], letter="A", title="Hayward Fault", sse_label=False,
                                         colorbar_frame="xa2f1+lFault-parallel velocity (mm/yr)")
        panel_w_cm = (fig_width_cm - map_axis_cm - map_w_cm - gap_map_cm - gap_col_cm) / 2.0   # two columns share the width
        fig.shift_origin(xshift=f"{map_w_cm + gap_map_cm}c", yshift=f"{map_h_cm - row_height_cm}c")
        for i, (code, lat, lon, name) in enumerate(creepmeters):
            cm_dates, cm_slip = d["cm_data"][code]
            cm_rate, cr_rate = d["rates"][code]
            last_row = i == n_rows - 1
            events_in_row = d["row_events"].get(code)
            frame_sides = "WSrt" if last_row else "Wsrt"
            time_x_frame = "xa2f1+lYear" if last_row else "xa2f1"

            # cumulative creep (paper G-K)
            stack_dates, stack_mean, stack_std, _, _ = d["insar_stacks"][code]
            stack_finite = np.isfinite(stack_mean)
            cm_at_stack = np.interp(stack_dates[stack_finite], cm_dates, cm_slip)
            stack_display = stack_mean + float(np.mean(cm_at_stack - stack_mean[stack_finite]))
            ymax = 1.05 * max(float(np.nanmax(cm_slip)), float(np.nanmax(stack_display + stack_std)))
            region = [t0, t1, -2.0, ymax]
            tick = 20 if ymax > 45 else 10
            frame = [frame_sides, time_x_frame, f"ya{tick}f{tick / 2:g}"]
            fig.basemap(region=region, projection=f"X{panel_w_cm}c/{row_height_cm}c", frame=frame)
            if events_in_row is not None:
                for _, event in events_in_row.iterrows():
                    fig.plot(x=[event["onset_lo"], event["onset_lo"]], y=region[2:], pen=onset_pen)
            for a, b in runs(stack_finite):
                if b - a >= 2:
                    rd = stack_dates[a:b]
                    up, lo = (stack_display + stack_std)[a:b], (stack_display - stack_std)[a:b]
                    fig.plot(x=np.r_[rd, rd[::-1]], y=np.r_[up, lo[::-1]], fill="gray@70", close=True)
            fig.plot(x=[t0 - 10, t0 - 9], y=[0, 0], pen=f"1.0p,{cm_blue}", label=f"Creepmeter {cm_rate:.1f} mm/yr")
            for k, (a, b) in enumerate(runs(stack_finite)):
                fig.plot(x=stack_dates[a:b], y=stack_display[a:b], pen=f"1.1p,{insar_grey}",
                         label=f"InSAR {cr_rate:.1f} mm/yr" if k == 0 else None)
            fig.plot(x=cm_dates, y=cm_slip, pen=f"1.0p,{cm_blue}")
            with pygmt.config(FONT_ANNOT_PRIMARY="6.5p"):
                fig.legend(position=f"JBR+jBR+o0.05c/{legend_offset_cm:g}c+w2.6c+l1.0", box="+gwhite@30+p0p,white@100", S="0.25c",
                           C=f"4p/{legend_clearance_cm:g}c")
            fig.text(position="TL", text=f"@%Helvetica-Bold%{letters_cumulative[i]}@%% @:7p:{code}@::", offset="0.1c/-0.1c",
                     font="9p,Helvetica", fill="white", clearance="0.04c")
            if i == 0:
                fig.text(position="TC", text=column_titles[0], justify="BC", offset="0c/0.15c", font="8p,Helvetica-Bold", no_clip=True)
            fig.basemap(region=region, projection=f"X{panel_w_cm}c/{row_height_cm}c", frame=frame)

            # detrended creep (paper L-P)
            fig.shift_origin(xshift=f"{panel_w_cm + gap_col_cm}c")
            region = [t0, t1, -fp_clim * 1.5, fp_clim * 1.5]
            frame = [frame_sides, time_x_frame, "ya5f1"]
            fig.basemap(region=region, projection=f"X{panel_w_cm}c/{row_height_cm}c", frame=frame)
            fig.plot(x=[t0, t1], y=[0, 0], pen="0.6p,gray70")
            if events_in_row is not None:
                for _, event in events_in_row.iterrows():
                    fig.plot(x=[event["onset_lo"], event["onset_lo"]], y=region[2:], pen=onset_pen)
            stack_detrended = utils.detrend(stack_dates, stack_mean)
            ok = np.isfinite(stack_detrended)
            fig.plot(x=stack_dates[ok], y=stack_detrended[ok], style="c0.04c", fill=insar_grey)
            fig.plot(x=cm_dates, y=utils.detrend(cm_dates, cm_slip), pen=f"0.8p,{cm_blue}")
            if last_row:                                   # the key, once, centred under the two data columns
                key_w = 2 * panel_w_cm + gap_col_cm
                with pygmt.config(FONT_ANNOT_PRIMARY="7p"):
                    fig.legend(spec=legend_file, position=f"JBR+jTR+o0c/0.75c+w{key_w:.2f}c")
            fig.text(position="TL", text=f"@%Helvetica-Bold%{letters_detrended[i]}@%% @:7p:{code}@::", offset="0.1c/-0.1c",
                     font="9p,Helvetica", fill="white", clearance="0.04c")
            if i == 0:
                fig.text(position="TC", text=column_titles[1], justify="BC", offset="0c/0.15c", font="8p,Helvetica-Bold", no_clip=True)
            fig.basemap(region=region, projection=f"X{panel_w_cm}c/{row_height_cm}c", frame=frame)
            if not last_row:
                fig.shift_origin(xshift=f"-{panel_w_cm + gap_col_cm}c", yshift=f"-{row_height_cm + gap_row_cm}c")

        for ext in ("png", "pdf"):
            fig.savefig(out_path(f"val_paper_style.{ext}"), dpi=600, transparent=False, crop="+gwhite", anti_alias=True, show=False)
    print("written:", out_path("val_paper_style.png"))


if __name__ == "__main__":
    main()
