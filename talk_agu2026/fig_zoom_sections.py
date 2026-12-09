"""Talk figure: Fig 1B/E-style zooms of the two sections with InSAR-detected events, Tule Pond above Oakland (AGU 2026).

Dani, 9 Dec: for the "Five slow slip events" slide, beside the whole-fault fault-parallel Hovmoller (hov_fp_slot,
panel A): one row per section, the slip above the inter-event rate (as paper Fig 1B) and the stack with its joint
model (as Fig 1E).
  Tule Pond (B, C): exactly paper Fig 1B/E (notebook 04's fig1_inputs.npz): window 48.4-68.4 km, 90 % band stack
      (dashed lines), five steps. The Hovmoller is recomputed here with notebook 04's code and asserted equal to
      fig1_inputs' grid, which checks the code used for Oakland.
  Oakland (D, E): the same recipe on notebook 04's positive-control section COZ1 (TulePond_filepaths segments, centre
      lat 37.75): a 20 km window centred on the section centre (Tule Pond's window is also 20 km), the slip above each
      crossing's inter-event rate with the three COZ1 onset windows left out of the fit (04 cell 18 with COZ1's
      windows), colour limit by 04's rule (99.5th percentile, floor -0.2 x), and the stack 04 detected the COZ1
      events on (crossings within +/-2 km of the section centre, dashed lines), with the joint model at the three
      COZ1 step epochs; its step amplitudes are asserted equal to creep_events.csv.
Earthquakes: NCEDC DD within 2 km of the trace (as the talk Fig 1); repeaters: Taira GEN3 + Waldhauser (04 cell 28),
asserted equal to fig1_inputs in the Tule Pond window. Reads the working data root only; never FROZEN_*.
Run (repo root):
    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig_zoom_sections.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import pygmt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fig1_split as f1                      # Fig 1 inputs, catalogue, colours, legend/colour-bar helpers (no drawing on import)
import creep_profiles as cp
import insar_utils as utils
from TulePond_filepaths import common_paths, paths_out, segments

out03, out04 = paths_out["03_creep_timeseries"], paths_out["04_event_detection"]
assert "FROZEN_" not in out03 and "FROZEN_" not in out04

# ----------------------------------------------------------------- notebook 04 cell 6: fp_ts, rows south -> north
fp_ts = cp.read_creep_ts(os.path.join(out03, "fp_ts.csv")).sort_index()
lats = fp_ts.index.values
dates = fp_ts.columns.values.astype(float)
fp_matrix = fp_ts.values
t0, t1 = float(dates.min()), float(dates.max())
to_km = utils.lat_to_km_map(common_paths["fault_profiles"])
km = to_km(lats)
events = pd.read_csv(os.path.join(out04, "creep_events.csv"))
stack_half_km = 2.0                          # 04 cell 4
neg_floor_frac = 0.2                         # 04 cell 4
half_window_km = 10.0                        # 04 SEGS: Tule Pond's window half-width (km)


def slip_above_rate(windows):
    """04 cell 18: per crossing, constant + rate + annual fitted to the epochs outside the onset windows (one ramp
    column per window absorbs each step), and the constant, rate and annual subtracted; unsmoothed."""
    columns = [np.ones_like(dates), dates, np.sin(2 * np.pi * dates), np.cos(2 * np.pi * dates)]
    for start, end in windows:
        columns.append(np.clip((dates - start) / (end - start), 0, 1))
    design = np.column_stack(columns)
    inter_event = np.ones_like(dates, dtype=bool)
    for start, end in windows:
        inter_event &= ~((dates >= start) & (dates <= end))
    out = np.full_like(fp_matrix, np.nan)
    for i in range(fp_matrix.shape[0]):
        ok = np.isfinite(fp_matrix[i]) & inter_event
        if ok.sum() < 10:                    # 04: min_inter_event_epochs
            continue
        coef = np.linalg.lstsq(design[ok], fp_matrix[i][ok], rcond=None)[0]
        out[i] = fp_matrix[i] - np.dot(design[:, :4], coef[:4])
    return out


def hovmoller(raw, w_lo, w_hi):
    """04 cell 30 b): 100 m rows from w_lo, the nearest real epoch at each 6-day node (blank beyond 9 d)."""
    in_window = (km >= w_lo) & (km <= w_hi)
    order = np.argsort(km[in_window])
    grid = np.arange(w_lo, w_hi + 0.05, 0.1)
    rows = np.full((grid.size, raw.shape[1]), np.nan)
    index = np.round((km[in_window][order] - grid[0]) / 0.1).astype(int)
    on = (index >= 0) & (index < grid.size)
    rows[index[on]] = raw[in_window][order][on]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        vmax = max(float(np.nanpercentile(raw[in_window], 99.5)), 1.0)
    t_regular = np.arange(t0, t1 + 1e-9, 6.0 / 365.25)
    nearest = np.array([int(np.argmin(np.abs(dates - t))) for t in t_regular])
    hov = rows[:, nearest]
    hov[:, np.abs(t_regular - dates[nearest]) > 9.0 / 365.25] = np.nan
    return xr.DataArray(hov, coords={"y": grid, "x": t_regular}, dims=("y", "x")), -neg_floor_frac * vmax, vmax


def repeaters():
    """04 cell 28: Taira GEN3 + Waldhauser repeaters within 2 km of the trace over the InSAR period, km along."""
    x_fault = pd.read_csv(common_paths["fault_profiles"])
    cre = pd.concat([utils.load_cre_taira(common_paths["CRE_Taira"]), utils.load_cre_waldhauser(common_paths["CRE_Wald"])],
                    ignore_index=True).dropna(subset=["YYYY", "Lon", "Lat", "Mag"])
    west, south, east, north = common_paths["aoi_bbox"]
    cre = cre[(cre.Lon >= west) & (cre.Lon <= east) & (cre.Lat >= south) & (cre.Lat <= north)]
    cre = utils.project_to_fault(cre, x_fault)
    cre = cre[(cre.dist_fault_km.abs() <= f1.seis_max_dist_km) & (cre.YYYY >= t0) & (cre.YYYY <= t1)].copy()
    cre["km"] = to_km(cre["ft_lat"].values)
    return cre


def split_model(model, step_epochs):
    """04 cell 30: the epochs either side of each step drawn as 'event' (orange), the rest 'inter-event' (green)."""
    is_event = np.zeros(dates.size, bool)
    for step_epoch in step_epochs:
        j = int(np.searchsorted(dates, step_epoch))
        if 0 < j < dates.size:
            is_event[j] = True
    wide = is_event.copy()
    wide[1:] |= is_event[:-1]
    wide[:-1] |= is_event[1:]
    return np.where(is_event, np.nan, model), np.where(wide, model, np.nan)


cre_all = repeaters()
dd = f1.dd

# ----------------------------------------------------------------- Tule Pond: paper Fig 1B/E, checked
tp = events[events.segment == "TULEPOND"].sort_values("onset_lo")
tp_windows = list(zip(tp.onset_lo, tp.onset_hi))
tp_hov, tp_vmin, tp_vmax = hovmoller(slip_above_rate(tp_windows), f1.w_lo, f1.w_hi)
assert np.allclose(tp_hov.values, f1.grid_hov.values, equal_nan=True, atol=1e-9), "Tule Pond Hovmoller differs from fig1_inputs"
assert np.isclose(tp_vmax, f1.vmax) and np.isclose(tp_vmin, f1.vmin)
tp_cre = cre_all[(cre_all.km >= f1.w_lo) & (cre_all.km <= f1.w_hi)]
assert np.allclose(np.sort(tp_cre.YYYY.values), np.sort(f1.cre_window.YYYY.values)), "repeaters differ from fig1_inputs"
tp_inter, tp_event = split_model(f1.model_full, f1.step_epochs_tulepond)
assert np.array_equal(np.isnan(tp_inter), np.isnan(np.where(f1.is_event_epoch, np.nan, f1.model_full)))
TULE = dict(name="Tule Pond", hov=tp_hov, vmin=tp_vmin, vmax=tp_vmax, w_lo=f1.w_lo, w_hi=f1.w_hi,
            band=(f1.band_lo, f1.band_hi), cre=tp_cre, seis=f1.seis_window,
            mean=f1.band_main_stack["mean"], std=f1.band_main_stack["std"], n=f1.stack_n_label,
            secular=f1.band_main_stack["secular"], steps=f1.band_main_stack["steps"], inter=tp_inter, event=tp_event,
            step_epochs=f1.step_epochs_tulepond)
print(f"Tule Pond: Hovmoller equals fig1_inputs; colour {tp_vmin:.1f} to {tp_vmax:.1f} mm; band {f1.band_lo}-{f1.band_hi} km")

# ----------------------------------------------------------------- Oakland: the same recipe on the COZ1 section
oz = events[events.segment == "COZ1"].sort_values("onset_lo")
oz_windows = list(zip(oz.onset_lo, oz.onset_hi))
oz_centre = float(to_km([segments["COZ1"]["lat"]])[0])
oz_lo, oz_hi = oz_centre - half_window_km, oz_centre + half_window_km
oz_hov, oz_vmin, oz_vmax = hovmoller(slip_above_rate(oz_windows), oz_lo, oz_hi)
# the stack 04 detected the COZ1 events on (load_stack: rows within +/-2 km with > 50 % finite epochs)
near = cp.rows_near(fp_ts, km, oz_centre, stack_half_km + 1e-6)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    oz_mean = np.nanmean(near.values, axis=0)
    oz_std = np.nanstd(near.values, axis=0)
ok = np.isfinite(oz_mean)
oz_mean = oz_mean - oz_mean[ok][0]
oz_steps_at = oz.onset_lo.to_numpy(float)
coef = np.linalg.lstsq(utils.joint_design(dates[ok], oz_steps_at), oz_mean[ok], rcond=None)[0]
assert np.allclose(coef[4:], oz.amplitude_mm.values, atol=0.006), (coef[4:], oz.amplitude_mm.values)
oz_model = np.dot(utils.joint_design(dates, oz_steps_at), coef)
oz_inter, oz_event = split_model(oz_model, oz_steps_at)
oz_cre = cre_all[(cre_all.km >= oz_lo) & (cre_all.km <= oz_hi)]
oz_seis = utils.catalog_window(dd, common_paths["fault_profiles"], t0, t1, oz_lo, oz_hi, f1.seis_max_dist_km)
OAK = dict(name="Oakland", hov=oz_hov, vmin=oz_vmin, vmax=oz_vmax, w_lo=oz_lo, w_hi=oz_hi,
           band=(oz_centre - stack_half_km, oz_centre + stack_half_km), cre=oz_cre, seis=oz_seis,
           mean=oz_mean, std=oz_std, n=len(near), secular=float(coef[1]), steps=coef[4:], inter=oz_inter, event=oz_event,
           step_epochs=oz_steps_at)
print(f"Oakland: centre {oz_centre:.1f} km, window {oz_lo:.1f}-{oz_hi:.1f} km, colour {oz_vmin:.1f} to {oz_vmax:.1f} mm; "
      f"stack {len(near)} crossings, rate {coef[1]:.2f} mm/yr, steps {np.round(coef[4:], 2)} mm (= creep_events.csv); "
      f"{len(oz_seis)} earthquakes, {len(oz_cre)} repeaters")

# ----------------------------------------------------------------- column 1: the fault-parallel slip as is (= panel A)
def zero_rows(values):
    """fig_hovmoller.hov_zero_rows: each crossing zeroed at its first finite epoch."""
    out = np.array(values, float)
    for i in range(out.shape[0]):
        finite = np.where(np.isfinite(out[i]))[0]
        if len(finite):
            out[i] -= out[i, finite[0]]
    return out


fp_zeroed = zero_rows(fp_matrix)
# Dani, 9 Dec: column 1 in Fig 1B's palette (Reds, a little below zero, no blue) with a colour range per row, so the
# Oakland steps show. Fig 1B's rule (99.5th percentile, floor -0.2x) gives Oakland -9.8 to 49.0, Tule Pond -14.3 to
# 71.6 mm; drawn at round limits, Tule Pond -10 to 80 as Dani asked (data reach 81.9 mm).
FP_RANGE = {"Oakland": (-10.0, 50.0, "xa10f5"), "Tule Pond": (-10.0, 80.0, "xa20f10")}
for sec in (OAK, TULE):
    sec["fp"], lo, hi = hovmoller(fp_zeroed, sec["w_lo"], sec["w_hi"])    # same 6-day grid as column 2
    print(f"{sec['name']}: column 1 Fig 1B rule {lo:.1f} to {hi:.1f} mm, drawn {FP_RANGE[sec['name']][0]:.0f} to {FP_RANGE[sec['name']][1]:.0f} mm")

# ----------------------------------------------------------------- drawing
SYM, green, orange = f1.SYM, f1.green, f1.orange
SEIS_SCALE = 0.5                                 # Dani, 9 Dec: earthquakes half Fig 1B's size
col_w = (3.3, 3.3, 3.3)                          # Dani, 9 Dec: six equally shaped boxes (in)
col_gap = (0.3, 0.9)                             # the second holds C/F's y axis; colour bars sit under the panels
frame_h, row_gap = 2.05, 0.7                     # the gap holds the top row's colour bars
CM_YEAR = 2017.5                                 # where the creepmeter triangles sit on A and D
BAR_L = 2.0                                      # colour bar length (in), centred under its panel
col_x = (0.0, col_w[0] + col_gap[0], col_w[0] + col_gap[0] + col_w[1] + col_gap[1])
REFS = {"disp": "OPERA DISP-S1 (Staniewicz et al. 2026)", "seis": "NCAeqDD (Waldhauser & Schaff 2008)",
        "cre": "Taira (2026)"}
assert all(set(sec["cre"].cat) == {"Taira26"} for sec in (OAK, TULE)), "a repeater from another catalogue: update REFS"


def letter(fig, text):
    fig.text(position="TL", text=text, offset="0.06i/-0.06i", font="15p,Helvetica-Bold", fill="white", clearance="0.03i")


def bar_under(fig, w, cmap, frame_x, bottom_row):
    """Horizontal colour bar centred under a panel w wide, unit to its right; below the year labels on the bottom row."""
    f1.bar_h(fig, BAR_L, cmap, (w - BAR_L) / 2, -0.45 if bottom_row else -0.13, [frame_x, "y+lmm"], annot_pt=13, label_pt=13)


def draw_row(fig, sec, letters, bottom_row, tmp):
    """One section, three columns; the origin is the row's bottom-left (column 1) on entry and on exit."""
    xa = "xa2f1" if bottom_row else "xf1"
    region = [t0, t1, sec["w_lo"], sec["w_hi"]]
    proj = f"X{col_w[0]}i/-{frame_h}i"
    # 1) fault-parallel slip as is
    fp_lo, fp_hi, fp_frame = FP_RANGE[sec["name"]]
    cpt_fp = utils.write_cpt(os.path.join(tmp, f"fp_{sec['name'][:3]}.cpt"), "Reds", fp_lo, fp_hi)
    with pygmt.config(FONT_LABEL="14p,Helvetica"):  # label shorter than the 2.05 in frame
        fig.basemap(region=region, projection=proj, frame=["WStr" if bottom_row else "Wstr", xa, "ya5f1+lDistance to PPT (km)"])
    fig.grdimage(grid=sec["fp"], cmap=cpt_fp, nan_transparent=True)
    # Dani, 9 Dec: creepmeters in the window as black triangles at 2017.5, code to the right (km from fig1_inputs, as Fig 1D)
    for code, (km_cm, _) in f1.cm_rates.items():
        if sec["w_lo"] <= km_cm <= sec["w_hi"]:
            fig.plot(x=[CM_YEAR], y=[km_cm], style=f"i{0.22 * SYM:.2f}c", fill="black", pen="0.8p,white")
            fig.text(x=CM_YEAR, y=km_cm, text=code, justify="LM", offset="0.12i/0i", font="12p,Helvetica-Bold,black",
                     fill="white@30", clearance="0.02i")
    fig.basemap(region=region, projection=proj, frame=["WStr" if bottom_row else "Wstr", xa, "ya5f1"])
    letter(fig, letters[0])
    bar_under(fig, col_w[0], cpt_fp, fp_frame, bottom_row)
    fig.text(position="LM", text=sec["name"], angle=90, justify="CB", offset="-0.95i/0i", font="17p,Helvetica-Bold", no_clip=True)
    # 2) slip above the inter-event rate (Fig 1B), earthquakes, repeaters, stacked crossings
    fig.shift_origin(xshift=f"{col_x[1]:.2f}i")
    proj = f"X{col_w[1]}i/-{frame_h}i"
    cpt = utils.write_cpt(os.path.join(tmp, f"hov_{sec['name'][:3]}.cpt"), "Reds", sec["vmin"], sec["vmax"])
    fig.basemap(region=region, projection=proj, frame=["wStr" if bottom_row else "wstr", xa, "ya5f1"])
    fig.grdimage(grid=sec["hov"], cmap=cpt, nan_transparent=True)
    s = sec["seis"]
    fig.plot(x=s.YYYY.values, y=s.km.values, style="c", size=SEIS_SCALE * SYM * (0.05 + 0.05 * np.clip(s.Mag.values, 0, 5)),
             fill=s.Depth.values, cmap=f1.cpt_dep, pen=f"{0.25 * SYM:.2f}p,white")
    fig.plot(x=sec["cre"].YYYY.values, y=sec["cre"].km.values, style=f"s{SEIS_SCALE * 0.16 * SYM:.3f}c", fill="white",
             pen=f"{0.5 * SYM:.2f}p,black")
    for edge in sec["band"]:
        fig.plot(x=[t0, t1], y=[edge, edge], pen=f"{0.7 * SYM:.2f}p,gray25,6_4")
    fig.basemap(region=region, projection=proj, frame=["wStr" if bottom_row else "wstr", xa, "ya5f1"])
    letter(fig, letters[1])
    bar_under(fig, col_w[1], cpt, f"xa{10 if sec['vmax'] > 25 else 5}f5", bottom_row)
    # 3) the stack and its joint model (Fig 1E)
    fig.shift_origin(xshift=f"{col_x[2] - col_x[1]:.2f}i")
    ok = np.isfinite(sec["mean"])
    top = float(np.nanmax(sec["mean"] + sec["std"])) * 1.35
    region_s = [t0, t1, -3, top]
    proj_s = f"X{col_w[2]}i/{frame_h}i"
    frame_s = ["WSrt" if bottom_row else "Wsrt", xa, f"ya{20 if top > 50 else 10}"]
    with pygmt.config(FONT_LABEL="14p,Helvetica"):
        fig.basemap(region=region_s, projection=proj_s, frame=frame_s[:2] + [frame_s[2] + "+lDisplacement (mm)"])
    fig.plot(x=np.r_[dates[ok], dates[ok][::-1]], y=np.r_[(sec["mean"] + sec["std"])[ok], (sec["mean"] - sec["std"])[ok][::-1]],
             fill="gray@55", close=True)
    for step_epoch in sec["step_epochs"]:
        fig.plot(x=[step_epoch, step_epoch], y=[-3, top], pen=f"{0.5 * SYM:.2f}p,{orange}@60")
    fig.plot(x=dates[ok], y=sec["mean"][ok], pen=f"{0.9 * SYM:.2f}p,black")
    fig.plot(x=dates, y=sec["inter"], pen=f"{1.2 * SYM:.2f}p,{green}")
    fig.plot(x=dates, y=sec["event"], pen=f"{1.2 * SYM:.2f}p,{orange}")
    fig.basemap(region=region_s, projection=proj_s, frame=frame_s)
    spec = f1.write_spec(os.path.join(tmp, f"stack_{sec['name'][:3]}.txt"), [
        f"S 0.15i - 0.27i - {0.9 * SYM:.2f}p,black 0.34i Stack (n = {sec['n']})",
        f"S 0.15i - 0.27i - {1.2 * SYM:.2f}p,{green} 0.34i Inter-event {sec['secular']:.1f} mm/yr",
        f"S 0.15i - 0.27i - {1.2 * SYM:.2f}p,{orange} 0.34i {len(sec['steps'])} events (sum {np.sum(sec['steps']):.0f} mm)"])
    with pygmt.config(FONT_ANNOT_PRIMARY="12p,Helvetica"):
        fig.legend(spec=spec, position="JTL+jTL+o0.25i/0.02i", box=False)
    letter(fig, letters[2])
    fig.shift_origin(xshift=f"-{col_x[2]:.2f}i")


def main():
    import tempfile
    pygmt.config(**f1.GMT_FONT, MAP_FRAME_TYPE="plain", MAP_TICK_LENGTH_PRIMARY="4p", MAP_LABEL_OFFSET="6p", MAP_ANNOT_OFFSET="4p")
    fig = pygmt.Figure()
    with tempfile.TemporaryDirectory() as tmp:
        # bottom row first: Tule Pond (D, E, F); origin = its column 1 bottom-left
        draw_row(fig, TULE, ("D", "E", "F"), True, tmp)
        # x label once, under the stack column (columns 1-2 have colour bars under their years)
        fig.shift_origin(xshift=f"{col_x[2]:.2f}i")
        fig.text(position="BC", text="Year", justify="TC", offset="0i/-0.42i", font="16p,Helvetica", no_clip=True,
                 region=[t0, t1, 0, 1], projection=f"X{col_w[2]}i/{frame_h}i")
        fig.shift_origin(xshift=f"-{col_x[2]:.2f}i")
        key = f1.write_spec(os.path.join(tmp, "key.txt"), [
            f"S 0.15i - 0.27i - {0.9 * SYM:.2f}p,black 0.34i Fault-crossing displacement: {REFS['disp']}",
            f"S 0.15i c {SEIS_SCALE * 0.2 * SYM / 2.54:.3f}i - {0.5 * SYM:.2f}p,black 0.3i Earthquakes: {REFS['seis']}",
            f"S 0.15i s {SEIS_SCALE * 0.16 * SYM / 2.54:.3f}i white {0.5 * SYM:.2f}p,black 0.3i Repeaters: {REFS['cre']}",
            f"S 0.15i - 0.27i - {0.7 * SYM:.2f}p,gray25,6_4 0.34i Stacked crossings"], ncol=2)
        with pygmt.config(FONT_ANNOT_PRIMARY="12p,Helvetica"):
            fig.legend(spec=key, position=f"x-0.3i/-1.3i+jTL+w{col_x[2] + col_w[2] + 0.3:.2f}i", box=False)
        # earthquake depth bar under F, below "Year"; the key runs the full width under it
        f1.bar_h(fig, 1.2, f1.cpt_dep, col_x[2] + 0.05, -0.8, "xa4f2", annot_pt=12, label_pt=12)
        fig.text(position="BL", text="Earthquake depth (km)", justify="LM", offset=f"{col_x[2] + 1.35:.2f}i/-0.87i", font="12p,Helvetica",
                 no_clip=True, region=[0, 1, 0, 1], projection=f"X{col_w[2]}i/{frame_h}i")
        # top row: Oakland (A, B, C), with the column titles
        fig.shift_origin(yshift=f"{frame_h + row_gap:.2f}i")
        draw_row(fig, OAK, ("A", "B", "C"), False, tmp)
        for x, w, title in zip(col_x, col_w, ("Fault-parallel slip", "Slip above the inter-event rate", "Fault-crossing displacement")):
            fig.shift_origin(xshift=f"{x:.2f}i")
            fig.text(position="TC", text=title, justify="BC", offset="0i/0.1i", font="16p,Helvetica-Bold", no_clip=True,
                     region=[0, 1, 0, 1], projection=f"X{w}i/{frame_h}i")
            fig.shift_origin(xshift=f"-{x:.2f}i")
        for ext in ("png", "pdf"):
            fig.savefig(str(f1.out_path(f"zoom_oakland_tulepond.{ext}")), dpi=f1.DPI, transparent=False, crop="+gwhite",
                        anti_alias=True, show=False)
    print("written:", f1.out_path("zoom_oakland_tulepond.png"))


if __name__ == "__main__":
    main()
