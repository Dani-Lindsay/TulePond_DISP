"""AGU 2026 talk figures from the supplementary validation figure (Fig_S_validation, notebook 05).

Splits figS_validation (notebook 05_validation, code cell 26 'def runs(mask):' and the cells it depends on) into three
slide-sized pygmt figures:

    val_map_cumulative  map of fault-parallel velocity with the five creepmeters + cumulative creep, creepmeter vs InSAR
    val_detrended       detrended creep at the five creepmeters, with the InSAR detection lines (COZ1, CFW1)
    val_profiles        cross-fault fault-parallel velocity profiles with their velocity steps

The plotted series are computed exactly as notebook 05 computes them (same inputs, functions and parameters: the
InSAR stack of at most 5 fp_ts rows within 0.2 km along the trace, widened to 1 km if fewer than 2; the daily
creepmeter record with the listed glitch days dropped; rates = least-squares slopes; the step fit of utils.step_fit
on the 200 m swath, +/-1000 m). The rates and steps are checked against notebook 05's saved station_agreement.csv.
Inputs come from the working data root (TULEPOND_DATA_DIR = ~/work/proj_TulePond_DISP); the frozen release is
never read.

Run from the repo root:
    TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig_validation.py
"""
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import pygmt
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                       # talk_style

import creep_profiles as cp
import insar_utils as utils
from TulePond_filepaths import common_paths, creepmeters, creepmeter_glitches, paths_out
from talk_style import FULL_W, FULL_H, GMT_FONT, BLUE, ORANGE, DPI, out_path

# ----------------------------------------------------------------- notebook 05 parameters (cell 1), unchanged
stack_km = 0.2          # half-window of fp_ts rows stacked at a creepmeter (km along the trace)
stack_widen_km = 1.0    # widened half-window if fewer than 2 rows are usable
stack_max = 5           # at most this many usable rows, nearest first
swath_m = 200.0         # notebook 02 transects: swath half-width (m)
max_dist_m = 1000.0     # transect half-length (m)
fp_clim = 5.0           # map colour range +/- (mm/yr); detrended panels +/- 1.5 x this (mm)
prof_ylim = 7.0         # profile panels y range +/- (mm/yr)
insar_grey = "gray55"   # the InSAR (paper)
cm_blue = BLUE          # Okabe-Ito blue #0072B2: the creepmeters (paper)
onset_orange = ORANGE   # Okabe-Ito orange #E69F00: the InSAR detection lines (paper)

# ----------------------------------------------------------------- talk sizes (cm)
CM = 2.54
PAGE_W, PAGE_H = FULL_W * CM, FULL_H * CM
onset_pen = f"2.2p,{onset_orange},12_6:0p"          # paper 0.9p 6_3 long dashes, scaled for the slide
TITLE_FONT = "16p,Helvetica"
NOTE_FONT = "14p,Helvetica"
TOL_RATE = 1e-9                                     # the recomputed rates must equal notebook 05's saved ones


# ================================================================= data (notebook 05 cells 1-3, 6, 11)
def load_inputs():
    """Read the notebook-05 inputs and compute the plotted series exactly as notebook 05 does.

    Returns
    -------
    dict
        t0, t1, fp_ts, xf, cm_data {code: (dates, slip)}, insar_stacks {code: (dates, mean, std, n, half_km)},
        rates {code: (creepmeter mm/yr, InSAR mm/yr)}, events {code: DataFrame of onsets drawn in that row},
        fig1 inputs (frame, grid), SSE section (km_lo, km_hi).
    """
    fp_ts_file = os.path.join(paths_out["03_creep_timeseries"], "fp_ts.csv")
    xf_file = os.path.join(paths_out["02_velocity_decomposition"], f"fp_velocity_xfault_swath{swath_m:.0f}m_dist{max_dist_m:.0f}m.csv")
    fig1_file = os.path.join(paths_out["04_event_detection"], "fig1_inputs.npz")
    events_file = os.path.join(paths_out["04_event_detection"], "creep_events.csv")
    lengths_file = os.path.join(paths_out["04_event_detection"], "section_lengths.csv")
    stations_file = os.path.join(paths_out["05_validation"], "station_agreement.csv")   # notebook 05's saved rates (check only)
    for path in (fp_ts_file, xf_file, fig1_file, events_file, lengths_file, stations_file, common_paths["fault_profiles"]):
        assert os.path.isfile(path), f"input missing: {path}"
        assert "FROZEN_" not in path, f"input in the frozen release: {path}"

    to_km = utils.lat_to_km_map(common_paths["fault_profiles"])

    def stack_insar(fp_table, lat):
        """notebook 05 cell 2 stack_insar (exact=False): mean and std of the fp_ts rows nearest a latitude."""
        row_km = to_km(fp_table.index.values)
        centre_km = float(to_km([lat])[0])
        for half_width_km in (stack_km, stack_widen_km):
            usable = cp.rows_near(fp_table, row_km, centre_km, half_width_km + 1e-6)
            if len(usable) >= 2:
                break
        assert len(usable) > 0, "no usable fp_ts rows"
        nearest_first = np.argsort(np.abs(to_km(usable.index.values) - centre_km), kind="stable")
        usable = usable.iloc[nearest_first[:stack_max]]
        stack_dates = fp_table.columns.values.astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stack_mean = np.nanmean(usable.values, axis=0)
            stack_std = np.nanstd(usable.values, axis=0)
        return stack_dates, stack_mean, stack_std, len(usable), half_width_km

    fp_ts = cp.read_creep_ts(fp_ts_file)
    t0 = float(fp_ts.columns.min())
    t1 = float(fp_ts.columns.max())
    xf = pd.read_csv(xf_file)
    saved = pd.read_csv(stations_file).set_index("code")

    cm_data, insar_stacks, rates, steps = {}, {}, {}, {}
    for code, lat, lon, name in creepmeters:
        cm_data[code] = utils.daily_creepmeter(common_paths["creepmeter_dir"], code, t0, t1, creepmeter_glitches)
        insar_stacks[code] = stack_insar(fp_ts, lat)
        cm_dates, cm_slip = cm_data[code]
        stack_dates, stack_mean = insar_stacks[code][:2]
        finite = np.isfinite(stack_mean)
        cm_rate = float(np.polyfit(cm_dates, cm_slip, 1)[0])                   # cell 3: block_bootstrap_slope's line[0]
        cr_rate = float(np.polyfit(stack_dates[finite], stack_mean[finite], 1)[0])
        assert abs(cm_rate - saved.loc[code, "cm_rate"]) < TOL_RATE, f"{code}: creepmeter rate {cm_rate} != notebook 05's"
        assert abs(cr_rate - saved.loc[code, "cr_rate"]) < TOL_RATE, f"{code}: InSAR rate {cr_rate} != notebook 05's"
        rates[code] = (cm_rate, cr_rate)
        transect = xf[(xf["code"] == code) & (xf["dist_m"].abs() <= max_dist_m)]
        profile_dist = transect["dist_m"].values.astype(float)
        profile_vel = transect["fp_vel"].values.astype(float)
        profile_vel = profile_vel - profile_vel.mean()                          # cell 26: the profile is plotted mean-removed
        fit = utils.step_fit(profile_dist, profile_vel)
        assert abs(fit[2] - saved.loc[code, "st_rate"]) < 1e-6, f"{code}: step {fit[2]} != notebook 05's"
        steps[code] = (profile_dist, profile_vel, fit)
        print(f"  {code}: creepmeter {cm_rate:.2f}  InSAR {cr_rate:.2f}  step {fit[2]:.2f} mm/yr  ({insar_stacks[code][3]} rows)")

    events_all = pd.read_csv(events_file)
    events_coz1 = events_all.query("segment == 'COZ1'")
    events_tulepond = events_all.query("segment == 'TULEPOND'")
    assert len(events_tulepond) == 5, f"expected the five Tule Pond events, got {len(events_tulepond)}"
    row_events = {"COZ1": events_coz1, "CFW1": events_tulepond}                # cell 26: the onsets drawn in a row

    fig1_in = np.load(fig1_file)
    x_fault = pd.read_csv(common_paths["fault_profiles"])
    assert np.array_equal(fig1_in["trace_lon"], x_fault["ft_lon"].values) and np.array_equal(fig1_in["trace_lat"], x_fault["ft_lat"].values), \
        "04's fig1_inputs.npz was made from another fault trace"
    frame = utils.strike_frame(int(fig1_in["epsg"]), float(fig1_in["strike_map"]), x_fault["ft_lon"].values, x_fault["ft_lat"].values)
    grid_ll = xr.DataArray(fig1_in["fp_lonlat"], coords={"lat": fig1_in["lat_axis"], "lon": fig1_in["lon_axis"]}, dims=("lat", "lon"))
    section = pd.read_csv(lengths_file).set_index("name").loc["tulepond_creep_length"]

    return dict(t0=t0, t1=t1, cm_data=cm_data, insar_stacks=insar_stacks, rates=rates, steps=steps, row_events=row_events,
                frame=frame, grid=grid_ll, trace_lon=x_fault["ft_lon"].values, trace_lat=x_fault["ft_lat"].values,
                sse=(float(section.km_lo), float(section.km_hi)))


def runs(mask):
    """notebook 05 cell 26: (start, stop) index pairs of the contiguous True runs of a boolean mask."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return list(zip(edges[::2], edges[1::2]))


# ================================================================= page helpers
class Page:
    """A pygmt figure exactly PAGE_W x PAGE_H cm (a white sheet drawn first, so the crop is the sheet), with
    absolute placement of the plot origin (cm from the lower-left corner of the sheet)."""

    def __init__(self):
        self.fig = pygmt.Figure()
        pygmt.config(MAP_FRAME_TYPE="plain", MAP_TICK_LENGTH_PRIMARY="4p", MAP_LABEL_OFFSET="6p", MAP_ANNOT_OFFSET="4p",
                     **GMT_FONT)
        self.x = 0.0
        self.y = 0.0
        self.fig.basemap(region=[0, PAGE_W, 0, PAGE_H], projection=f"X{PAGE_W}c/{PAGE_H}c", frame="+n")
        self.fig.plot(x=[0, PAGE_W, PAGE_W, 0], y=[0, 0, PAGE_H, PAGE_H], close=True, fill="white")

    def move_to(self, x_cm, y_cm):
        self.fig.shift_origin(xshift=f"{x_cm - self.x:.4f}c", yshift=f"{y_cm - self.y:.4f}c")
        self.x, self.y = x_cm, y_cm

    def text_page(self, x_cm, y_cm, text, justify="BL", font=TITLE_FONT):
        """Text at absolute page coordinates (cm)."""
        self.move_to(0.0, 0.0)
        self.fig.text(x=x_cm, y=y_cm, text=text, justify=justify, font=font, region=[0, PAGE_W, 0, PAGE_H],
                      projection=f"X{PAGE_W}c/{PAGE_H}c", no_clip=True)

    def save(self, stem):
        png = out_path(f"{stem}.png")
        pdf = out_path(f"{stem}.pdf")
        self.fig.savefig(png, dpi=DPI, crop=True, anti_alias=True, show=False)
        self.fig.savefig(pdf, crop=True, anti_alias=True, show=False)
        from PIL import Image
        with Image.open(png) as image:
            size_in = (image.size[0] / DPI, image.size[1] / DPI)
        print(f"saved {png} ({size_in[0]:.2f} x {size_in[1]:.2f} in) and {pdf}")
        assert abs(size_in[0] - FULL_W) < 0.02 and abs(size_in[1] - FULL_H) < 0.02, \
            f"{stem}: {size_in[0]:.2f} x {size_in[1]:.2f} in, not {FULL_W} x {FULL_H}: something sticks out of the sheet"


def panel_title(fig, letter, text, size_pt=16):
    """Bold panel letter and title above the panel's top-left corner (horizontal)."""
    fig.text(position="TL", text=f"@%Helvetica-Bold%{letter}@%%  {text}", justify="BL", offset="0c/0.18c",
             font=f"{size_pt}p,Helvetica", no_clip=True)


def grid_slots(x_left, x_right, y_bottom, y_top, panel_h, n_cols=3, gap_x=1.6):
    """Lower-left corners (cm) of a 3 + 2 grid of panels, north to south row-major; slot 6 is returned last.

    Returns
    -------
    list of (x, y), float
        Six lower-left corners (the sixth is the empty slot) and the panel width (cm).
    """
    panel_w = (x_right - x_left - (n_cols - 1) * gap_x) / n_cols
    corners = []
    for row, y in enumerate((y_top - panel_h, y_bottom)):
        for col in range(n_cols):
            corners.append((x_left + col * (panel_w + gap_x), y))
    return corners, panel_w


def key_legend(page, corner, panel_w, panel_h, lines, title=None):
    """A key (GMT legend spec lines) in the empty sixth slot, top-left of the slot."""
    page.move_to(*corner)
    page.fig.basemap(region=[0, 1, 0, 1], projection=f"X{panel_w}c/{panel_h}c", frame="+n")
    spec = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    if title:
        spec.write(f"L 16p,Helvetica L {title}\nG 0.15c\n")
    for line in lines:
        spec.write(line + "\nG 0.15c\n")
    spec.close()
    with pygmt.config(FONT_ANNOT_PRIMARY="14p,Helvetica"):
        page.fig.legend(spec=spec.name, position="JTL+jTL+o0.2c/0.1c+w8c")
    os.remove(spec.name)


# ================================================================= map (utils.fault_map_panel at slide font sizes)
def fault_map_talk(fig, d, cpt, map_h_cm):
    """The rotated fault map of Fig 1A / Fig S validation A, drawn as utils.fault_map_panel draws it (same region,
    projection, field, colours, trace, creepmeters, SSE bracket, north arrow, scale bar), with the talk's font and
    symbol sizes. Left out for the slide: the city names and the distance axis with its vertical label.
    Returns the map width (cm)."""
    frame = d["frame"]
    region, (lon_c, lat_c), _ = utils.fault_map_corners(frame)
    u_north, u_south = utils.FAULT_MAP_U_KM
    half_km = utils.FAULT_MAP_HALF_KM
    strike_deg = frame["strike_deg"]
    trial_w_cm = 3.4
    _, trial_h_cm = utils.gmt_map_size([region], f"Oa{lon_c}/{lat_c}/{strike_deg - 90}/{trial_w_cm}c")
    map_w_cm = trial_w_cm * map_h_cm / trial_h_cm
    projection = f"Oa{lon_c}/{lat_c}/{strike_deg - 90}/{map_w_cm:.3f}c"
    gold = "#F0E442"

    fig.basemap(region=region, projection=projection, frame=["lrtb"])
    fig.grdimage(grid=d["grid"], cmap=cpt, nan_transparent=True, interpolation="c")
    fig.plot(x=d["trace_lon"], y=d["trace_lat"], pen="1.2p,black")
    for code, lat, lon, name in creepmeters:
        utils.text_backed(fig, x=lon, y=lat, text=code, justify="RM", offset="-0.38c/0c", font="14p,Helvetica,black")
    sse_lo_km, sse_hi_km = d["sse"]
    bracket_v_km = 1.5
    bracket_lon, bracket_lat = utils.uv_to_lonlat(frame, [sse_lo_km, sse_hi_km], [bracket_v_km, bracket_v_km])
    fig.plot(x=bracket_lon, y=bracket_lat, pen="2p,black")
    for u_tick in (sse_lo_km, sse_hi_km):
        tick_lon, tick_lat = utils.uv_to_lonlat(frame, [u_tick, u_tick], [0.4, bracket_v_km])
        fig.plot(x=tick_lon, y=tick_lat, pen="2p,black")
    u_mid = 0.5 * (sse_lo_km + sse_hi_km)
    row_km = 1.6                                           # the two label rows, apart along the fault (km on the ground)
    label_lon, label_lat = utils.uv_to_lonlat(frame, [u_mid - row_km, u_mid + row_km], [bracket_v_km + 0.45] * 2)
    utils.text_backed(fig, x=label_lon, y=label_lat, text=["SSE", "extent"], justify="LM", font="14p,Helvetica,black")
    for code, lat, lon, name in creepmeters:
        fig.plot(x=[lon], y=[lat], style="i0.55c", fill=gold, pen="1p,black")
    fig.basemap(region=region, projection=projection, frame=["lrtb"], map_scale="jBL+w5k+o0.3c/0.7c")
    # north arrow, top right (as utils.fault_map_panel, bigger box for the bigger N)
    arrow_km = 4.0
    turn = np.radians(180.0 - strike_deg)
    du, dv = arrow_km * np.cos(turn), arrow_km * np.sin(turn)
    pad_km, label_km = 1.0, 4.0
    v0 = half_km - 0.5 - pad_km - dv
    u0 = u_north + 0.5 + pad_km + du
    box_u = [u0 - du - pad_km, u0 - du - pad_km, u0 + label_km, u0 + label_km]
    box_v = [v0 - pad_km, v0 + dv + pad_km, v0 + dv + pad_km, v0 - pad_km]
    box_lon, box_lat = utils.uv_to_lonlat(frame, box_u, box_v)
    fig.plot(x=box_lon, y=box_lat, close=True, fill="white", transparency=30)
    arrow_lon, arrow_lat = utils.uv_to_lonlat(frame, [u0], [v0])
    fig.plot(data=np.array([[arrow_lon[0], arrow_lat[0], 0.0, arrow_km]]), style="=0.45c+e+gblack+h0.5", pen="2p,black")
    fig.text(x=arrow_lon[0], y=arrow_lat[0], text="N", justify="TC", offset="0c/-0.1c", font="14p,Helvetica-Bold,black")
    return map_w_cm


# ================================================================= panels (notebook 05 cell 26 columns 2-4)
def draw_cumulative(fig, d, code, name, w, h, letter, x_label):
    t0, t1 = d["t0"], d["t1"]
    cm_dates, cm_slip = d["cm_data"][code]
    stack_dates, stack_mean, stack_std, _, _ = d["insar_stacks"][code]
    cm_rate, cr_rate = d["rates"][code]
    stack_finite = np.isfinite(stack_mean)
    cm_at_stack_dates = np.interp(stack_dates[stack_finite], cm_dates, cm_slip)
    stack_display = stack_mean + float(np.mean(cm_at_stack_dates - stack_mean[stack_finite]))   # display alignment only
    ymax = 1.05 * max(float(np.nanmax(cm_slip)), float(np.nanmax(stack_display + stack_std)))
    region = [t0, t1, -2.0, ymax]
    tick = 20 if ymax > 45 else 10
    x_frame = "xa2f1+lYear" if x_label else "xa2f1"
    frame = ["WSrt", x_frame, f"ya{tick}f{tick / 2:g}"]
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame=frame)
    for _, event in d["row_events"].get(code, pd.DataFrame()).iterrows():
        fig.plot(x=[event["onset_lo"], event["onset_lo"]], y=region[2:], pen=onset_pen)
    for run_start, run_stop in runs(stack_finite):
        if run_stop - run_start >= 2:
            run_dates = stack_dates[run_start:run_stop]
            upper = (stack_display + stack_std)[run_start:run_stop]
            lower = (stack_display - stack_std)[run_start:run_stop]
            fig.plot(x=np.r_[run_dates, run_dates[::-1]], y=np.r_[upper, lower[::-1]], fill="gray@70", close=True)
    for run_start, run_stop in runs(stack_finite):
        fig.plot(x=stack_dates[run_start:run_stop], y=stack_display[run_start:run_stop], pen=f"2.2p,{insar_grey}")
    fig.plot(x=cm_dates, y=cm_slip, pen=f"2p,{cm_blue}")
    # the legend in the emptier of the top-left and bottom-right corners (the curves rise to the right): the corner
    # box (78 % of the width, 28 % of the height) holding fewer creepmeter days + InSAR epochs
    x_all = np.r_[(cm_dates - t0) / (t1 - t0), (stack_dates[stack_finite] - t0) / (t1 - t0)]
    y_all = np.r_[(cm_slip - region[2]) / (region[3] - region[2]),
                  (stack_display[stack_finite] - region[2]) / (region[3] - region[2])]
    n_top_left = int(np.sum((x_all < 0.78) & (y_all > 0.72)))
    n_bottom_right = int(np.sum((x_all > 0.22) & (y_all < 0.28)))
    corner = "TL" if n_top_left <= n_bottom_right else "BR"
    draw_rate_key(fig, w, h, corner, [(f"Creepmeter {cm_rate:.1f} mm/yr", cm_blue),
                                      (f"InSAR {cr_rate:.1f} mm/yr", "gray45")])   # InSAR text a shade darker than its line
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame="+n")      # back to the data frame
    panel_title(fig, letter, f"{name} ({code})")
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame=frame)


def draw_rate_key(fig, w, h, corner, entries):
    """The rates as two lines of text in a panel corner (TL or BR), each in the colour of its curve (direct labels,
    no line samples, no box): the text has a white halo so a dashed onset line under it stays readable.
    entries: (text, colour) pairs, top to bottom."""
    fig.basemap(region=[0, w, 0, h], projection=f"X{w}c/{h}c", frame="+n")
    row_cm, pad_cm = 0.62, 0.15
    if corner == "TL":
        x0, justify = pad_cm, "LM"
        y_rows = [h - pad_cm - 0.3 - row_cm * k for k in range(len(entries))]
    else:
        x0, justify = w - pad_cm, "RM"
        y_rows = [pad_cm + 0.3 + row_cm * (len(entries) - 1 - k) for k in range(len(entries))]
    for (text, colour), y_row in zip(entries, y_rows):
        fig.text(x=x0, y=y_row, text=text, justify=justify, font=f"14p,Helvetica,{colour}=~3p,white")


def draw_detrended(fig, d, code, name, w, h, letter, x_label):
    t0, t1 = d["t0"], d["t1"]
    cm_dates, cm_slip = d["cm_data"][code]
    stack_dates, stack_mean = d["insar_stacks"][code][:2]
    region = [t0, t1, -fp_clim * 1.5, fp_clim * 1.5]
    x_frame = "xa2f1+lYear" if x_label else "xa2f1"
    frame = ["WSrt", x_frame, "ya5f1"]
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame=frame)
    fig.plot(x=[t0, t1], y=[0, 0], pen="1p,gray70")
    for _, event in d["row_events"].get(code, pd.DataFrame()).iterrows():
        fig.plot(x=[event["onset_lo"], event["onset_lo"]], y=region[2:], pen=onset_pen)
    stack_detrended = utils.detrend(stack_dates, stack_mean)
    finite = np.isfinite(stack_detrended)
    fig.plot(x=stack_dates[finite], y=stack_detrended[finite], style="c0.09c", fill=insar_grey)
    fig.plot(x=cm_dates, y=utils.detrend(cm_dates, cm_slip), pen=f"2p,{cm_blue}")
    panel_title(fig, letter, f"{name} ({code})")
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame=frame)


def draw_profile(fig, d, code, name, w, h, letter, x_label):
    profile_dist, profile_vel, (intercept, gradient, step) = d["steps"][code]
    west_x = np.array([-max_dist_m, 0.0])
    east_x = np.array([0.0, max_dist_m])
    region = [-max_dist_m, max_dist_m, -prof_ylim, prof_ylim]
    x_frame = "xa1000f500+lCross-fault distance (m)" if x_label else "xa1000f500"
    frame = ["WSrt", x_frame, "ya5f1"]
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame=frame)
    fig.plot(x=profile_dist, y=profile_vel, style="c0.11c", fill="gray70@45")
    fig.plot(x=[0, 0], y=[-prof_ylim, prof_ylim], pen="1.6p,black")
    fig.plot(x=west_x, y=intercept + gradient * west_x, pen=f"3p,{cm_blue}")
    fig.plot(x=east_x, y=intercept + gradient * east_x + step, pen=f"3p,{cm_blue}")
    utils.text_backed(fig, position="BR", text=f"Velocity step {step:.1f} mm/yr", offset="-0.15c/0.15c",
                      font=NOTE_FONT, clearance="0.06c", justify="BR")
    panel_title(fig, letter, f"{name} ({code})")
    fig.basemap(region=region, projection=f"X{w}c/{h}c", frame=frame)


def panel_grid(page, d, draw, x_left, x_right, header, letters, gap_x=1.6):
    """Five panels in a 3 + 2 grid (north to south, row-major) between x_left and x_right, the quantity as a
    horizontal header above the grid. Returns the empty sixth slot's corner and the panel size."""
    top_header = 0.75            # cm from the sheet top to the header baseline
    title_room = 0.85            # panel title above each panel
    annot_room = 0.85            # x annotations under each panel
    xlabel_room = 0.75           # x label under the bottom row
    y_bottom = annot_room + xlabel_room
    y_top = PAGE_H - top_header - 0.25 - title_room
    panel_h = (y_top - y_bottom - annot_room - xlabel_room - title_room - 0.15) / 2
    corners, panel_w = grid_slots(x_left, x_right, y_bottom, y_top, panel_h, gap_x=gap_x)
    for i, (code, lat, lon, name) in enumerate(creepmeters):
        page.move_to(*corners[i])
        x_label = i >= 2                                    # the bottom panel of each column carries the x label
        draw(page.fig, d, code, name, panel_w, panel_h, letters[i], x_label)
    page.text_page(0.5 * (x_left + x_right), PAGE_H - top_header, header, justify="BC", font="16p,Helvetica-Bold")
    return corners[5], panel_w, panel_h


# ================================================================= figures
def fig_map_cumulative(d, cpt):
    page = Page()
    map_h = PAGE_H - 1.25 - 0.15
    map_x = 0.15
    page.move_to(map_x, 0.15)
    map_w = fault_map_talk(page.fig, d, cpt, map_h)
    panel_title(page.fig, "A", "Fault-parallel velocity")
    # vertical colour bar right of the map, its unit horizontal on top
    cbar_x = map_x + map_w + 0.35
    page.move_to(cbar_x, 0.15)
    page.fig.basemap(region=[0, 1, 0, 1], projection="X1c/1c", frame="+n")
    with pygmt.config(FONT_ANNOT_PRIMARY="24p,Helvetica", FONT_LABEL="24p,Helvetica"):   # GMT scales colour-bar text down with the bar thickness
        page.fig.colorbar(cmap=cpt, position="x0c/0.6c+w5.5c/0.4c+v+jBL", frame=["xa2f1"])
    page.text_page(cbar_x, 0.15 + 0.6 + 5.5 + 0.15, "mm/yr", justify="BL", font="14p,Helvetica")   # the unit, horizontal, on top
    x_left = cbar_x + 0.4 + 1.0 + 1.3                       # colour bar, its annotations, the panels' y annotations
    slot6, w, h = panel_grid(page, d, draw_cumulative, x_left, PAGE_W - 0.6, "Cumulative creep (mm)", "BCDEF")
    key_legend(page, slot6, w, h, [
        f"S 0.6c r 1.0c/0.45c gray@70 - 1.3c InSAR spread (1 std)",
        f"S 0.6c - 1.0c - {onset_pen} 1.3c InSAR detection"])
    page.save("val_map_cumulative")


def fig_detrended(d):
    page = Page()
    slot6, w, h = panel_grid(page, d, draw_detrended, 1.25, PAGE_W - 0.6, "Detrended creep (mm)", "ABCDE")
    key_legend(page, slot6, w, h, [
        f"S 0.6c - 1.0c - 2p,{cm_blue} 1.3c Creepmeter",
        f"S 0.6c c 0.18c {insar_grey} - 1.3c InSAR",
        f"S 0.6c - 1.0c - {onset_pen} 1.3c InSAR detection"])
    page.save("val_detrended")


def fig_profiles(d):
    page = Page()
    slot6, w, h = panel_grid(page, d, draw_profile, 1.25, PAGE_W - 0.6, "Fault-parallel velocity across the fault (mm/yr)", "ABCDE",
                                 gap_x=2.2)   # room between the 1000 and -1000 annotations
    key_legend(page, slot6, w, h, [
        f"S 0.6c c 0.2c gray70 - 1.3c InSAR pixels (200 m swath)",
        f"S 0.6c - 1.0c - 3p,{cm_blue} 1.3c Line fit with a step at the fault",
        f"S 0.6c - 1.0c - 1.6p,black 1.3c Fault trace"])
    page.save("val_profiles")


def main():
    data_root = os.environ.get("TULEPOND_DATA_DIR", "")
    assert data_root and "FROZEN_" not in data_root, "set TULEPOND_DATA_DIR to the working data root ~/work/proj_TulePond_DISP"
    d = load_inputs()
    with tempfile.TemporaryDirectory() as tmp:
        cpt = utils.write_cpt(os.path.join(tmp, "fp_rdbu.cpt"), "RdBu_r", -fp_clim, fp_clim)
        fig_map_cumulative(d, cpt)
    fig_detrended(d)
    fig_profiles(d)


if __name__ == "__main__":
    main()
