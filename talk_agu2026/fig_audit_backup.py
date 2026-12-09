"""Two backup figures for the AGU 2026 Tule Pond talk, from the DISP-S1 layer audit of 8 Dec 2026 (audit A4).

audit_ratio.png     ascending / descending LOS step ratio of each event (peak-slip stack, km 58.2-60.2) against the
                    ratio predicted for pure fault-parallel, pure vertical and pure fault-normal motion.
                    Source: A4_geometry_independence/t1_ratio_inversion.csv (band = peak).
audit_offfault.png  fault-parallel step of each event when the whole pixel-pair geometry is shifted off the trace.
                    Source: A4_geometry_independence/t3_offfault_FP_U.csv (band = peak).
Run:  PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH python talk_agu2026/fig_audit_backup.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

import talk_style as ts

A4 = os.path.expanduser("~/work/proj_TulePond_DISP/tests/insar_data/disp_layer_audit_2026-12-08/A4_geometry_independence")
EVENTS = ["TU_2017-02", "TU_2019-03", "TU_2021-02", "TU_2023-01", "TU_2024-12"]
LABELS = ["Feb 2017", "Mar 2019", "Feb 2021", "Jan 2023", "Dec 2024"]
FIG_W = 9.0


def ratio():
    d = pd.read_csv(os.path.join(A4, "t1_ratio_inversion.csv"))
    d = d[(d.band == "peak") & d.event.isin(EVENTS)].set_index("event").loc[EVENTS]
    assert len(d) == 5
    pred_fp, pred_u, pred_fn = (float(d[c].iloc[0]) for c in ("ratio_pred_FP", "ratio_pred_U", "ratio_pred_FN"))
    fig, ax = plt.subplots(figsize=(FIG_W, ts.FULL_H))
    x = range(5)
    ax.axhline(pred_u, color=ts.ORANGE, lw=3, ls="--")
    ax.axhline(pred_fn, color=ts.PURPLE, lw=3, ls=":")
    ax.axhline(pred_fp, color=ts.SKY, lw=4)
    ax.errorbar(x, d.ratio_obs, yerr=d.ratio_err, fmt="o", color=ts.BLACK, ms=11, capsize=6, lw=2.5, zorder=5)
    ax.text(4.35, pred_u + 0.04, "Pure vertical", color=ts.ORANGE, ha="right", va="bottom", fontweight="bold")
    ax.text(4.35, pred_fn - 0.04, "Pure fault-normal", color=ts.PURPLE, ha="right", va="top", fontweight="bold")
    ax.text(4.35, pred_fp + 0.04, "Pure fault-parallel slip", color=ts.SKY, ha="right", va="bottom", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(LABELS)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-1.5, 1.4)
    ts.ylabel_top(ax, "Ascending / descending step ratio, peak-slip stack")
    out = ts.out_path("audit_ratio.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(ts.out_path("audit_ratio.pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out}: observed {d.ratio_obs.round(2).tolist()}, predicted FP {pred_fp:.2f}, U {pred_u:.2f}, FN {pred_fn:.2f}")


def offfault():
    d = pd.read_csv(os.path.join(A4, "t3_offfault_FP_U.csv"))
    d = d[(d.band == "peak") & d.event.isin(EVENTS)]
    piv = d.pivot(index="offset_m", columns="event", values="FP_mm").loc[:, EVENTS]
    err = d.pivot(index="offset_m", columns="event", values="FP_1sig").loc[:, EVENTS]
    assert piv.shape == (9, 5)
    fig, ax = plt.subplots(figsize=(FIG_W, ts.FULL_H))
    greys = ["#bbbbbb", "#999999", "#777777", "#555555", "#000000"]
    for ev, lab, c in zip(EVENTS, LABELS, greys):
        ax.errorbar(piv.index, piv[ev], yerr=err[ev], fmt="o-", color=c, ms=8, lw=2, capsize=3, label=lab)
    ax.axhline(0, color=ts.GREY, lw=1)
    ax.axvline(0, color=ts.VERMILION, lw=2, ls="--")
    ax.text(40, 10.6, "Fault trace", color=ts.VERMILION, ha="left", va="bottom", fontweight="bold")
    ax.set_xlabel("Offset of the pixel pair from the trace (m), positive east")
    ax.set_xticks([-1500, -800, -400, 0, 400, 800, 1500])
    ts.ylabel_top(ax, "Fault-parallel step (mm), peak-slip stack, 30 to 150 m each side of the shifted line")
    ax.legend(loc="upper right", ncol=1)
    out = ts.out_path("audit_offfault.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(ts.out_path("audit_offfault.pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {out}: at 0 m {piv.loc[0].round(1).tolist()}, at +/-800 m max |{piv.loc[[-800, 800]].abs().max().max():.1f}| mm")


if __name__ == "__main__":
    ts.mpl_slide_style()
    ratio()
    offfault()
