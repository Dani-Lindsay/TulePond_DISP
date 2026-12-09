"""Evidence table slide for the AGU 2026 Tule Pond talk: one row per possible error source, the test, the result.

Numbers come from the DISP-S1 layer audit of 8 Dec 2026
(~/work/proj_TulePond_DISP/tests/insar_data/disp_layer_audit_2026-12-08/REPORT.md and the A1-A5 NOTES.md there).
Drawn at slide size (talk_style.FULL_W x FULL_H), 14-16 pt, no colour except the row stripes.
Run:  PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH python talk_agu2026/fig_evidence_table.py
"""
import textwrap

import matplotlib.pyplot as plt

import talk_style as ts

AUDIT = "tests/insar_data/disp_layer_audit_2026-12-08"   # provenance, printed in the run summary

HEADER = ["Could it be...", "Test", "Result", "Shown on"]
ROWS = [
    ["One-track processing feature",
     "Step detector run on each track alone",
     "All five events flagged on both tracks at 4.5 to 8.2 sigma; no other epoch flagged on both",
     "Ten years of creep"],
    ["Atmosphere, vertical or hydrological motion",
     "Ascending / descending step ratio",
     "Observed -0.45 to -0.66; fault-parallel slip predicts -0.54, vertical +1.04. Vertical step < 2 mm, fault-parallel 7 to 10 mm",
     "Backup: ratio"],
    ["Mini-stack rebasing",
     "Steps inside single mini-stacks; offsets at all 47 boundaries",
     "All five descending steps inside one mini-stack, +2.2 to +4.9 mm; typical boundary offset 0.3 mm",
     "Audit notes"],
    ["Unwrapping or mask changes",
     "Connected components, per-pixel jumps, mask variants",
     "Both sides in one component every date; no pixel jump > 14 mm; steps change <= 0.5 mm with coherence 0.9, PS-only or DS-only",
     "Audit notes"],
    ["Troposphere or DEM error",
     "Steps before vs after correction; baseline sensitivity",
     "Correction changes steps <= 0.16 mm; DEM error would need 25 to 62 m of height, fitted ~1 m",
     "Audit notes"],
    ["Seasonal soil moisture or rain",
     "Recovery, annual term, rain regression",
     "Steps hold at 6, 12 and 18 months; annual amplitude 0.4 to 0.7 mm; rain predicts <= 0.75 mm, same sign on both tracks",
     "Wet season"],
    ["Regional or off-fault signal",
     "Pixel pairs shifted off the trace; whole-fault scan",
     "10 to 11 mm at the trace, <= 1.4 mm at 800 m off; 0 to 2 % of 480 other crossings respond",
     "Backup: off-fault"],
    ["Not a fault instrument",
     "Alignment arrays and creepmeters",
     "Array intervals with an onset +8 to +18 mm vs +0.4 mm quiet; InSAR recovers 59 to 94 % of the COZ1 creepmeter steps",
     "Creepmeters, arrays"],
]
COL_W = [2.35, 2.55, 5.55, 1.85]          # inches, sum 12.3
WRAP = [22, 26, 58, 18]                   # characters per line in each column
HEADER_H, ROW_H = 0.42, 0.62              # inches


def main():
    ts.mpl_slide_style()
    fig = plt.figure(figsize=(ts.FULL_W, ts.FULL_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ts.FULL_W)
    ax.set_ylim(0, ts.FULL_H)
    ax.axis("off")
    top = ts.FULL_H - 0.05
    x0 = [sum(COL_W[:i]) for i in range(len(COL_W))]
    # header
    ax.add_patch(plt.Rectangle((0, top - HEADER_H), ts.FULL_W, HEADER_H, color="#0b2d4f", lw=0))
    for i, h in enumerate(HEADER):
        ax.text(x0[i] + 0.1, top - HEADER_H / 2, h, ha="left", va="center", fontsize=ts.BASE_PT,
                fontweight="bold", color="white")
    y = top - HEADER_H
    for r, row in enumerate(ROWS):
        if r % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - ROW_H), ts.FULL_W, ROW_H, color="#eef3f8", lw=0))
        for i, cell in enumerate(row):
            text = "\n".join(textwrap.wrap(cell, WRAP[i]))
            assert text.count("\n") <= 2, f"row {r} col {i} needs more than 3 lines: {cell}"
            ax.text(x0[i] + 0.1, y - ROW_H / 2, text, ha="left", va="center",
                    fontsize=ts.TICK_PT, fontweight="bold" if i == 0 else "normal", linespacing=1.15)
        y -= ROW_H
    assert y >= 0, f"table overflows the figure by {-y:.2f} in"
    out = ts.out_path("evidence_table.png")
    fig.savefig(out, dpi=ts.DPI, facecolor="white")
    fig.savefig(ts.out_path("evidence_table.pdf"), facecolor="white")
    print(f"wrote {out}: {len(ROWS)} rows, numbers from {AUDIT}/REPORT.md")


if __name__ == "__main__":
    main()
