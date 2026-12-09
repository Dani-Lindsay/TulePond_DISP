"""AGU 2026 talk: the slide "Every onset falls in the wet season" as one figure (Dani, 9 Dec: "can you make a
combined version of this?", her slide had fig3_onsets_rain and the cropped A half of rain_both side by side).

    A  onset windows on the water year over the 7-day rainfall   (fig3_split.draw_onsets, paper Fig 3B)
    B  onsets against water-year accumulation                    (fig_rain_split.draw_accumulation, Fig S precip A)

Both drawers are imported unchanged, so data, colours and limits are those of fig3_onsets_rain and rain_accumulation.
12.3 x 5.6 in (talk_style FULL_W x FULL_H): insert at 100 %. The two plot boxes have the same height and top; B's key
sits below it as in rain_accumulation, A's key and colour bar stay inside A.

Importing the two scripts re-runs them, so their own figures are re-saved (same content).
Run from the repo root:
    TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig_rain_combined.py
"""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import talk_style as ts                 # noqa: E402
import fig3_split as f3                 # noqa: E402
import fig_rain_split as fr             # noqa: E402

W, H = ts.FULL_W, ts.FULL_H
AX_Y = fr.AX_Y                          # room below B for its key; A uses it for "Year"
AX_H = fr.AX_H
A_X, A_W = 0.85, 6.05
B_X, B_W = 8.05, 3.25                   # the WY labels of B run 0.9 in right of its box

fig = plt.figure(figsize=(W, H))
ax_a = f3.place(fig, A_X, AX_Y, A_W, AX_H)
f3.draw_onsets(fig, ax_a)
f3.title(ax_a, "Onset windows over 7-day rainfall", "A")
ax_b = fr.place(fig, B_X, AX_Y, B_W, AX_H)
fr.draw_accumulation(ax_b, "B")
ax_b.set_xticks([1, 124, 244, 366])     # every 4 months: six 14 pt dates do not fit 3.25 in
ax_b.set_xticklabels(["Oct 1", "Feb 1", "Jun 1", "Oct 1"])
ax_b.set_xticks([62, 182, 305], minor=True)
fr.title(ax_b, "Water-year accumulation", "B")   # shorter than the drawer's title, which runs off the slide
fr.save(fig, "rain_combined")
