"""Talk schematic: how far across the Hayward Fault each creep measurement reaches (AGU talk only).

Numbers (cross-fault extent, fault at 0, west negative):
  Creepmeters   Langbein et al. (2024, USGS OFR 2024-1011, Appendix 1): baselines CPP, CTM, COZ 30 m, CFW 25 m,
                CHP 20 m, at 30 deg to the strike with the fault halfway between the monuments, so they span
                L sin 30 = 10 to 15 m across the fault.
  Alignment arrays  Langbein et al. (2024, Table 2, from McFarland et al. 2016): lengths 89 to 168 m for the arrays
                beside the creepmeters; HRKT 103 m. Drawn centred on the fault.
  InSAR (this study)  pixels 30 to 150 m from the trace on each side (TulePond_filepaths.py dist_min, dist_max).

Run:  ~/miniforge3/envs/opera_disp_feb13/bin/python talk_agu2026/fig_aperture_compare.py
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from talk_style import mpl_slide_style, out_path, BLUE, VERMILION

mpl_slide_style()
NAVY = "#0b2b4c"
H = 0.5                                           # bar height (row units)

CM_SPAN = (10.0, 15.0)                            # m across the fault (20-30 m baselines at 30 deg)
AA_RANGE, AA_HRKT = (89.0, 168.0), 103.0          # m, array lengths; HRKT
INSAR = (30.0, 150.0)                             # m from the trace, each side

fig, ax = plt.subplots(figsize=(8.0, 3.3))
rows = {"Creepmeter": 2, "Alignment array": 1, "InSAR": 0}


def bar(x0, x1, y, **kw):
    ax.add_patch(Rectangle((x0, y - H / 2), x1 - x0, H, **kw))


# creepmeter: a physical instrument across the fault, drawn as a thick line over its 15 m span
y = rows["Creepmeter"]
ax.plot([-CM_SPAN[1] / 2, CM_SPAN[1] / 2], [y, y], color=NAVY, lw=7, solid_capstyle="butt")
ax.text(CM_SPAN[1] / 2 + 8, y, "10–15 m", va="center", fontsize=14)

# alignment array: surveyed point monuments, drawn as triangles at the ends of HRKT
y = rows["Alignment array"]
ax.plot([-AA_HRKT / 2, AA_HRKT / 2], [y, y], "^", ms=16, color=NAVY, mec=NAVY)
ax.text(AA_HRKT / 2 + 10, y, f"HRKT {AA_HRKT:.0f} m\n(arrays {AA_RANGE[0]:.0f}–{AA_RANGE[1]:.0f} m)", va="center",
        fontsize=14)

# InSAR: two boxes, 30-150 m each side
y = rows["InSAR"]
bar(-INSAR[1], -INSAR[0], y, fc=BLUE, ec="black", lw=1.2)
bar(INSAR[0], INSAR[1], y, fc=VERMILION, ec="black", lw=1.2)
ax.text(INSAR[1] + 6, y, "30–150 m\neach side", va="center", fontsize=14)

# fault
ax.axvline(0, color=NAVY, lw=2.2, ls=(0, (5, 4)), zorder=2)
ax.text(0, 2.62, "Fault", ha="center", va="bottom", fontsize=16, color=NAVY)

ax.set_yticks(list(rows.values()), list(rows.keys()))
ax.tick_params(axis="y", length=0, labelsize=16)
ax.spines["left"].set_visible(False)
ax.set_xlim(-160, 160)
ax.set_ylim(-0.5, 2.6)
ax.set_xticks(range(-150, 151, 30))                # the 30 m posting of DISP-S1
ax.grid(axis="x", color="#d0d6dc", lw=0.8, zorder=-1)
ax.set_axisbelow(True)
ax.set_xlabel("Distance from the fault (m), west to east, 30 m DISP-S1 posting")

fig.tight_layout(pad=0.2)
for ext in ("png", "pdf"):
    fig.savefig(out_path(f"aperture_compare.{ext}"), transparent=True, bbox_inches="tight", pad_inches=0.05)
print("saved", out_path("aperture_compare.png"))
