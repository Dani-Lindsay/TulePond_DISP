"""Shared slide style for the AGU 2026 Tule Pond talk figures (branch agu2026-talk).

Every talk figure is drawn at the size it is shown on the ESNZ 16:9 slide (13.33 x 7.5 in), so it is inserted at 100 %
and the text stays readable from the back of the room. Rules (Dani): Rougier et al. 2014 ten rules (one message per
figure, no vertical text, no chart junk, colour only where it means something), base font >= 14 pt, every label starts
with a capital, colour-blind safe colours (never blue vs green; Okabe-Ito), pygmt for maps (rotated, as in the paper).

Inputs come from the WORKING data root (~/work/proj_TulePond_DISP via TulePond_filepaths); the frozen release
(FROZEN_release_v1.0.0, FROZEN_zenodo_v1.0.0) is never read or written by these scripts. Values are the paper's.
"""
import os
from pathlib import Path

import matplotlib as mpl

# ----------------------------------------------------------------- slide geometry (inches)
SLIDE_W, SLIDE_H = 13.33, 7.5
FULL_W, FULL_H = 12.3, 5.6      # figure area under the slide title (full width)
HALF_W = 6.0                    # one of two side-by-side figures

# ----------------------------------------------------------------- fonts
BASE_PT = 16                    # labels, titles
TICK_PT = 14                    # tick labels
SMALL_PT = 13                   # legends, in-plot notes (minimum)
GMT_FONT = {"FONT": "16p,Helvetica", "FONT_ANNOT_PRIMARY": "14p,Helvetica", "FONT_LABEL": "16p,Helvetica",
            "FONT_TITLE": "18p,Helvetica", "MAP_FRAME_PEN": "1.2p", "MAP_TICK_PEN_PRIMARY": "1.2p"}

# ----------------------------------------------------------------- colours (Okabe-Ito)
BLUE, ORANGE, VERMILION, PURPLE, SKY, YELLOW, BLACK = ("#0072B2", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9",
                                                       "#F0E442", "#000000")
GREY = "#7f7f7f"

OUT_DIR = Path(os.path.expanduser("~/work/proj_TulePond_DISP/figures/AGU26_talk_2026-12-06"))
DPI = 300


def mpl_slide_style():
    """matplotlib defaults for slide figures: Arial (bold faces work), big text, thick lines, no top/right spines."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": BASE_PT, "axes.titlesize": BASE_PT, "axes.labelsize": BASE_PT,
        "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": SMALL_PT,
        "axes.linewidth": 1.2, "lines.linewidth": 2.5, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
        "xtick.major.size": 5, "ytick.major.size": 5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
    })


def ylabel_top(ax, text, color="black", x=0.0, **kw):
    """Horizontal y-axis label above the axis (ten-rules: no vertical text)."""
    ax.text(x, 1.02, text, transform=ax.transAxes, ha="left", va="bottom", color=color, fontsize=BASE_PT, **kw)


def out_path(name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / name
