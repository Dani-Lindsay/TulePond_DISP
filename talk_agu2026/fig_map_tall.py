"""Talk figure: the tall Hayward Fault map for the right of the 'Ten years of fault creep' slide (AGU 2026).

The fault-parallel velocity map exactly as notebook 05 (validation supplementary figure, cell 26) draws it with
utils.fault_map_panel: same field, colour range (fp_clim), fonts (8p / 7p), size (map ~12 cm tall, scaled on the slide)
and colour bar. Two changes for the slide (Dani, 8 Dec): no "SSE extent" text (the bracket stays) and no panel
letter or title.

Reads the working data root only (TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP); never FROZEN_*.
Run (repo root):
    PATH=~/miniforge3/envs/opera_disp_feb13/bin:$PATH TULEPOND_DATA_DIR=~/work/proj_TulePond_DISP \
        python talk_agu2026/fig_map_tall.py
"""
import os
import sys
import tempfile

import pygmt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import insar_utils as utils
import fig_validation as fv
from TulePond_filepaths import creepmeters
from talk_style import out_path

MAP_H_CM = 12.0        # notebook 05: the map spans the five rows (~12 cm)


def main():
    data_root = os.environ.get("TULEPOND_DATA_DIR", "")
    assert data_root and "FROZEN_" not in data_root, "set TULEPOND_DATA_DIR to the working data root ~/work/proj_TulePond_DISP"
    d = fv.load_inputs()
    pygmt.config(FONT="8p,Helvetica", FONT_ANNOT_PRIMARY="7p,Helvetica", FONT_LABEL="7p,Helvetica", MAP_FRAME_TYPE="plain")
    fig = pygmt.Figure()
    with tempfile.TemporaryDirectory() as tmp:
        cpt = utils.write_cpt(os.path.join(tmp, "fp_rdbu.cpt"), "RdBu_r", -fv.fp_clim, fv.fp_clim)
        map_w = utils.fault_map_panel(fig, d["frame"], d["grid"], cpt, MAP_H_CM, d["trace_lon"], d["trace_lat"],
                                      creepmeters, d["sse"], letter=None, sse_label=False,
                                      colorbar_frame="xa2f1+lFault-parallel velocity (mm/yr)")
    for ext in ("png", "pdf"):
        fig.savefig(out_path(f"map_fault_tall.{ext}"), dpi=600, crop=True, anti_alias=True, show=False)
    print("written:", out_path("map_fault_tall.png"), f"(map {map_w:.2f} x {MAP_H_CM} cm)")


if __name__ == "__main__":
    main()
