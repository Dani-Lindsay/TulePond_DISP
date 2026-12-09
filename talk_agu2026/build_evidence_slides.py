"""Three slides to paste into the AGU 2026 Tule Pond deck: the evidence table and two audit backup figures.

Built on the ESNZ template like build_deck.py (same content layout, header strip, figure placement), as a separate
small file so Dani's hand-edited deck is not touched; copy the slides across in PowerPoint.
Run:  <python with python-pptx> talk_agu2026/build_evidence_slides.py
"""
import copy
import os
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

import build_deck as bd

SLIDES = [
    dict(title="Eight independent checks of the Tule Pond steps", figure="evidence_table.png",
         notes="One row per possible source of error, the test, the result. Numbers from the 8 Dec 2026 DISP-S1 layer "
               "audit (tests/insar_data/disp_layer_audit_2026-12-08/REPORT.md). Two caveats for questions: the "
               "ascending 2017 and 2024/25 onsets coincide with ascending mini-stack boundaries, so for those two the "
               "descending track and the arrays carry the case; the worst non-event boundary offsets are 1.2 mm "
               "ascending and 2.9 mm descending, below the 4.6 to 8.2 sigma event steps but not zero."),
    dict(title="Backup: the step ratio of the two tracks is that of fault-parallel slip", figure="audit_ratio.png",
         notes="Peak-slip stack (km 58.2 to 60.2). Observed ascending/descending LOS step ratio per event with 1 sigma "
               "from the quiet-gap scatter, against the ratio predicted by the look geometry for pure fault-parallel, "
               "pure vertical and pure fault-normal motion. Every event is within 1 sigma of fault-parallel and 10 to "
               "16 sigma from vertical. Audit A4, t1_ratio_inversion.csv."),
    dict(title="Backup: the step exists only where the pixel pair straddles the trace", figure="audit_offfault.png",
         notes="The whole crossing geometry (30 to 150 m each side, +/-200 m along strike, coherence 0.7) shifted "
               "east and west of the mapped trace; fault-parallel step of each event from the two tracks. 10 to 11 mm "
               "at the trace, -1.3 to -3 mm at 200 m, within 1.4 mm of zero at 800 and 1500 m. Audit A4, "
               "t3_offfault_FP_U.csv."),
]


def main():
    template = os.path.expanduser("~/Downloads/ESNZ_template_AGU.pptx")
    prs = Presentation(template)
    slides = list(prs.slides)
    content_src = slides[6]
    assert content_src.slide_layout.name == "1_Text Only Grey Light"
    layout = content_src.slide_layout
    header_sp = next(sh for sh in content_src.shapes if sh.name == "Footer Placeholder 9")._element
    title_src = next(sh for sh in content_src.shapes if sh.name == "Title 1")
    title_box = (title_src.left, title_src.top, title_src.width, title_src.height)
    new = []
    for s in SLIDES:
        sl = prs.slides.add_slide(layout)
        for ph in list(sl.placeholders):
            if ph.placeholder_format.type is not None and "TITLE" in str(ph.placeholder_format.type):
                ph.text_frame.text = s["title"]
                ph.left, ph.top, ph.width, ph.height = title_box
            else:
                ph._element.getparent().remove(ph._element)
        hdr = copy.deepcopy(header_sp)
        sl.shapes._spTree.append(hdr)
        for tnode in hdr.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t"):
            tnode.text = ""
        next(hdr.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t")).text = \
            "Dynamics of Shallow Fault Creep Along the Hayward and Concord Faults"
        path = bd.FIG / s["figure"]
        if not path.exists():
            raise FileNotFoundError(path)
        x, y, w, h = bd.picture_box(path)
        pic = sl.shapes.add_picture(str(path), bd.emu(x), bd.emu(y), bd.emu(w), bd.emu(h))
        pic.name = s["figure"]
        sl.notes_slide.notes_text_frame.text = s["notes"]
        new.append(sl)
    sldIdLst = prs.slides._sldIdLst
    ids = {sl.slide_id: el for sl, el in zip(prs.slides, list(sldIdLst))}
    order = [ids[sl.slide_id] for sl in new]
    for el in list(sldIdLst):
        if el not in order:
            prs.part.drop_rel(el.rId)
        sldIdLst.remove(el)
    for el in order:
        sldIdLst.append(el)
    out = bd.FIG / "evidence_slides_2026-12-09.pptx"
    prs.save(out)
    print("wrote", out, f"({len(order)} slides)")


if __name__ == "__main__":
    main()
