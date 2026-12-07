"""Build the AGU 2026 Tule Pond talk deck on the ESNZ template (branch agu2026-talk).

Template: Dani's ESNZ AGU deck (~/Downloads/ESNZ_template_AGU.pptx, 13.33 x 7.5 in). Its title slide (layout
'Photography Navy'), its content layout ('1_Text Only Grey Light', title + running header) and its thank-you slide
(layout 'Sky') are reused; every other template slide is dropped. Figures come from talk_style.OUT_DIR and are
inserted at their own size (they are drawn at slide size), centred under the title. Speaker notes hold the script.

Run:  ~/miniforge3/envs/<env with python-pptx>/bin/python talk_agu2026/build_deck.py [--template PATH] [--out PATH]
"""
import argparse
import copy
import json
import os
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = Path(os.path.expanduser("~/work/proj_TulePond_DISP/figures/AGU26_talk_2026-12-06"))
HEADER = "Predictable slow slip events on the Hayward Fault?"
AREA = dict(x=0.5, y=1.62, w=12.33, h=5.75)          # figure area under the title (in)


def emu(v):
    return int(Inches(v))


def picture_box(path):
    """Size of a figure on the slide: its own size at its dpi, shrunk only if it would not fit the area."""
    from PIL import Image
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (300, 300))[0] or 300
        w, h = im.size[0] / dpi, im.size[1] / dpi
    s = min(1.0, AREA["w"] / w, AREA["h"] / h)
    w, h = w * s, h * s
    return AREA["x"] + (AREA["w"] - w) / 2, AREA["y"] + (AREA["h"] - h) / 2, w, h


def set_text_keep_format(shape, lines):
    """Replace a text frame's paragraphs with `lines`, keeping the first run's formatting of each paragraph."""
    tf = shape.text_frame
    paras = list(tf.paragraphs)
    template_p = paras[0]._p
    for p in paras:
        p._p.getparent().remove(p._p)
    for line in lines:
        p = copy.deepcopy(template_p)
        runs = p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
        for r in runs[1:]:
            p.remove(r)
        for br in p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}br"):
            p.remove(br)
        if runs:
            runs[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = line
        tf._txBody.append(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=os.path.expanduser("~/Downloads/ESNZ_template_AGU.pptx"))
    ap.add_argument("--slides", default=str(HERE / "deck_slides.json"))
    ap.add_argument("--out", default=str(FIG / "TulePond_AGU26_talk.pptx"))
    a = ap.parse_args()
    spec = json.loads(Path(a.slides).read_text())

    prs = Presentation(a.template)
    assert abs(prs.slide_width / 914400 - 13.333) < 0.01 and abs(prs.slide_height / 914400 - 7.5) < 0.01
    slides = list(prs.slides)
    title_slide, content_src, thanks_slide = slides[0], slides[6], slides[-1]
    assert title_slide.slide_layout.name == "Photography Navy", title_slide.slide_layout.name
    assert content_src.slide_layout.name == "1_Text Only Grey Light", content_src.slide_layout.name
    assert thanks_slide.slide_layout.name == "Sky", thanks_slide.slide_layout.name
    layout = content_src.slide_layout
    header_sp = next(sh for sh in content_src.shapes if sh.name == "Footer Placeholder 9")._element
    # the layout's title box spans most of the slide; the template's slides move it to a strip under the header
    title_src = next(sh for sh in content_src.shapes if sh.name == "Title 1")
    title_box = (title_src.left, title_src.top, title_src.width, title_src.height)

    # --- title slide
    t = spec["title"]
    for sh in title_slide.shapes:
        if sh.name == "Title 1":
            set_text_keep_format(sh, [t["title"]])
        elif sh.name == "Content Placeholder 33":
            set_text_keep_format(sh, t["authors"])
        elif sh.name == "Content Placeholder 9":
            set_text_keep_format(sh, [t["email"]])
    title_slide.notes_slide.notes_text_frame.text = t.get("notes", "")

    # --- content slides
    new = []
    for s in spec["content"]:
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
        next(hdr.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}t")).text = HEADER
        if s.get("figure"):
            path = FIG / s["figure"]
            if not path.exists():
                raise FileNotFoundError(path)
            x, y, w, h = picture_box(path)
            pic = sl.shapes.add_picture(str(path), emu(x), emu(y), emu(w), emu(h))
            pic.name = s["figure"]
        if s.get("caption"):
            tb = sl.shapes.add_textbox(emu(0.5), emu(7.0), emu(12.33), emu(0.4))
            tb.text_frame.text = s["caption"]
            tb.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
        sl.notes_slide.notes_text_frame.text = s.get("notes", "")
        new.append(sl)

    # --- thank-you slide
    k = spec["thanks"]
    for sh in thanks_slide.shapes:
        if sh.name in k.get("replace", {}):
            set_text_keep_format(sh, k["replace"][sh.name])
    if k.get("bullets"):
        tb = thanks_slide.shapes.add_textbox(emu(0.32), emu(4.3), emu(7.2), emu(2.4))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, line in enumerate(k["bullets"]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "•  " + line
            p.runs[0].font.size = Pt(18)
            p.space_after = Pt(8)
    thanks_slide.notes_slide.notes_text_frame.text = k.get("notes", "")

    # --- order: title, content (main), thank you, content (backup); drop every other template slide
    sldIdLst = prs.slides._sldIdLst
    ids = {sl.slide_id: el for sl, el in zip(prs.slides, list(sldIdLst))}
    keep_main = [title_slide] + [sl for sl, s in zip(new, spec["content"]) if not s.get("backup")] + [thanks_slide]
    keep_backup = [sl for sl, s in zip(new, spec["content"]) if s.get("backup")]
    order = [ids[sl.slide_id] for sl in keep_main + keep_backup]
    for el in list(sldIdLst):
        if el not in order:
            prs.part.drop_rel(el.rId)
        sldIdLst.remove(el)
    for el in order:
        sldIdLst.append(el)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    prs.save(a.out)
    print("wrote", a.out, f"({len(order)} slides, {len(keep_backup)} backup)")


if __name__ == "__main__":
    main()
