# -*- coding: utf-8 -*-
"""Danh so trang: phan dau (bia, muc luc, danh muc) so La Ma thuong, bia khong hien so;
tu CHUONG 1 danh so 1, 2, 3...  Thay ngat trang truoc CHUONG 1 bang ngat section (trang moi).
Chay: python scripts/page_numbers_from_ch1.py "<file.docx>"   (sua truc tiep file)"""
import copy, sys
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

sys.stdout.reconfigure(encoding="utf-8")
PATH = sys.argv[1]
doc = Document(PATH)
assert len(doc.sections) == 1, "file da co nhieu section"

P = doc.paragraphs
i1 = next(i for i, p in enumerate(P) if p.text.strip().startswith("CHƯƠNG 1") and p.style.name.startswith("Heading"))
prev = P[i1 - 1]
brs = prev._p.findall(".//" + qn("w:br"))
assert prev.text.strip() == "" and len(brs) == 1 and brs[0].get(qn("w:type")) == "page", "khong thay ngat trang truoc CHUONG 1"
r = brs[0].getparent(); r.getparent().remove(r)          # bo ngat trang: ngat section se sang trang moi

final = doc.sections[0]._sectPr                           # sectPr cuoi body -> section noi dung chinh
front = copy.deepcopy(final)                              # section phan dau: giu nguyen footer, titlePg (bia khong so)


def set_pgnum(sect, **attrs):
    pg = sect.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        # pgNumType dung sau pgMar/paperSrc... chen truoc cols neu co de dung thu tu schema
        cols = sect.find(qn("w:cols"))
        (cols.addprevious(pg) if cols is not None else sect.append(pg))
    for k, v in attrs.items():
        pg.set(qn(f"w:{k}"), v)


set_pgnum(front, fmt="lowerRoman", start="1")
t = front.find(qn("w:type"))
if t is not None:
    front.remove(t)
ppr = prev._p.get_or_add_pPr()
ppr.append(front)

# section chinh: so A Rap bat dau tu 1, trang dau (CHUONG 1) co hien so
set_pgnum(final, fmt="decimal", start="1")
tp = final.find(qn("w:titlePg"))
if tp is not None:
    final.remove(tp)
typ = final.find(qn("w:type"))
if typ is None:
    typ = OxmlElement("w:type"); final.insert(0, typ)
typ.set(qn("w:val"), "nextPage")

doc.save(PATH)
d2 = Document(PATH)
print("so section:", len(d2.sections))
for k, s in enumerate(d2.sections):
    x = s._sectPr
    pg = x.find(qn("w:pgNumType"))
    print(k, dict(pg.attrib) if pg is not None else None, "titlePg" if x.find(qn("w:titlePg")) is not None else "")
