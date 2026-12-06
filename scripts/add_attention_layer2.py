# -*- coding: utf-8 -*-
"""Muc 5.3.3: them ban do attention tang 2 (Hinh 5.5 moi) + doan phan tich; danh so lai Hinh 5.5-5.11 -> 5.6-5.12.
Sua truc tiep file. Chay: python scripts/add_attention_layer2.py "<file.docx>" """
import copy, re, sys
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

sys.stdout.reconfigure(encoding="utf-8")
PATH = sys.argv[1]
FIG = "results/report_figures/vi/attention_layer{}.png"
doc = Document(PATH)
body = doc.element.body


def ptext(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t"), qn("w:instrText")))


# ---- 1. danh so lai Hinh 5.5..5.11 -> +1 (moi doan trong body, ke ca TC; TOC se duoc Word cap nhat lai)
def renumber(p):
    nodes = list(p.iter(qn("w:t"), qn("w:instrText")))
    spans, pos = [], 0
    for n in nodes:
        spans.append((pos, pos + len(n.text or ""), n)); pos += len(n.text or "")
    full = "".join(n.text or "" for n in nodes)
    hits = [m for m in re.finditer(r"Hình 5\.(\d+)", full) if 5 <= int(m.group(1)) <= 11]
    for m in reversed(hits):
        s, e = m.span(1); new = str(int(m.group(1)) + 1)
        for a, b, n in spans:
            if a <= s < b:
                assert e <= b, "so hinh bi tach qua nhieu run"
                n.text = n.text[:s - a] + new + n.text[e - a:]
                break
    return len(hits)

cnt = sum(renumber(p) for p in body.iter(qn("w:p")))
print("da danh so lai", cnt, "cho")

# ---- 2. tim cac doan trong muc 5.3.3
P = doc.paragraphs
h = [i for i, p in enumerate(P) if p.text.strip().startswith("5.3.3") and p.style.name.startswith("Heading")][-1]
img_p, cap_p, txt_p = P[h + 1], P[h + 2], P[h + 3]
assert img_p._p.findall(".//" + qn("a:blip")) and cap_p.text.startswith("Hình 5.4") and txt_p.text.startswith("Ở tầng 1")

# thay anh tang 1 bang ban ve lai (dau phay thap phan tren thang mau)
rid = img_p._p.find(".//" + qn("a:blip")).get(qn("r:embed"))
doc.part.related_parts[rid]._blob = open(FIG.format(1), "rb").read()


def set_text(p, text):
    """giu run dau tien (dinh dang), xoa run con lai, giu nguyen field TC neu co thi xu ly rieng"""
    rs = p._p.findall(qn("w:r"))
    rs[0].find(qn("w:t")).text = text
    rs[0].find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for r in rs[1:]:
        p._p.remove(r)


def set_caption(p, text):
    """caption gom cac run van ban + field TC (fldChar begin/instrText/end). Doi van ban va noi dung TC."""
    rs = p._p.findall(qn("w:r"))
    text_runs = [r for r in rs if r.find(qn("w:t")) is not None]
    text_runs[0].find(qn("w:t")).text = text
    text_runs[0].find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for r in text_runs[1:]:
        p._p.remove(r)
    ins = [x for x in p._p.iter(qn("w:instrText"))]
    for x in ins:
        if x.text and x.text.startswith("Hình"):
            x.text = text


set_caption(cap_p, "Hình 5.4. Attention trung bình (10 seed) ở tầng 1 của Channel-Transformer; trục ngang là kênh được chú ý")
set_text(txt_p, "Ở tầng 1 (Hình 5.4), attention tập trung mạnh vào một vài kênh vùng trán và gần như không phụ thuộc "
         "kênh truy vấn: mọi hàng của bản đồ có dạng gần giống nhau. Hai kênh nổi bật là F3 (0,150) và F4 (0,072), "
         "so với mức đều 1/28 ≈ 0,036. C3 xếp hạng 19 và C4 hạng 26 trên 28 kênh.")

# ---- 3. chen Hinh 5.5 (tang 2) + doan phan tich sau doan tang 1
new_img = copy.deepcopy(img_p._p)
new_cap = copy.deepcopy(cap_p._p)
new_txt = copy.deepcopy(txt_p._p)
new_txt2 = copy.deepcopy(txt_p._p)
txt_p._p.addnext(new_img); new_img.addnext(new_cap); new_cap.addnext(new_txt); new_txt.addnext(new_txt2)

# anh moi: them image part va doi rId, doi id/ten docPr cho khong trung
rid2, _ = doc.part.get_or_add_image(FIG.format(2))
new_img.find(".//" + qn("a:blip")).set(qn("r:embed"), rid2)
ids = [int(x.get("id")) for x in body.iter(qn("wp:docPr"))]
dp = new_img.find(".//" + qn("wp:docPr")); dp.set("id", str(max(ids) + 1)); dp.set("name", "attention_layer2")

set_caption(Paragraph(new_cap, cap_p._parent),
            "Hình 5.5. Attention trung bình (10 seed) ở tầng 2 của Channel-Transformer; trục ngang là kênh được chú ý")
set_text(Paragraph(new_txt, txt_p._parent),
         "Ở tầng 2 (Hình 5.5), phân bố attention phẳng hơn rõ rệt. F3 (0,065) và F4 (0,048) vẫn đứng đầu, "
         "tiếp theo là FC3 (0,040), FC5 (0,039) và F1 (0,038); 23 kênh còn lại chỉ nằm trong khoảng 0,033–0,036, "
         "rất gần mức đều. Trọng số lớn nhất trong ma trận giảm từ 0,164 ở tầng 1 xuống 0,067 ở tầng 2, và entropy "
         "trung bình của mỗi hàng tăng từ 3,20 lên 3,32 nat, sát giá trị cực đại ln 28 ≈ 3,33 của phân bố đều. "
         "Ở mức từng đầu attention, trọng số lớn nhất trung bình giảm từ 0,24 (tầng 1) xuống 0,08 (tầng 2). "
         "C3 xếp hạng 19 và C4 hạng 25.")
set_text(Paragraph(new_txt2, txt_p._parent),
         "Như vậy tầng 2 không tạo ra quan hệ mới giữa các kênh mà chủ yếu lặp lại mẫu của tầng 1 ở dạng yếu hơn: "
         "kênh được chú ý vẫn là F3, F4 và vẫn giống nhau cho mọi kênh truy vấn. Ở cả hai tầng đều không quan sát "
         "được sự tập trung vào vùng vận động C3/C4.")

# thu tu cuoi: doan tang 1, Hinh 5.4, doan tang 2, Hinh 5.5, doan ket luan (tranh khoang trong cuoi trang)
img_p._p.addprevious(txt_p._p)
img_p._p.getnext().addnext(new_txt)          # sau caption Hinh 5.4
new_txt.addnext(new_img); new_img.addnext(new_cap); new_cap.addnext(new_txt2)

# ---- 4. cau tham chieu o doan ket luan
for p in doc.paragraphs:
    if "bản đồ attention ở Hình 5.4 không" in p.text:
        for t in p._p.iter(qn("w:t")):
            if (t.text or "").lstrip().startswith("5.4"):
                t.text = t.text.replace("5.4", "5.4 và Hình 5.5", 1); break
        break
else:
    raise SystemExit("khong thay cau tham chieu Hinh 5.4")

doc.save(PATH)
print("ok")
