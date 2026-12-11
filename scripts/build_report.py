"""Markdown raporu .docx'e derler (başlık sayfası, başlıklar, paragraflar, listeler, tablolar, kod, şekiller).

Kullanım: uv run python scripts/build_report.py docs/raporlar/rapor3.md
  - '<!-- INCLUDE x.md -->' satırları aynı klasördeki x.md içeriğiyle değiştirilir (yoksa atlanır).
  - Önce test özeti üretilir (docs/raporlar/testler.md).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FONT = "Times New Roman"


def test_summary(out: Path) -> None:
    """pytest'i çalıştırıp dosya bazında test sayısı ve sonucunu yazar."""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider"], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    rows: dict[str, list[int]] = {}
    for line in r.stdout.splitlines():
        m = re.match(r"(PASSED|FAILED|ERROR) tests/(\w+)\.py::", line)
        if m:
            d = rows.setdefault(m.group(2), [0, 0])
            d[0 if m.group(1) == "PASSED" else 1] += 1
    tail = [l for l in r.stdout.splitlines() if " passed" in l or " failed" in l]
    desc = {
        "test_config": "Deney kataloğu: her deneyin kaynağı var, kimlikler tam, çevirme yalnız Y1a'da",
        "test_data": "EXIF yönü, manifest sütunları ve etiketleri, değişen/eklenen dosyanın yakalanması",
        "test_audit": "Fotoğraf istatistiklerinin doğruluğu",
        "test_splits": "Her görüntü tekrar başına bir kez test edilir; her katta 2 sağlam; deterministik; grup bütünlüğü",
        "test_roi": "Kör dışa aktarımda etiket sızmaz; kare kırpma; IoU; dağınık sayfada saat bulma; boş sayfada 'bulunamadı'",
        "test_preprocess": "P0–P3 boyutları; aydınlatma eğiminin giderilmesi; parlaklığa duyarsız ikili görüntü; geçersiz girdiler",
        "test_metrics": "Çoğunluk sınıfı referansı (doğruluk 39/49, MCC 0); sklearn ile tutarlılık; Wilson; bootstrap; permütasyon",
        "test_evaluate": "Koşucu sözleşmesi; test etiketleri kola verilmez; 'analiz edilemedi' sayılır",
        "test_features_handcrafted": "Kusursuz saat geometrisi; eksik rakamda açısal boşluk; akrep-yelkovan açısı; NaN güvenliği",
        "test_models_classic": "Ölçekleyici yalnız eğitimden öğrenir; iç CV tohumlu; SMOTE hattı",
        "test_augment": "Çevirme/büyük döndürme yok; saat çerçevede kalır; tohumlu; artırılmış kopyalar yalnız eğitimden",
        "test_features_deep": "Gövde öznitelik boyutları; deterministik; önbellek anahtarı",
        "test_yolo_arms": "Kutu → görüntü skoru kuralı; veri seti yapısı; çevirme yalnız Y1a'da; Ultralytics anahtarları; GPU bellek düşüşü",
        "test_models_finetune": "Gövde donuk; ikinci aşamada yalnız son bloklar açılır; focal=BCE (γ=0); duman testi",
        "test_ablation": "Saat maskeleme; topluluk ortak tekrarlar; karşılaştırma antisimetrik",
        "test_explain": "Grad-CAM boyut/aralık/determinizm; kutu içi enerji; öznitelik önemi",
        "test_predict": "Boş/siyah girdide 'analiz edilemedi'; olasılık [0,1]; bantlar; uyarı metni; dedektör yedeği",
        "test_api": "FastAPI uç noktaları (/health, /model-info, /analyze), Mobil PWA (/mobile, manifest, sw.js) ve kalite reddi",
    }
    lines = ["| Test dosyası | Doğrulanan davranış | Geçen | Kalan |", "|---|---|---|---|"]
    for k in desc:
        if k in rows:
            lines.append(f"| {k}.py | {desc[k]} | {rows[k][0]} | {rows[k][1]} |")
    total_p, total_f = sum(v[0] for v in rows.values()), sum(v[1] for v in rows.values())
    lines += ["", f"Toplam: **{total_p} test geçti, {total_f} başarısız** (`uv run pytest`; ağ/GPU gerektiren "
              f"`slow` testleri hariç). Ham çıktı: {tail[-1].strip(' =') if tail else '-'}."]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _set_cell_bg(cell, hex_color: str) -> None:
    tc = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"), shd.set(qn("w:color"), "auto"), shd.set(qn("w:fill"), hex_color)
    tc.append(shd)


def _inline(par, text: str, size: float | None = None, italic: bool = False) -> None:
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = par.add_run(part[2:-2].replace("`", "")); r.bold = True
        elif part.startswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        elif part.startswith("*"):
            r = par.add_run(part[1:-1]); r.italic = True
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)
        if italic:
            r.italic = True


def build(md_path: Path) -> Path:
    base = md_path.parent
    text = md_path.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        _, fm, text = text.split("---", 2)
        meta = yaml.safe_load(fm)

    def include(m):
        f = base / m.group(1)
        return f.read_text(encoding="utf-8") if f.exists() else ""
    text = re.sub(r"<!-- INCLUDE (\S+) -->", include, text)

    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.5))
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.15
    for lvl, size in ((1, 15), (2, 13), (3, 11.5)):
        h = doc.styles[f"Heading {lvl}"]
        h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
        h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(12 if lvl == 1 else 8), Pt(4)
        h.paragraph_format.keep_with_next = True

    # kapak
    if meta:
        for _ in range(5):
            doc.add_paragraph()
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _inline(p, meta.get("kurum", ""), 12)
        for _ in range(3):
            doc.add_paragraph()
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(meta["baslik"]); r.bold, r.font.size = True, Pt(20)
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(meta.get("alt_baslik", "")); r.font.size = Pt(13)
        for _ in range(6):
            doc.add_paragraph()
        for k, lab in (("ogrenci", "Öğrenci"), ("danisman", "Danışman"), ("tarih", "Teslim tarihi")):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(f"{lab}: "); r.bold, r.font.size = True, Pt(12)
            r = p.add_run(str(meta.get(k, ""))); r.font.size = Pt(12)
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    lines = text.split("\n")
    i, list_mode = 0, None
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("```"):
                j += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            for k, code in enumerate(lines[i + 1:j]):
                r = p.add_run(code); r.font.name, r.font.size = "Consolas", Pt(8.5)
                r.element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
                if k < j - i - 2:
                    r.add_break()
            i = j + 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-| :]+\|$", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| :]+\|$", lines[i].strip()):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            ncol = len(rows[0])
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            lens = [max(7 if ncol >= 7 else 4, min(24 if ncol >= 7 else 60, max(len(re.sub(r"[*`]", "", r[c])) if c < len(r) else 0 for r in rows)))
                    for c in range(ncol)]
            w_cm = [16.0 * L / sum(lens) for L in lens]
            small = [i for i, w in enumerate(w_cm) if w < 1.6]
            if ncol <= 6 and small and len(small) < ncol:
                spare = sum(w for i, w in enumerate(w_cm) if i not in small)
                need = 16.0 - 1.6 * len(small)
                w_cm = [1.6 if i in small else w * need / spare for i, w in enumerate(w_cm)]
            widths = [Cm(w) for w in w_cm]
            fs = 8 if ncol >= 7 else 9.5
            for c_i, w in enumerate(widths):
                t.columns[c_i].width = w  # LibreOffice genişliği tblGrid'den okur
            for r_i, row in enumerate(rows):
                tr_pr = t.rows[r_i]._tr.get_or_add_trPr()
                cant_split = OxmlElement("w:cantSplit")
                tr_pr.append(cant_split)
                if r_i == 0:
                    repeat_header = OxmlElement("w:tblHeader")
                    repeat_header.set(qn("w:val"), "true")
                    tr_pr.append(repeat_header)
                for c_i in range(ncol):
                    cell = t.cell(r_i, c_i)
                    cell.width = widths[c_i]
                    cell.text = ""
                    _inline(cell.paragraphs[0], row[c_i] if c_i < len(row) else "", fs)
                    if r_i == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
                        _set_cell_bg(cell, "DCE6F1")
            doc.add_paragraph()
            continue
        m = re.match(r"!\[(.*)\]\((.+)\)", ln)
        if m:
            img = base / m.group(2)
            if img.exists():
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                widths_cm = {"mobil": 4.2, "akis": 8.0, "roc": 10.5, "karisiklik": 11.0, "model_karsilastirma": 14.0,
                             "kamera": 12.0, "denetim_v2": 13.0, "gantt": 13.0, "mimari": 15.0,
                             "overfit": 13.0, "oturumlar": 15.0, "f_cm_izgara": 14.0, "f_metrik_isi": 11.5, "f_auc_ga": 9.5,
                             "f_aile": 11.0, "f_pr_": 15.5, "f_kalibrasyon": 14.5, "f_esik": 15.0, "f_olasilik": 14.5,
                             "f_delta": 15.0, "f_yuk": 14.0, "f_ablasyon": 15.5, "f_veri": 13.5,
                             "f_onisleme": 15.0, "f_artirma": 14.0}
                w_cm = next((w for k, w in widths_cm.items() if k in img.name), 16.0)
                p.add_run().add_picture(str(img), width=Cm(w_cm))
                c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _inline(c, m.group(1), 9, italic=True)
            i += 1
            continue
        if ln.startswith("#"):
            lvl = len(ln) - len(ln.lstrip("#"))
            doc.add_heading(ln.lstrip("#").strip(), level=min(lvl, 3))
        elif ln.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            _inline(p, ln[2:], 10, italic=True)
        elif re.match(r"^\s*- ", ln):
            indent = (len(ln) - len(ln.lstrip())) // 2
            p = doc.add_paragraph(style="List Bullet" if indent == 0 else "List Bullet 2")
            _inline(p, ln.strip()[2:])
        elif re.match(r"^\d+\. ", ln):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            num, rest = ln.split(". ", 1)
            p.add_run(f"{num}.\t")
            _inline(p, rest)
        elif ln.strip() and not ln.startswith("<!--"):
            _inline(doc.add_paragraph(), ln)
        i += 1
    # sayfa numarası
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); run._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; run._r.append(e)
    out = md_path.with_suffix(".docx")
    doc.save(out)
    return out


if __name__ == "__main__":
    md = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs/raporlar/rapor3.md")
    if "--no-tests" not in sys.argv:
        test_summary(md.parent / "testler.md")
    print(build(md))
