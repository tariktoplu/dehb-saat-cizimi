"""BSM 401 Tasarım mavi ciltli raporu: docs/raporlar/mavi_kaynak.md -> Sakarya Üniversitesi şablonuyla docx + pdf.

Kullanım:  uv run python scripts/build_mavi_rapor.py [--sablon yol.docx]
Şablon: BSM498_Sablon_201611.docx (kapak, jüri sayfası, önsöz, listeler, özet ve bölüm stilleri şablondan gelir).
İçindekiler / şekil ve tablo listelerinin sayfa numaraları PDF'ten okunarak ikinci geçişte doldurulur.
"""
import copy
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
RAP = ROOT / "docs" / "raporlar"
SABLON = Path.home() / "İndirilenler" / "BSM498_Sablon_201611.docx"
OUT = RAP / "mavi_rapor.docx"

# ---- Kapakta doldurulacak bilgiler (eksikse köşeli parantezli bırakılır) ----
OGRENCI_NO = "G231210010"
OGRENCI = "Tarık TOPLU"
DANISMAN = "Doç. Dr. Muhammed Fatih ADAK"
DONEM = "2026-2027 Güz Dönemi"
BASLIK = ["SAAT ÇİZİMLERİNİN GÖRÜNTÜ", "İŞLEME İLE ANALİZİ:", "DEHB İÇİN KARAR DESTEK PROTOTİPİ"]
BASLIK_TEK = "Saat Çizimlerinin Görüntü İşleme ile Analizi: DEHB İçin Karar Destek Prototipi"

ONSOZ = [
    "Bu çalışma, BSM 401 Bilgisayar Mühendisliği Tasarımı dersi kapsamında, çocuk saat çizimlerinin fotoğraflarından Dikkat Eksikliği ve Hiperaktivite Bozukluğu (DEHB) ile sağlam çizimleri ayırt etmeye yönelik bir karar destek prototipinin geliştirilmesini ve değerlendirilmesini kapsamaktadır. Çalışmanın önemli bir bölümü, küçük bir veri setinde sonuçların ne ölçüde gerçek bir işarete, ne ölçüde fotoğrafın çekilme koşullarına dayandığını denetleyen ölçüm hattının kurulmasına ayrılmıştır; bu nedenle rapor, yüksek bir başarım iddiasından çok ölçümün güvenilirliğine odaklanmaktadır.",
    "Çalışma boyunca bilgi, deneyim, veri ve yöntem desteğini esirgemeyen danışmanım Doç. Dr. Muhammed Fatih ADAK'a ve grubunun YOLO tabanlı DEHB çalışmasını yöntem karşılaştırmasına açan katkısına teşekkür ederim. Dersin yürütücülerine, dönem boyunca geri bildirim veren arkadaşlarıma ve çalışma süresince desteklerini hiç eksik etmeyen aileme de teşekkür ederim.",
    "Aralık 2026",
]
OZET = [
    "Bu çalışmada, çocukların kâğıt üzerine çizdiği saat çizimlerinin telefon fotoğraflarından DEHB ve sağlam çizimleri ayırt etmeye çalışan, uzman değerlendirmesini destekleyen bir karar destek prototipi geliştirilmiştir. Sistem tanı koymamakta, yalnızca bir risk skoru ve düşük, belirsiz veya yüksek bandı üretmekte, geçersiz görüntüde skor yerine analiz edilemedi yanıtı vermektedir.",
    "Veri seti 49 telefon fotoğrafından (39 DEHB, 10 sağlam) oluşmuştur. Saat bölgesi bulunmuş, aydınlatma düzeltmeli ön işleme ve veri artırma uygulanmış; el yapımı geometrik ve doku öznitelikleri, ön eğitimli evrişimli sinir ağı öznitelikleri, ince ayar, danışmanın YOLO11 yöntemi ve topluluk modelleri aynı tekrarlı tabakalı 5-kat × 10 tekrar çapraz doğrulama bölmelerinde karşılaştırılmıştır. Eşik, ön işleme ve artırma gibi öğrenilen adımlar yalnızca eğitim kısmından öğrenilmiş; sızıntıya karşı etiket permütasyonu, çift dışarıda bırakma, taze tohum ve oturumlar arası denetimler yapılmıştır.",
    "En yüksek çapraz doğrulama skoru dört modelin ortalamasını alan topluluklarda görülmüştür (ROC-AUC 0,909; üretim modeli için 0,890). Ancak DEHB çizimleri ile sağlam çizimlerin bir bölümü farklı günlerde çekildiğinden, saati hiç görmeyen kontrol modeli 0,945 ROC-AUC almış ve hiçbir saat modeli onu geçememiştir; bu nedenle sonuçlar saatten ayırt etme kanıtı olarak sunulmamıştır. Üretim modeli CPU'da yaklaşık 0,9 saniyede yanıt veren bir sunucuda yayımlanmış ve telefona kurulabilen bir web uygulaması olarak her ağdan erişilebilir kılınmıştır. Raporda ayrıca mühendislik standartları, değişiklik yönetimi ve ticarileşme planı verilmiştir.",
]
ANAHTAR = "Anahtar kelimeler: Saat Çizimi Testi, DEHB, Görüntü İşleme, Derin Öznitelik, Karar Destek Sistemi, Mobil Uygulama"
OZGECMIS = ("Tarık Toplu, 16.09.2005 tarihinde Milas'ta doğdu. 2023 yılında Sakarya Üniversitesi Bilgisayar ve Bilişim Bilimleri Fakültesi Bilgisayar Mühendisliği Bölümü'nde lisans eğitimine başladı. "
            "Temmuz–Eylül 2025'te QWorld'de uzaktan araştırma stajyeri olarak Next.js, Python ve Qiskit kuantum benzetimini birleştiren gerçek zamanlı çok oyunculu bir uygulama geliştirdi ve açık kaynak olarak yayımladı. "
            "Temmuz–Ağustos 2026'da Chinar Quantum AI'da kuantum makine öğrenmesi araştırma stajyeri olarak, azınlık saldırı sınıfları için sentetik ağ akış verisi üreten hibrit kuantum-klasik bir Wasserstein GAN'ın (QWGAN-GP) geliştirilmesine katıldı. "
            "Ağustos–Eylül 2026'da SOOS Teknoloji'de bilgisayarlı görü stajyeri olarak kayıtlı video ve RTSP akışları için OpenCV ön işlemeli, ONNX tabanlı OCR ve çok kareli oylamalı bir plaka tanıma hattı ile nesne takibi ve sanal çizgi geçiş algılama modüllerini geliştirdi.")
SIMGELER = [
    ("A0–A6", "Veri artırma rejimleri"), ("AP", "Ortalama kesinlik (average precision)"), ("API", "Uygulama programlama arayüzü"),
    ("AUC", "ROC eğrisi altında kalan alan"), ("Brier", "Olasılık tahmininin karesel hata skoru"),
    ("CDT", "Saat Çizimi Testi (Clock Drawing Test)"), ("CLAHE", "Sınırlı kontrastlı uyarlamalı histogram eşitleme"),
    ("CNN", "Evrişimli sinir ağı"), ("CPU", "Merkezi işlem birimi"), ("DEHB", "Dikkat Eksikliği ve Hiperaktivite Bozukluğu"),
    ("E1–E7", "Topluluk (ensemble) modelleri"), ("ECE", "Beklenen kalibrasyon hatası"),
    ("F1", "Kesinlik ve duyarlılığın harmonik ortalaması"), ("F1–F33", "Donmuş CNN öznitelikli model kolları"),
    ("GA", "Güven aralığı"), ("GPU", "Grafik işlem birimi"), ("H1–H15", "El yapımı öznitelikli model kolları"),
    ("K0–K5", "Kontrol modelleri (çoğunluk, kör istatistik, maskeli sayfa, permütasyon)"), ("KVKK", "Kişisel Verilerin Korunması Kanunu"),
    ("LPOCV", "Çift dışarıda bırakma çapraz doğrulaması"), ("LR", "Lojistik regresyon"), ("MCC", "Matthews korelasyon katsayısı"),
    ("OOF", "Kat dışı (out-of-fold) tahmin"), ("P0–P4", "Ön işleme türleri"), ("PCA", "Temel bileşen analizi"),
    ("PR", "Kesinlik–duyarlılık"), ("PWA", "Aşamalı web uygulaması"), ("R0–R2", "Saat bölgesi kaynakları"),
    ("RF", "Rastgele orman"), ("ROC", "Alıcı işletim karakteristiği"), ("SVM", "Destek vektör makinesi"),
    ("T1–T4", "İnce ayar model kolları"), ("TTA", "Test zamanı artırma"), ("VPS", "Sanal özel sunucu"),
    ("Y1a–Y2", "YOLO11 tabanlı model kolları"), ("YOLO", "Tek geçişli nesne tanıma ağı"),
]
TR_UP = str.maketrans("iı", "İI")
LOC = {0: "da", 1: "de", 2: "de", 3: "te", 4: "te", 5: "te", 6: "da", 7: "de", 8: "de", 9: "da"}
SMALL = {"ve", "ile", "için", "veya", "de", "da", "ki", "mi", "bir", "ya"}


def tr_upper(s):
    return s.translate(TR_UP).upper()


def tr_title(s):
    out = []
    for w in s.split(" "):
        core = w.lstrip("(")
        if not core or core.lower() in SMALL or "`" in w or any(c.isupper() for c in core[1:]) or any(c.isdigit() for c in core):
            out.append(w)
        else:
            lead = w[: len(w) - len(core)]
            out.append(lead + tr_upper(core[0]) + core[1:])
    return " ".join(out)


def roman(n):
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    r = ""
    for v, s in vals:
        while n >= v:
            r += s
            n -= v
    return r


# ----------------------------------------------------------------- kaynağı ayrıştır
def parse(md):
    lines = md.split("\n")
    blocks, i = [], 0
    para = []

    def flush():
        if para:
            blocks.append(("p", " ".join(x.strip() for x in para)))
            para.clear()

    while i < len(lines):
        l = lines[i]
        s = l.strip()
        if s.startswith("```"):
            flush()
            i += 1
            code = []
            while not lines[i].strip().startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            blocks.append(("code", code))
        elif not s or s.startswith("<!--") or s == "---":
            flush()
        elif s.startswith("@@"):
            flush()
            blocks.append(("at", s[2:]))
        elif s.startswith("# "):
            flush(); blocks.append(("h1", s[2:].strip()))
        elif s.startswith("## "):
            flush(); blocks.append(("h2", s[3:].strip()))
        elif s.startswith("### "):
            flush(); blocks.append(("h3", s[4:].strip()))
        elif s.startswith("!["):
            flush()
            m = re.match(r"!\[\{\{F:(\w+)\}\}\.\s*(.*)\]\((.+?)\)$", s)
            blocks.append(("fig", m[1], m[2], m[3]))
        elif re.match(r"^\*\*\{\{T:(\w+)\}\}\.\*\*", s):
            flush()
            m = re.match(r"^\*\*\{\{T:(\w+)\}\}\.\*\*\s*(.*)$", s)
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("|"):
                rows = []
                while j < len(lines) and lines[j].strip().startswith("|"):
                    row = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r":?-{2,}:?", c) for c in row):
                        rows.append(row)
                    j += 1
                blocks.append(("tbl", m[1], m[2], rows))
                i = j - 1
            else:
                para.append(s)
        elif s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in row):
                    rows.append(row)
                i += 1
            i -= 1
            blocks.append(("tbl", None, None, rows))
        elif re.match(r"^[-*] ", s):
            flush()
            items = []
            while i < len(lines) and re.match(r"^\s*[-*] ", lines[i]):
                items.append(re.sub(r"^\s*[-*] ", "", lines[i]).strip())
                i += 1
            i -= 1
            blocks.append(("ul", items))
        elif re.match(r"^\d+\. ", s):
            flush()
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\. ", lines[i]):
                items.append(re.sub(r"^\s*\d+\. ", "", lines[i]).strip())
                i += 1
            i -= 1
            blocks.append(("ol", items))
        elif s.startswith(">"):
            flush(); blocks.append(("quote", s.lstrip("> ").strip()))
        else:
            para.append(s)
        i += 1
    flush()
    return blocks


def number_blocks(blocks):
    """Şekil/tablo numaraları bölüm.sıra; başlık numaraları; içindekiler girdileri."""
    num = {"T": {}, "F": {}}
    cnt = {"T": 0, "F": 0}
    c = s = u = 0
    toc, figs, tabs = [], [], []
    for b in blocks:
        k = b[0]
        if k == "h1":
            c += 1; s = u = 0; cnt = {"T": 0, "F": 0}
            toc.append((1, f"BÖLÜM {c}.", tr_upper(b[1])))
        elif k == "h2":
            s += 1; u = 0
            toc.append((2, f"{c}.{s}.", tr_title(b[1])))
        elif k == "h3":
            u += 1
            toc.append((3, f"{c}.{s}.{u}.", b[1]))
        elif k == "at":
            toc.append((0, "", b[1]))
            if b[1].startswith("EK "):
                c = b[1][3]; cnt = {"T": 0, "F": 0}
        elif k == "fig":
            cnt["F"] += 1
            num["F"][b[1]] = f"{c}.{cnt['F']}"
            figs.append((f"Şekil {c}.{cnt['F']}.", b[2]))
        elif k == "tbl" and b[1]:
            cnt["T"] += 1
            num["T"][b[1]] = f"{c}.{cnt['T']}"
            tabs.append((f"Tablo {c}.{cnt['T']}.", b[2]))
    return num, toc, figs, tabs


def make_resolver(num):
    def suffix(n):
        last = int(n.split(".")[-1])
        return "da" if last % 100 == 10 else LOC[last % 10]

    def rep_s(m):
        n = num[m[1]].get(m[2])
        if n is None:
            raise KeyError(m[0])
        base = suffix(n)
        ext = m[3] or ""
        # da/de/ta/te + n/ki
        if ext == "n":
            base = {"da": "dan", "de": "den", "ta": "tan", "te": "ten"}[base]
        elif ext == "ki":
            base += "ki"
        return f"{'Tablo' if m[1] == 'T' else 'Şekil'} {n}'{base}"

    def rep(m):
        n = num[m[1]].get(m[2])
        if n is None:
            raise KeyError(m[0])
        return f"{'Tablo' if m[1] == 'T' else 'Şekil'} {n}"

    def resolve(t):
        t = re.sub(r"\{\{([TF]):(\w+)\}\}'(?:de|da|te|ta)(n|ki)?", rep_s, t)
        return re.sub(r"\{\{([TF]):(\w+)\}\}", rep, t)
    return resolve


# ----------------------------------------------------------------- docx yardımcıları
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\n]+?\*(?![\w*]))")


def add_runs(p, text, size=None, bold=False, italic=False):
    for part in INLINE.split(text):
        if not part:
            continue
        b, it, code = bold, italic, False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, code = part[1:-1], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, it = part[1:-1], True
        r = p.add_run(part)
        r.bold = b or None
        r.italic = it or None
        if code:
            r.font.name = "Courier New"
            r._r.rPr.rFonts.set(qn("w:hAnsi"), "Courier New")
            r.font.size = Pt((size or 12) - 1.5)
        elif size:
            r.font.size = Pt(size)
    return p


def pformat(p, before=None, after=None, left=None, first=None, keep_next=False, align=None, line=None, page_break=False):
    f = p.paragraph_format
    if before is not None: f.space_before = Pt(before)
    if after is not None: f.space_after = Pt(after)
    if left is not None: f.left_indent = Cm(left)
    if first is not None: f.first_line_indent = Cm(first)
    if keep_next: f.keep_with_next = True
    if align is not None: p.alignment = align
    if line is not None: f.line_spacing = line
    if page_break: f.page_break_before = True


def set_cell_borders(tbl):
    pr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "auto")
        b.append(e)
    pr.append(b)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); pr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 25), ("left", 60), ("bottom", 25), ("right", 60)):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(w)); e.set(qn("w:type"), "dxa"); mar.append(e)
    pr.append(mar)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def plain(t):
    return re.sub(r"[*`]", "", t)


# ----------------------------------------------------------------- gövde
class Builder:
    def __init__(self, doc, anchor, resolve, num):
        self.doc, self.anchor, self.resolve, self.num = doc, anchor, resolve, num
        self.chapter = 0
        self.after_heading = False
        self.first_para = True

    def put(self, el):
        self.anchor.addprevious(el)

    def para(self, text, style="Ana_Paragraf_Yazi_Stili_Sau", **kw):
        p = self.doc.add_paragraph(style=style)
        add_runs(p, self.resolve(text), size=kw.pop("size", None), bold=kw.pop("bold", False), italic=kw.pop("italic", False))
        pformat(p, **kw)
        self.put(p._p)
        return p

    def heading(self, kind, text):
        if kind == "h1":
            self.chapter += 1
            p = self.doc.add_paragraph(style="Heading 1")
            p.add_run(tr_upper(text))
            pformat(p, before=0, after=24, page_break=True, keep_next=True, align=WD_ALIGN_PARAGRAPH.LEFT)
        elif kind == "h2":
            p = self.doc.add_paragraph(style="Alt_Baslık_Sau")
            p.add_run(tr_title(text))
            pformat(p, before=14, after=8, keep_next=True)
        else:
            p = self.doc.add_paragraph(style="Ikincil_Alt_Baslik_Sau")
            add_runs(p, text)
            pformat(p, before=10, after=6, keep_next=True)
        self.put(p._p)
        self.after_heading = True

    def body(self, text):
        style = "Bolum_Ilk_Paragraf_Sau" if self.after_heading else "Ana_Paragraf_Yazi_Stili_Sau"
        self.para(text, style=style, after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        self.after_heading = False

    def bullets(self, items, ordered):
        for k, it in enumerate(items, 1):
            p = self.doc.add_paragraph(style="Ana_Paragraf_Yazi_Stili_Sau")
            add_runs(p, (f"{k}.\t" if ordered else "•\t") + self.resolve(it))
            pformat(p, left=0.9, first=-0.6, after=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
            self.put(p._p)
        self.after_heading = False

    def code(self, lines):
        wrapped = []
        for l in lines:
            if len(l) <= 86:
                wrapped.append(l)
            else:
                ind = len(l) - len(l.lstrip())
                wrapped += textwrap.wrap(l, 86, subsequent_indent=" " * (ind + 4), break_long_words=False, break_on_hyphens=False) or [""]
        p = self.doc.add_paragraph(style="Ana_Paragraf_Yazi_Stili_Sau")
        for n, l in enumerate(wrapped):
            r = p.add_run(l)
            r.font.name = "Courier New"; r._r.rPr.rFonts.set(qn("w:hAnsi"), "Courier New"); r.font.size = Pt(8)
            if n < len(wrapped) - 1:
                r.add_break()
        pformat(p, left=0.2, after=10, line=1.0, align=WD_ALIGN_PARAGRAPH.LEFT)
        pPr = p._p.get_or_add_pPr()
        sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "F2F2F2")
        pPr.append(sh)
        self.put(p._p)
        self.after_heading = False

    def figure(self, key, caption, path):
        from PIL import Image
        f = RAP / path
        with Image.open(f) as im:
            w, h = im.size
        want = {"mobil": 5.0, "akis": 10.0}
        width = next((v for k, v in want.items() if k in f.name), 14.0)
        width = min(width, 17.0 * w / h)
        p = self.doc.add_paragraph(style="Ana_Paragraf_Yazi_Stili_Sau")
        p.add_run().add_picture(str(f), width=Cm(width))
        pformat(p, before=6, after=2, keep_next=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0)
        self.put(p._p)
        self.para(f"Şekil {self.num['F'][key]}. {caption}", style="Caption", after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
        self.after_heading = False

    def table(self, key, caption, rows):
        if key:
            c = self.para(f"Tablo {self.num['T'][key]}. {caption}", style="Caption", before=6, after=4, keep_next=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        fs = 10 if ncol <= 4 else 9 if ncol <= 7 else 7.5
        lens = [max(len(plain(r[j])) for r in rows) for j in range(ncol)]
        wts = [max(5, min(l, 48)) ** 0.85 for l in lens]
        total = 14.5
        minw = [max(len(tok) for r in rows for tok in plain(r[j]).split() or [""]) * 0.19 * fs / 9 + 0.3 for j in range(ncol)]
        ws = [max(minw[j], total * wts[j] / sum(wts)) for j in range(ncol)]
        sc = total / sum(ws)
        ws = [w * sc for w in ws]
        t = self.doc.add_table(rows=len(rows), cols=ncol)
        t.autofit = False
        for j in range(ncol):
            t.columns[j].width = Cm(ws[j])
        set_cell_borders(t)
        t.alignment = 1
        for i, r in enumerate(rows):
            tr = t.rows[i]
            trPr = tr._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); trPr.append(cs)
            if i == 0:
                th = OxmlElement("w:tblHeader"); trPr.append(th)
            for j in range(ncol):
                cell = tr.cells[j]
                cell.width = Cm(ws[j])
                p = cell.paragraphs[0]
                txt = self.resolve(r[j])
                add_runs(p, txt, size=fs, bold=(i == 0))
                short = len(plain(txt)) <= 16
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (i == 0 or short) else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                if i == 0:
                    shade(cell, "D9D9D9")
        self.put(t._tbl)
        sp = self.doc.add_paragraph(style="Ana_Paragraf_Yazi_Stili_Sau")
        pformat(sp, after=6, line=1.0)
        self.put(sp._p)
        self.after_heading = False


# ----------------------------------------------------------------- şablon doldurma
W_R = qn("w:r")


def drop_drawings(el):
    for tag in ("mc:AlternateContent", "w:drawing", "w:pict", "w:object"):
        pass
    for r in list(el.iter(W_R)):
        for ch in list(r):
            if ch.tag in ("{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent", qn("w:drawing"), qn("w:pict"), qn("w:object")):
                r.remove(ch)


def set_text(p, lines):
    """Paragrafın ilk metin koşusunun biçimini koruyup yerine satırları yazar."""
    runs = [r for r in p.findall(qn("w:r"))]
    first = next((r for r in runs if r.find(qn("w:t")) is not None), None)
    proto = copy.deepcopy(first.find(qn("w:rPr"))) if first is not None and first.find(qn("w:rPr")) is not None else None
    keep = []
    for r in runs:
        if r.find(qn("w:br")) is not None and r.find(qn("w:br")).get(qn("w:type")) == "page":
            keep.append(r)
            continue
        p.remove(r)
    r = OxmlElement("w:r")
    if proto is not None:
        r.append(proto)
    for i, line in enumerate(lines if isinstance(lines, list) else [lines]):
        if i:
            r.append(OxmlElement("w:br"))
        t = OxmlElement("w:t"); t.text = line; t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(t)
    if keep:
        keep[0].addprevious(r)
    else:
        p.append(r)


def cell_set(tc, text):
    ps = tc.findall(qn("w:p"))
    for extra in ps[1:]:
        tc.remove(extra)
    set_text(ps[0], text)


def clone_after(el, n=1):
    out = []
    cur = el
    for _ in range(n):
        c = copy.deepcopy(el)
        cur.addnext(c)
        cur = c
        out.append(c)
    return out


def fill_front(doc, toc, figs, tabs, pages):
    body = doc.element.body
    els = list(body.iterchildren())
    for e in els[:110] + els[261:296]:
        if e.tag in (qn("w:p"), qn("w:tbl")):
            drop_drawings(e)
    # kapak
    set_text(els[10], "BSM 401 TASARIM")
    set_text(els[18], BASLIK)
    set_text(els[19], "")
    set_text(els[20], f"{OGRENCI_NO} - {OGRENCI}")
    body.remove(els[21]); body.remove(els[22])
    tc = els[24].findall(".//" + qn("w:tc"))
    cell_set(tc[0], ["Fakülte Anabilim Dalı", "Proje Danışmanı"])
    cell_set(tc[2], ["BİLGİSAYAR MÜHENDİSLİĞİ", DANISMAN])
    set_text(els[32], DONEM)
    # iç kapak
    set_text(els[45], BASLIK)
    set_text(els[51], "BSM 401 - TASARIM")
    set_text(els[53], OGRENCI)
    set_text(els[62], "Bu proje …… / …… / 2026 tarihinde danışman tarafından değerlendirilmek üzere teslim edilmiştir.")
    jt = els[65].findall(".//" + qn("w:tc"))
    cell_set(jt[3], "……………….")
    cell_set(jt[6], "Proje Danışmanı")
    for k in (4, 5, 7, 8):
        cell_set(jt[k], "")
    # önsöz
    set_text(els[70], ONSOZ[0])
    prev = els[70]
    for t in ONSOZ[1:]:
        c = copy.deepcopy(els[70]); set_text(c, t); prev.addnext(c); prev = c
    # özet
    set_text(els[104], ANAHTAR)
    set_text(els[106], OZET[0]); set_text(els[108], OZET[1])
    c = copy.deepcopy(els[108]); set_text(c, OZET[2]); els[108].addnext(c)
    sp = copy.deepcopy(els[107]); els[108].addnext(sp)
    # simgeler
    rows = els[83].findall(qn("w:tr"))
    proto = rows[0]
    for r in rows:
        els[83].remove(r)
    for a, b in SIMGELER:
        r = copy.deepcopy(proto)
        tcs = r.findall(qn("w:tc"))
        cell_set(tcs[0], a); cell_set(tcs[1], ": " + b)
        els[83].append(r)
    # şekil ve tablo listeleri
    for tbl, items in ((els[90], figs), (els[97], tabs)):
        rows = tbl.findall(qn("w:tr"))
        proto = rows[0]
        for r in rows:
            tbl.remove(r)
        for lab, cap in items:
            r = copy.deepcopy(proto)
            tcs = r.findall(qn("w:tc"))
            cell_set(tcs[0], lab); cell_set(tcs[1], first_sentence(cap)); cell_set(tcs[2], str(pages.get(lab, 0)))
            tbl.append(r)
    # içindekiler
    make_toc(doc, els[76], toc, pages)
    # kaynaklar
    refs = load_refs()
    kt = els[266]
    rows = kt.findall(qn("w:tr"))
    proto = rows[0]
    for r in rows:
        kt.remove(r)
    for n, text in refs:
        r = copy.deepcopy(proto)
        tcs = r.findall(qn("w:tc"))
        cell_set(tcs[0], f"[{n}]"); cell_set(tcs[2], text.replace("*", ""))
        rich(tcs[2], text)
        for tc_, w_ in ((tcs[0], "760"), (tcs[1], "60"), (tcs[2], "7500")):
            tc_.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), w_)
        for p in tcs[2].findall(qn("w:p")):
            pPr = p.find(qn("w:pPr")); sp_ = OxmlElement("w:spacing"); sp_.set(qn("w:after"), "100"); sp_.set(qn("w:line"), "240"); sp_.set(qn("w:lineRule"), "auto")
            old = pPr.find(qn("w:spacing"))
            if old is not None: pPr.remove(old)
            pPr.insert(0, sp_)
        kt.append(r)
    for gc, w_ in zip(kt.find(qn("w:tblGrid")).findall(qn("w:gridCol")), ("760", "60", "7500")):
        gc.set(qn("w:w"), w_)
    # özgeçmiş
    set_text(els[281], OZGECMIS)
    return els


def rich(tc, text):
    """Kaynak hücresinde *italik* işaretlerini gerçek italiğe çevirir."""
    p = tc.findall(qn("w:p"))[0]
    r0 = p.find(qn("w:r"))
    proto = copy.deepcopy(r0.find(qn("w:rPr"))) if r0 is not None and r0.find(qn("w:rPr")) is not None else None
    for r in p.findall(qn("w:r")):
        p.remove(r)
    pPr = p.find(qn("w:pPr"))
    jc = pPr.find(qn("w:jc"))
    if jc is not None:
        jc.set(qn("w:val"), "left")
    for i, part in enumerate(re.split(r"\*", text)):
        if not part:
            continue
        r = OxmlElement("w:r")
        if proto is not None:
            rp = copy.deepcopy(proto)
            if i % 2:
                rp.append(OxmlElement("w:i"))
            r.append(rp)
        t = OxmlElement("w:t"); t.text = part; t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        r.append(t); p.append(r)


def first_sentence(cap):
    cap = plain(cap)
    m = re.match(r"(.{20,140}?[.:;])\s", cap + " ")
    return (m[1] if m else cap).rstrip(".:;")


def load_refs():
    t = (RAP / "rapor4.md").read_text(encoding="utf-8")
    sec = t.split("# 7. Kaynaklar")[1]
    refs = [(int(m[1]), m[2].strip()) for m in re.finditer(r"(?m)^(\d+)\. (.+)$", sec)]
    extra = [
        "ISO/IEC/IEEE 12207:2017, Systems and software engineering — Software life cycle processes.",
        "ISO/IEC 25010:2011, Systems and software engineering — Systems and software Quality Requirements and Evaluation (SQuaRE) — System and software quality models.",
        "ISO/IEC/IEEE 29119-1:2022, Software and systems engineering — Software testing — Part 1: General concepts.",
        "IEC 62304:2006/A1:2015, Medical device software — Software life cycle processes.",
        "ISO 14971:2019, Medical devices — Application of risk management to medical devices.",
        "6698 sayılı Kişisel Verilerin Korunması Kanunu, Resmî Gazete, 2016.",
        "Regulation (EU) 2017/745 of the European Parliament and of the Council on medical devices, 2017.",
    ]
    n = len(refs)
    return refs + [(n + 1 + i, e) for i, e in enumerate(extra)]


FRONT = ["ÖNSÖZ", "İÇİNDEKİLER", "SİMGELER VE KISALTMALAR LİSTESİ", "ŞEKİLLER LİSTESİ", "TABLOLAR LİSTESİ", "ÖZET"]


def full_toc(toc):
    out = [(0, "", t) for t in FRONT]
    for e in toc:
        if e[0] == 0 and e[2] == "EKLER":
            out.append((0, "", "KAYNAKLAR"))
        out.append(e)
    out.append((0, "", "ÖZGEÇMİŞ"))
    return out


def toc_key(e):
    lvl, num, title = e
    return title if lvl in (0, 1) else num + title


def make_toc(doc, tbl, items, pages):
    """Tabloyu dolgu çizgili (dot leader) paragraflarla değiştirir."""
    for lvl, num, title in items:
        if lvl == 1:
            p = doc.add_paragraph(style="Normal")
            p.add_run(num).bold = True
            pformat(p, before=8, after=0, keep_next=True, line=1.0)
            tbl.addprevious(p._p)
        p = doc.add_paragraph(style="Normal")
        if lvl == 2:
            label, left, hang = f"{num}\t{title}", 0.6, 1.2
        elif lvl == 3:
            label, left, hang = f"{num}\t{title}", 1.8, 1.5
        elif lvl == 0 and title.startswith("EK "):
            label, left, hang = title, 0.6, 0.0
        else:
            label, left, hang = title, 0.0, 0.0
        add_runs(p, label)
        p.add_run("\t" + str(pages.get(toc_key((lvl, num, title)), "")))
        f = p.paragraph_format
        f.left_indent = Cm(left + hang); f.first_line_indent = Cm(-hang); f.space_after = Pt(1); f.line_spacing = 1.0
        f.right_indent = Cm(0.9)
        if hang:
            f.tab_stops.add_tab_stop(Cm(left + hang))
        f.tab_stops.add_tab_stop(Cm(14.5), alignment=2, leader=1)
        tbl.addprevious(p._p)
    tbl.getparent().remove(tbl)


def build(out_path, pages, sablon):
    md = (RAP / "mavi_kaynak.md").read_text(encoding="utf-8")
    blocks = parse(md)
    num, toc, figs, tabs = number_blocks(blocks)
    resolve = make_resolver(num)
    doc = Document(str(sablon))
    body = doc.element.body
    els = list(body.iterchildren())
    # önce ön sayfaları doldur (indeksler özgün şablona göre)
    toc = full_toc(toc)
    fill_front(doc, toc, figs, tabs, pages)
    # eski gövdeyi sil: 110..260 ve 283..295 (kaynaklar bölümü ve ekler korunur)
    for e in els[110:261]:
        body.remove(e)
    for e in els[283:296]:
        body.remove(e)
    sect = body.find(qn("w:sectPr"))
    pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
    sect.insert(list(sect).index(sect.find(qn("w:cols"))), pg)
    # ek bölümü: şablondaki EK A başlığı ve tablosunu prototip olarak al, sil
    ek_head = els[273]
    anchor_ek = els[275]
    b = Builder(doc, els[261], resolve, num)
    in_ek = False
    for blk in blocks:
        k = blk[0]
        if k == "at":
            if blk[1] == "EKLER":
                b.anchor = anchor_ek
                body.remove(els[274]); 
                in_ek = True
                body.remove(ek_head)
                continue
            h = copy.deepcopy(ek_head)
            set_text(h, blk[1])
            anchor_ek.addprevious(h)
            sp = doc.add_paragraph(style="Normal"); anchor_ek.addprevious(sp._p)
            b.after_heading = True
            continue
        if k in ("h1", "h2", "h3"):
            b.heading(k, blk[1])
        elif k == "p":
            b.body(blk[1])
        elif k == "ul":
            b.bullets(blk[1], False)
        elif k == "ol":
            b.bullets(blk[1], True)
        elif k == "code":
            b.code(blk[1])
        elif k == "fig":
            b.figure(blk[1], resolve(blk[2]), blk[3])
        elif k == "tbl":
            b.table(blk[1], resolve(blk[2] or ""), blk[3])
        elif k == "quote":
            b.para(blk[1], italic=True, left=0.8, after=8)
    doc.core_properties.title = BASLIK_TEK
    doc.core_properties.author = OGRENCI
    doc.save(str(out_path))
    return toc, figs, tabs


# ----------------------------------------------------------------- sayfa numaraları (iki geçiş)
def to_pdf(docx):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return docx.with_suffix(".pdf")


def page_texts(pdf):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout)[1])
    out = []
    for i in range(1, n + 1):
        t = subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True, text=True).stdout
        out.append(re.sub(r"\s+", " ", t))
    return out


def find_pages(pdf, toc, figs, tabs):
    pt = page_texts(pdf)
    pages = {}
    for t in FRONT:
        for i, tx in enumerate(pt[:14], 1):
            if re.sub(r"^\s*[ivxl]+\s+", "", tx).startswith(t):
                pages[t] = roman(i)
                break
    start = next(i for i, tx in enumerate(pt) if "BÖLÜM 1." in tx and "GİRİŞ" in tx and "Bu çalışmada, çocukların" in tx)
    cur = start
    for e in toc:
        lvl, num, title = e
        if title in FRONT:
            continue
        if lvl == 0:
            pat = re.escape(title.split(":")[0]) + (r"\b" if not title.startswith("EK ") else "")
        elif lvl == 1:
            pat = re.escape(num) + r"\s+" + re.escape(title[:18])
        else:
            pat = re.escape(num.rstrip(".")) + r"\.?\s+" + re.escape(plain(title)[:22])
        for i in range(cur, len(pt)):
            if re.search(pat, pt[i], flags=0 if lvl == 0 else re.I):
                cur = i
                pages[toc_key(e)] = i - start + 1
                break
    for lab, cap in figs + tabs:
        pat = re.escape(lab.rstrip(".")) + r"\.\s+" + re.escape(plain(cap)[:20])
        for i in range(start, len(pt)):
            if re.search(pat, pt[i]):
                pages[lab] = i - start + 1
                break
    return pages, len(pt)


def main():
    sablon = Path(sys.argv[sys.argv.index("--sablon") + 1]) if "--sablon" in sys.argv else SABLON
    pages = {}
    for rnd in range(3):
        toc, figs, tabs = build(OUT, pages, sablon)
        pdf = to_pdf(OUT)
        new, n = find_pages(pdf, toc, figs, tabs)
        print(f"geçiş {rnd + 1}: {n} sayfa, {len(new)} sayfa numarası")
        if new == pages:
            break
        pages = new
    print("PDF:", pdf)


if __name__ == "__main__":
    main()
