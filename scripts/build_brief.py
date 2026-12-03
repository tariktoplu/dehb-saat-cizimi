"""Danışmana teknik özet: docs/raporlar/teknik_ozet.html → .pdf (headless Chrome).

Sayılar runs/summary.csv, runs/*/roi_eval.json, runs/*_K3_* ve docs/raporlar/kontroller.md'den okunur.
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "raporlar"
FIG = OUT / "fig"

t = pd.read_csv(ROOT / "runs" / "summary.csv")
t["ad"] = t["run"].str.split("_", n=1).str[1].str.replace("_splits_v1", "", regex=False)
R = t.set_index("ad")


def v(ad, k="auc", d=3):
    return f"{R.loc[ad, k]:.{d}f}"


def pm(ad, k="auc"):
    return f"{R.loc[ad, k]:.3f} ± {R.loc[ad, k + '_sd']:.3f}"


def img(name, width="100%"):
    b = base64.b64encode((FIG / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width}">'


def last_json(pattern):
    fs = sorted((ROOT / "runs").glob(pattern))
    return json.loads(fs[-1].read_text()) if fs else {}


r1, r2 = last_json("*_roi_R1/roi_eval.json"), last_json("*_Y0_*/roi_eval.json")
perm = {e: last_json(f"*_K3_{e}_R0/permutation.json") for e in ("H1", "F1", "F5")}

DESC = {
    "K0": "Çoğunluk sınıfı", "K1": "Yalnız sayfa istatistikleri (saati görmez)", "K1s": "K1 + çekim oturumu/saat",
    "K2": "Saat kutusu maskeli sayfa → ResNet50 + LR",
    "H1": "geo+doku → LR (ana)", "H2": "geo+doku → doğrusal SVM", "H3": "geo+doku → RBF SVM",
    "H4": "geo+doku → RF", "H5": "yalnız geo → LR", "H6": "yalnız doku → doğrusal SVM", "H7": "H1 + A1 artırma",
    "F1": "ResNet50 → LR (ana)", "F2": "ResNet50 → RF (Forest CNN)", "F3": "ResNet50 → doğrusal SVM",
    "F4": "MobileNetV2 → LR", "F5": "DenseNet121 → LR", "F6": "EfficientNet-B0 → LR", "F7": "GoogLeNet → LR",
    "F8": "ViT-B/16 → LR", "F9": "F1 + A2 artırma", "F10": "F1 + TTA ±2°", "F11": "F1, girdi P3",
    "F12": "F1, girdi P2 (ikili)", "F13": "ResNet50 + geo + doku → LR",
    "T1": "MobileNetV2 baş eğitimi, wBCE", "T2": "T1 + son 2 blok ince ayar", "T3": "GoogLeNet son katmanlar",
    "T4": "T1, focal loss",
    "Y1a": "YOLO11s detect, tez çağrısı birebir", "Y1b": "YOLO11s detect, çevirme/mosaic kapalı",
    "Y2": "YOLO11s-cls, kırpılmış saat (ana)", "Y3": "YOLO11s-cls, tam sayfa", "Y4": "YOLO11n-cls, kırpılmış",
    "Y5": "Y2 + A2 artırma", "E1": "Ortalama(H1, F1, Y2)", "E2": "Ortalama(H1, F1)",
}
ORDER = ["K0", "K1", "K1s", "K2", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "F1", "F2", "F3", "F4", "F5", "F6",
         "F7", "F8", "F9", "F10", "F11", "F12", "F13", "T1", "T2", "T3", "T4", "Y1a", "Y1b", "Y2", "Y3", "Y4", "Y5",
         "E1", "E2"]


def main_table():
    rows = []
    for ad in ORDER:
        if ad not in R.index:
            continue
        r = R.loc[ad]
        hl = ' class="hl"' if ad in ("K1", "K2") else (' class="best"' if r.auc >= 0.72 and ad[0] != "K" else "")
        rows.append(f"<tr{hl}><td><b>{ad}</b></td><td>{DESC.get(ad, '')}</td><td>{int(r.tekrar)}</td>"
                    f"<td>{r.auc:.3f} ± {r.auc_sd:.3f}</td><td>{r.auc_ci95_lo:.2f}–{r.auc_ci95_hi:.2f}</td>"
                    f"<td>{r.bal_acc:.3f}</td><td>{r.mcc:.3f}</td><td>{r.sensitivity:.2f}</td><td>{r.specificity:.2f}</td></tr>")
    return "\n".join(rows)


def controls_table():
    md = (OUT / "kontroller.md").read_text(encoding="utf-8").split("\n")
    rows = [l for l in md if l.startswith("| ") and not l.startswith("| Kol") and not l.startswith("|---")]
    out = []
    for l in rows:
        c = [x.strip() for x in l.strip("|").split("|")]
        out.append("<tr>" + "".join(f"<td>{x}</td>" for x in c) + "</tr>")
    return "\n".join(out)


def var_rows(pairs):
    return "\n".join(f"<tr><td>{a}</td><td>{v(b) if b in R.index else '—'}</td><td>{v(c) if c in R.index else '—'}</td>"
                     f"<td>{n}</td></tr>" for a, b, c, n in pairs)


html = f"""<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>Teknik Özet</title>
<style>
@page {{ size: A4; margin: 15mm 14mm; }}
body {{ font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9.3pt; line-height: 1.4; color: #1b2230; }}
h1 {{ font-size: 17pt; color: #1f3a5f; margin: 0 0 2px; }} h2 {{ font-size: 12.5pt; color: #1f3a5f; border-bottom: 2px solid #1f3a5f; padding-bottom: 2px; margin: 16px 0 7px; page-break-after: avoid; }}
h3 {{ font-size: 10.5pt; margin: 10px 0 4px; page-break-after: avoid; }}
.sub {{ color: #5b6475; margin-bottom: 10px; }} p {{ margin: 0 0 6px; }} ul {{ margin: 2px 0 7px 17px; padding: 0; }} li {{ margin-bottom: 2px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.1pt; margin: 4px 0 10px; page-break-inside: auto; }}
th, td {{ border: 1px solid #ccd3dd; padding: 3px 4px; text-align: left; vertical-align: top; }} th {{ background: #e7eef7; }}
tr.hl td {{ background: #fbe3e3; }} tr.best td {{ background: #e7f3e4; }}
.box {{ background: #f3f6f9; border: 1px solid #d6dde6; border-left: 4px solid #1f3a5f; padding: 7px 10px; margin: 6px 0 10px; }}
.warn {{ background: #fff4e3; border-left-color: #c47f00; }} .pb {{ page-break-before: always; }} code {{ font-size: 8.3pt; }}
.two {{ display: flex; gap: 10px; }} .two > div {{ flex: 1; }} .small {{ font-size: 8pt; color: #5b6475; }}
</style></head><body>

<h1>Saat Çizimi ile DEHB Sınıflandırma — Teknik Özet</h1>
<div class="sub">BSM 401 · Tarık Toplu · Danışman: M. Fatih Adak · 18.11.2026 · Yapılan ve denenen her şeyin teknik dökümü</div>

<div class="box"><b>Kısaca.</b> 49 telefon fotoğrafında (39 DEHB, 10 sağlam) kırk dolayında deney koşuldu: 6 model ailesi, 4 ön işleme, 4 veri artırma seti, 3 saat bulma yöntemi ve kontrol modelleri. En iyi saat kolları AUC 0,73–0,79 aldı. Ancak <b>saat çizimini hiç görmeyen, yalnızca fotoğrafın genel istatistiklerini kullanan model AUC {v('K1')}</b> alıyor. Saat kutusu maskelenmiş sayfa modeli ({v('K2')}) de en iyi saat kollarıyla aynı düzeyde. Bu yüzden mevcut veriyle bir modelin saat çiziminden öğrendiği gösterilemiyor; sınıf, fotoğraf çekim koşullarıyla karışık.</div>

<h2>1. Veri ve denetim</h2>
<ul>
<li>49 JPEG, hepsi 3120×4160. Kişi kimliği, yaş, cinsiyet yok (görüntü başına bir çocuk varsayıldı). Sayfalarda saatin yanında yazı ve hesaplar var.</li>
<li><b>Çekim oturumu sınıfla karışık:</b> DEHB 39/39 03.01.2022 (10:23–11:12); sağlam 5'i 03.01.2022 (11:56 sonrası), 5'i 09.03.2022.</li>
<li>Sayfa parlaklığının SD'si: DEHB 57,5 ± 4,6, sağlam 68,6 ± 3,5 (Şekil 1). Bu tek değişken iki sınıfı neredeyse ayırıyor.</li>
<li>Yakın kopya taraması (dHash, 256 bit): en yakın çift 78 bit fark, eşik 20 → aynı çizimin tekrarı yok.</li>
</ul>
{img('denetim.png', '92%')}

<h2>2. Hat ve uygulama</h2>
<div class="two"><div>
<ul>
<li><b>Yazılım:</b> Python 3.12, <code>cdt</code> paketi, 103 otomatik test. Bütün ayarlar <code>configs/*.yaml</code> içinde, tohum 42. Her deney <code>runs/&lt;tarih&gt;_&lt;id&gt;/</code> altına tahmin, metrik ve yapılandırma kopyası yazar. Tablolar bu dosyalardan otomatik üretilir.</li>
<li><b>Saat bölgesi:</b>
  <ul>
  <li>R0: etikete kör elle kutu. Görüntüler karışık sırada ve anonim adla gösterildi.</li>
  <li>R1: klasik bulucu. Uyarlamalı eşik, morfolojik kapama ve bağlı bileşenler; yoğunluk &lt; 0,6, en-boy 0,6–1,6 (Hu 2026).</li>
  <li>R2: YOLO11s tek sınıflı saat dedektörü, dış fold'larda eğitildi.</li>
  </ul></li>
<li><b>Saat bulma doğruluğu (R0'a karşı):</b> R1 IoU {r1.get('iou_mean', float('nan')):.2f} (başarı %{100 * r1.get('success_rate', float('nan')):.0f}); R2 IoU {r2.get('iou_mean', float('nan')):.2f} (başarı %{100 * r2.get('success_rate', float('nan')):.0f}).</li>
<li><b>Ön işleme:</b> kare kırpma + %10 pay. P0 gri; P1 aydınlatma düzeltme + CLAHE; P2 Sauvola ikili; P3 [gri, CLAHE, Canny]. Geçerlilik denetimi var (boş, koyu, küçük → "analiz edilemedi").</li>
<li><b>Veri artırma (yalnız eğitim katı):</b>
  <ul>
  <li>A1: ±10°, ölçek 0,85–1,15, kaydırma ±%10, shear ±5°.</li>
  <li>A2: A1 + parlaklık/kontrast, bulanıklık, gürültü, perspektif.</li>
  <li>A3: A2 + çizgi kalınlığı ve elastik bozulma.</li>
  <li><b>Çevirme ve 90/180° döndürme yok</b>; az örnekli sınıfa daha çok kopya (sağlam 16, DEHB 4).</li>
  </ul></li>
</ul></div><div>{img('mimari.png')}</div></div>

<h3>Doğrulama protokolü</h3>
<ul>
<li>Sabit test kümesi yok. Tekrarlı tabakalı 5-kat × 10 tekrar (derin kollar 3 tekrar); her test katında 2 sağlam. Bölme dosyası bir kez üretildi ve değişmiyor.</li>
<li>İç tabakalı 4-kat ile hiperparametre seçimi (ROC-AUC). Derin kollarda erken durdurma, eğitimden ayrılan %20 ile.</li>
<li>Doldurma, ölçekleme, PCA, sınıf ağırlığı, artırma ve SMOTE yalnızca eğitim katından öğreniliyor. Test etiketleri modele hiç verilmiyor.</li>
<li>Metrikler: ROC-AUC, dengeli doğruluk, MCC (birincil); duyarlılık, özgüllük (ikincil). Herkese "DEHB" diyen model doğruluk %79,6 alır.</li>
<li>Belirsizlik: tabakalı bootstrap %95 GA, özgüllük için Wilson. Kollar arası karşılaştırma eşli bootstrap ile; şanstan fark permütasyon testiyle.</li>
<li><b>Ön kayıtlı karar kuralı:</b> Bir kol ancak K1 ve K2 kontrollerini eşli bootstrap ile geçerse "saat çiziminden ayırt ediyor" denir.</li>
</ul>

<h2 class="pb">3. Denenen kollar ve sonuçlar</h2>
<p class="small">Saat bölgesi R0. AUC: tekrar ortalaması ± SD. GA: tekrar-ortalaması görüntü olasılıkları üzerinde bootstrap. Kırmızı satırlar kontrol modelleri, yeşil satırlar AUC ≥ 0,72 olan saat kolları.</p>
<table><tr><th>Kimlik</th><th>Tanım</th><th>Tekrar</th><th>AUC</th><th>AUC %95 GA</th><th>Dengeli doğ.</th><th>MCC</th><th>Duyarlılık</th><th>Özgüllük</th></tr>
{main_table()}
</table>
<p class="small">geo: 22 saate özgü geometrik öznitelik (dış çerçeve daireselliği, çeyreklerde mürekkep dengesi, çerçeve içi bileşen sayısı, rakamların açısal dağılımı ve en büyük boşluk, akrep-yelkovan açısı ve uzunluk oranı, çizgi kalınlığı, iskelet uç/dal noktaları, simetri). Doku: LBP, GLCM, Hu momentleri, entropi, Gabor, HOG→PCA(10). Sınıflandırıcılarda <code>class_weight="balanced"</code>; C ∈ {{0,01; 0,1; 1; 10}}.</p>

{img('sonuc_auc.png', '78%')}

<h2 class="pb">4. Kısayol denetimi</h2>
<table><tr><th>Kol</th><th>ΔAUC (kol − K1)</th><th>%95 GA</th><th>ΔAUC (kol − K2)</th><th>%95 GA</th><th>İki kontrolü de geçiyor mu?</th></tr>
{controls_table()}
</table>
<ul>
<li><b>Bütün kollar K1'den anlamlı biçimde düşük.</b> Hiçbiri K2'den anlamlı biçimde yüksek değil (en iyi: F5 − K2 = {R.loc['F5', 'auc'] - R.loc['K2', 'auc']:+.3f}).</li>
<li>Saat kırpılmadan tam sayfa verilen YOLO sınıflandırıcısı (Y3, {v('Y3')}), yalnızca saati gören Y2'den ({v('Y2')}) yüksek. Daha geniş otomatik kutularla (R1) F1 {v('F1')} → {v('F1@roi=R1')} çıkıyor. İkisi de sayfa bağlamının bilgi taşıdığını gösteriyor.</li>
</ul>

<h3>Tek oturum duyarlılık analizi (yalnızca 03.01.2022: 39 DEHB + 5 sağlam)</h3>
<table><tr><th>Model</th><th>Tüm veri AUC</th><th>Tek oturum AUC</th><th>Not</th></tr>
{var_rows([("K1 (kör sayfa)", "K1", "K1@session=20220103", "Çekim günü sabitken bile yüksek"),
           ("F5 (DenseNet121)", "F5", "F5@session=20220103", "Düşüyor"),
           ("H1 (geo+doku LR)", "H1", "H1@session=20220103", ""),
           ("H4 (geo+doku RF)", "H4", "H4@session=20220103", "Şansa yakın"),
           ("F1 (ResNet50 LR)", "F1", "F1@session=20220103", "Şans altı")])}
</table>
<p>Kısayol yalnızca çekim gününden kaynaklanmıyor. Aynı gün içinde de sayfa ışığı, kâğıttaki yazı miktarı ya da çekim mesafesi sınıfla ilişkili görünüyor. <b>Bu, verinin nasıl toplandığıyla ilgili bir soru.</b></p>

<h3>Permütasyon testi (1000 permütasyon; sadeleştirilmiş: tek tekrar, sabit C = 1)</h3>
<p>H1 p = {perm['H1'].get('p_value', float('nan')):.3f} · F1 p = {perm['F1'].get('p_value', float('nan')):.3f} · F5 p = {perm['F5'].get('p_value', float('nan')):.3f}. H1 ve F5 şanstan anlamlı biçimde farklı. Ancak bu test ayırt etmenin saatten mi fotoğraftan mı geldiğini ayırmaz.</p>

<h2>5. Danışmanın YOLO11 yönteminin saat çizimine uyarlanması</h2>
<ul>
<li><b>Y1a:</b> tezdeki çağrının birebir tekrarı: <code>YOLO("yolo11s.pt").train(epochs=100, batch=16, imgsz=640)</code>, diğer her şey Ultralytics varsayılanı (yatay çevirme 0,5 ve mosaic açık). Saat kutusu <code>kontrol</code>/<code>dehb</code> sınıfıyla etiketlendi, tam sayfa girdi. Görüntü skoru = s<sub>dehb</sub>/(s<sub>dehb</sub>+s<sub>kontrol</sub>).<br>Sonuç: AUC {pm('Y1a')}. Tezdeki conf = 0,25 eşiğinde 3 tekrarda TP 117, FN 0, FP 30, TN 0, yani bütün görüntülere "DEHB" diyor. Doğruluk %80, çoğunluk sınıfı referansıyla aynı.</li>
<li><b>Y1b:</b> AdamW, lr0 0,001, sabır 20, çevirme/mosaic kapalı, hafif geometrik artırma → AUC {pm('Y1b')}.</li>
<li><b>Y2:</b> YOLO11s-cls, kırpılmış saat → {pm('Y2')}. <b>Y3:</b> tam sayfa → {pm('Y3')}. <b>Y4:</b> YOLO11n-cls → {pm('Y4')}. <b>Y5:</b> A2 artırma → {pm('Y5')}.</li>
<li>Yorum: 49 görüntü, her eğitim fold'unda yaklaşık 31 görüntü, sınıflı nesne tespiti eğitmek için çok az. Ayrıca saat çizimi görevi el yazısı görevinden farklı; tezin %72 / AUC 0,75 sonucuyla doğrudan karşılaştırılamaz.</li>
</ul>

<h2>6. Ablasyonların ilk işaretleri</h2>
<ul>
<li>Saat bölgesi: R1 kutuları R0'dan geniş. F1 {v('F1')} → {v('F1@roi=R1')}, F2 {v('F2')} → {v('F2@roi=R1')} (sayfa bağlamı etkisi). H1 {v('H1')} → {v('H1@roi=R1')}.</li>
<li>Ön işleme (F1 tabanı {v('F1')}): P2 ikili {v('F12')}, P3 {v('F11')}.</li>
<li>Veri artırma: F1 + A2 {v('F9')}; H1 + A1 (az örnekli sınıfa fazla kopya) {v('H7')}; Y2 + A2 {v('Y5')}. TTA ±2°: {v('F10')}.</li>
<li>Dengesizlik: H1 + SMOTE {v('H1@dengesizlik=smote')} (H1 {v('H1')}). İnce ayarda focal loss (T4) {v('T4')}, ağırlıklı BCE (T1) {v('T1')}.</li>
<li>CNN gövdeleri (LR ile): DenseNet121 {v('F5')} > EfficientNet-B0 {v('F6')} > GoogLeNet {v('F7')} > MobileNetV2 {v('F4')} > ResNet50 {v('F1')} > ViT-B/16 {v('F8')}.</li>
<li>Gözlenen genel örüntü: duyarlılık yüksek (0,85–1,00), özgüllük düşük (0,00–0,48). Modeller az örnekli sağlam sınıfı ayırmakta zorlanıyor.</li>
</ul>

<h2>7. Sonuç, sınırlılıklar ve öneri</h2>
<div class="box warn"><b>Sonuç:</b> Kullanılan bütün yöntemlerde ayırt etme gücünün önemli bir kısmının fotoğraf koşullarından geldiği dışlanamıyor. Saat çiziminden öğrenme gösterilemiyor. Bu bir yöntem başarısızlığı değil; veri toplama koşullarından kaynaklanan bir sınırlılık. Kontrol modelleri olmadan raporlansaydı K1 ve F5 gibi sonuçlar yanıltıcı biçimde "başarılı" görünecekti.</div>
<ul>
<li>Sınırlılıklar: n = 49, yalnız 10 sağlam (özgüllük GA çok geniş; 9/10 → 0,60–0,98); kimlik ve yaş yok; tek merkez; harici doğrulama yok.</li>
<li><b>En etkili iyileştirme veri tarafında:</b> iki grup için aynı kâğıt, aynı oturum düzeni, aynı ışık ve mesafe, tercihen tarayıcı. Saat çiziminin tek başına ve aynı konumda olduğu form. Daha fazla sağlam örnek.</li>
<li>Planlanan yöntem deneyleri: saat içinde tam normalize ikili girdi (P2) ile derin kollar; maskeli kontrolün her kol için ayrı koşulması; tam iç içe permütasyon testi; kalan ablasyonlar; Grad-CAM ile modelin baktığı bölgenin ölçülmesi.</li>
</ul>

<h3>Sorular</h3>
<ol>
<li>Aynı çocuğun birden fazla fotoğrafı var mı?</li>
<li>Yaş ve sınıf bilgisi paylaşılabilir mi? (Saat çizimi yaşla güçlü değişiyor.)</li>
<li>Veri, el yazısı çalışmasıyla aynı çocuklardan mı geliyor? Sağlamlar farklı bir okul ya da oturumda mı toplandı?</li>
<li>Aynı koşullarda (aynı form, ışık, cihaz) ek sağlam ve DEHB örneği toplanabilir mi?</li>
</ol>
<p class="small">Kaynaklar ve ayrıntılı yöntem: <code>docs/literatur/yontem_kararlari.md</code>, <code>docs/raporlar/rapor3.pdf</code>. Kod ve deney kayıtları depoda (<code>runs/</code>).</p>
</body></html>"""

(OUT / "teknik_ozet.html").write_text(html, encoding="utf-8")
prof = Path("/tmp/claude-1000/-home-tarik-Projects-Tasar-mDersi-DEHB/7bc323a5-0938-438d-ae3b-66080458cc53/scratchpad/chrome-brief")
subprocess.run(["google-chrome-stable", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                f"--user-data-dir={prof}", f"--print-to-pdf={OUT / 'teknik_ozet.pdf'}",
                f"file://{OUT / 'teknik_ozet.html'}"], check=True, capture_output=True, timeout=120)
print(OUT / "teknik_ozet.pdf")
