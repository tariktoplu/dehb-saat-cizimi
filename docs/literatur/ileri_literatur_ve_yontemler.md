# İleri Literatür Taraması, Yöntem Sentezi ve Mimari Tasarımı

**Tarih:** 30.11.2026  
**Kapsam:** Çocuklarda saat çizimi ve el yazısı/çizim görüntülerinden DEHB / nörogelişimsel karar destek analizi; küçük ve dengesiz veri setleri için ileri veri artırma, öznitelik mühendisliği, optimizasyon/düzenlileştirme teknikleri ve GPU'suz (CPU) sunucu + mobil uygulama mimarisi.

---

## 1. Doğrudan ve Yakın Alan Literatür Sentezi

Mevcut proje literatürü (`docs/literatur/makale_matrisi.csv`, `makaleler/` ve `makaleler/v3/`) ile güncel (2023–2026) çalışmalar birleştirildiğinde dört ana araştırma ekseni ortaya çıkmaktadır:

| Eksen / Katman | Temel Çalışmalar | Yöntem / Algoritma | Metrikler & Bulgular | Projemize Çıkarım |
|---|---|---|---|---|
| **Doğrudan: Çocuk DEHB + Saat Çizimi (Klinik)** | Ghanizadeh & Safavi (2013) [01]; Kibby vd. (1999, 2002) [02, 03]; Cohen vd. (2000) [11]; Gündüz vd. (2021) [12]; Erden vd. (2022) [13] | Kontur, rakam yerleşimi, akrep-yelkovan ayarlama ve sol-üst kadran ihmali analizi | Rakam puanı ($p=0{,}003$) ve ibre ayarı ($p=0{,}03$) DEHB ile anlamlı ilişkili; kontur/merkez tek başına zayıf; 6–7 yaşta sol-üst kadran ihmali (%84) | Geometrik özniteliklerde açık çemberlerin iç bileşenleri bozmasını önlemek (`convexHull`), rakam açısal boşluk varyasyon katsayısı, sol-üst kadran oranı ve ibre-merkez uzaklığı çıkarılmalıdır. |
| **Doğrudan/Yakın: Çocuk DEHB / OSB + El Yazısı ve Çizim (ML/DL)** | Yıldız Budak, Adak & Sarıgedik (2025) [V00]; Shin, Maniruzzaman & Uchida (2023, *IEEE Access*) [04]; Walha vd. (2025, *ISNCC*) [05]; Hendr vd. (2023) [V10]; Ahmad Khair vd. (2026) [V08] | Shin (n=29): zikzak/periyodik çizgi, 30 istatistiksel öznitelik + SFFS seçimi + RF (LOOCV); Yıldız Budak: YOLO11s tespit + Forest-CNN; Walha: hibrit oylama; Ahmad Khair: donmuş CNN + SVM | Shin: %93,10 doğruluk, %92,68 F1, AUC 0,930 (LOOCV); Yıldız Budak: el yazısında %72 doğruluk / 0,75 AUC; Ahmad Khair: aşırı artırmanın zarar verebildiği gösterildi | Küçük çocuk örneklemlerinde ($n < 50$) sıfırdan veya tam ince ayarlı nesne dedektörleri (Y1a/Y1b) aşırı öğrenmektedir. Kompakt seçilmiş öznitelik (`SelectKBest`, L1) + klasik sınıflandırıcı veya donmuş hafif CNN + hibrit oylama en yüksek genellemeyi verir. |
| **Yakın: Disgrafi / Parkinson / ROCF / Bender Çizim Görüntüleri** | Kunhoth vd. (2023 *ESWA* [V01], 2026 *Cogn Comput* [V28]); Langer vd. (2024, *eLife*) [V03]; Verma vd. (2026) [V19]; Alwadai vd. (2026) [V21]; Moetesum vd. (2015, 2020) [32, V30] | Kunhoth: Donmuş DenseNet öznitelikleri + SVM/LR + yumuşak oylama + düşük güvende ikinci görüş; Verma & Alwadai: CNN + GLCM/geometri hibrit füzyonu; Langer: ±10° rotasyon, perspektif, bulanıklık, TTA ±2° | Kunhoth: Çoklu sınıflandırıcı yumuşak oylaması tekil modelleri geçiyor; Verma: CNN+GLCM hibriti tek başına CNN'den daha kararlı | `DenseNet121` + `EfficientNet-B0` + iyileştirilmiş klinik geometri/GLCM özniteliklerinin birleştirilmesi (hibrit) ve yumuşak oylama topluluğu (`E3`, `E4`) CPU sunucuda hem hızlı hem kararlıdır. |
| **Komşu: Saat Çizimi Görüntü İşleme (Demans / MCI)** | Bone vd. (2025, *DADM*) [29]; Amini vd. (2021) [14]; Chen vd. (2020) [15]; Suermann vd. (2024) [19]; Hu vd. (2026) [V06]; Sato vd. (2022) [16] | Bone: Telefon fotoğrafı + otomatik kırpma + donmuş derin öznitelik + Lasso/L1 + iç içe LOOCV; Chen: DenseNet121; Suermann: Hough + rakam açısal aralık CV'si; Amini: MobileNetV2 + azınlık 20× çoğaltma | Bone: dengeli doğruluk %76,5, AUC 0,835; Amini: yalnız görüntü AUC 0,813; Chen: DenseNet121 en yüksek skor | Telefon fotoğrafında kırpma sonrası aydınlatma normalizasyonu (Bako/P1) ve ikili Sauvola (P2), yüksek boyutlu embedding'lerde L1/Shrinkage düzenlileştirme ve iç içe CV zorunludur. |

---

## 2. Veri Artırma ve Küçük Örneklem Optimizasyon İlkeleri

### 2.1 Mevcut Projede Tespit Edilen Kritik Hatalar
1. **Açık Kontur Hatası (`features_handcrafted.py`):** 5×5 morfolojik kapama çocuk çizimlerindeki kopuk saat çemberlerini kapatamadığı için 49 görüntünün **22'sinde (%45)** iç maske sıfırlanmış, `n_components=0` ve 37 görüntüde `hand_angle_diff=NaN` üretilmiştir.
2. **Artırılmış Kopyalarda İç-CV Sızıntısı (`models_classic.py`):** Aynı eğitim görüntüsünden üretilen 4–16 artırılmış kopya iç-eğitim ve iç-doğrulama katlarına rastgele dağıldığı için `GridSearchCV` aşırı büyük `C=10` seçmiş ve genelleme düşmüştür (`F9`: 0,626 → 0,592).
3. **Yüksek Boyutta (`d=1024–2048, n=39`) Düzenlileştirme Eksikliği:** Donmuş CNN özniteliklerinde boyut indirgeme (`SelectKBest`, L2 normalizasyon, Ledoit-Wolf Shrinkage LDA) kullanılmamıştır.
4. **Sabit 0,5 Karar Eşiği:** 39:10 dengesizliğinde sabit `0.5` eşiği özgüllüğü `0.00–0.27` aralığına düşürmektedir.

### 2.2 İleri Veri Artırma Politikaları (Çevirme ve 90°/180° Yasak)
Çizim ve saat yönü anlamını koruyarak çeşitliliği artıran beş katmanlı görüntü artırma + öznitelik uzayı artırma yapısı:

- **`A1` (Hafif Afin):** ±10° döndürme, 0,85–1,15 ölçek, ±%10 kaydırma, ±5° shear (mürekkep çerçeve içinde kalır).
- **`A2` (Fotometrik + Perspektif):** `A1` + ±%25 parlaklık/kontrast, Gauss bulanıklığı ($\sigma \le 1{,}5$), Gauss gürültüsü, perspektif $\le 0{,}05$.
- **`A3` (Çizgi Kalınlığı + Simard Elastik):** `A2` + morfolojik aşındırma/genişletme (kalem kalınlığı değişimi, Mahendran 2023 [V23]) + elastik deformasyon ($\alpha=34, \sigma=5$, Simard 2003 [42]).
- **`A4` (Grid Lokal Bükülme + 2B Gölge Gradyanı + Mikro Çizgi Silme):**
  - `5×5` ızgara kontrol noktası bükülmesi (*Grid Distortion*): insan elinin yerel oran sapmalarını simüle eder.
  - 2B aydınlatma/gölge gradyanı (Bako vd. 2017 [35] ilhamlı): çekim oturumları arası ışık ve telefon gölgesi farkını sentetik olarak karıştırarak parlaklık kısayolunu kırar.
  - Mikro çizgi kesintisi (*Micro-Cutout*): mürekkep civarında küçük kesintilerle silik kurşun kalem / silgi izlerini simüle eder.
  - Gamma eğrisi değişimi ($\gamma \in [0{,}75, 1{,}30]$).
- **`A5` (Kızılırmak [44] / TrivialAugment-Benzeri Kontrollü Stokastik Politika):**
  - Her artırma kopyasında hafif afin dönüşümün ardından `{elastik, grid bükülme, çizgi kalınlığı, 2B gölge gradyanı, gamma, fotometrik, mikro cutout}` havuzundan **rastgele 1 veya 2 tanesi** seçilip uygulanır. Böylece hem dağılım çeşitliliği maksimuma çıkar hem de tüm bozulmaların aynı anda saati okunmaz kılması önlenir.
- **Öznitelik Uzayı Artırmaları (Yalnızca İç/Dış Eğitim Fold'unda):**
  - `SMOTE` ve `ADASYN` (uyarlamalı sınır yoğunluklu azınlık üretimi).
  - `feat_jitter`: azınlık sınıfı öznitelik vektörleri arasında sınıf-içi konveks kombinasyon + $0{,}05 \cdot \sigma$ Gauss gürültüsü.

### 2.3 Küçük Örneklem Optimizasyon ve Sınıflandırıcı Teknikleri
1. **Gruplu İç Çapraz Doğrulama (Grouped Inner-CV):** İç 4-katlı bölme yalnızca orijinal eğitim görüntüleri üzerinde kurulur; iç-eğitim fold'una yalnızca o görüntülerin artırılmış kopyaları eklenir, iç-doğrulama yalnızca orijinal görüntülerde ölçülür.
2. **Ledoit-Wolf Shrinkage LDA (`lsqr`, `shrinkage="auto"`):** $d \gg n$ rejiminde kovaryans matrisini analitik olarak küçülterek (Varoquaux 2018 [52]) yüksek boyutlu CNN özniteliklerinde düşük varyanslı doğrusal sınır kurar.
3. **L1 (Lasso) / ElasticNet & Fold-İçi `SelectKBest(f_classif)`:** İlgisiz boyutları eler (Bone 2025 [29]; Shin 2023 [04]).
4. **L2 Öznitelik Normalizasyonu (Cosine Uzayı):** Donmuş derin öznitelik norm farklarını (ışık/kontrast kaynaklı büyüklük değişimlerini) nötrleştirir.
5. **ExtraTrees (`et`):** Rastgele eşik bölmeleriyle küçük veri setlerinde Random Forest'a göre daha düşük varyanslı ağaç topluluğu sağlar.
6. **Sızıntısız Youden $J$ Eşik Kalibrasyonu:** İç-CV fold-dışı orijinal tahminler üzerinde $J = \text{duyarlılık} + \text{özgüllük} - 1$ maksimize eden karar eşiği seçilir; dış test görüntülerine hiç dokunulmadan özgüllük/MCC dengesi iyileştirilir.

---

## 3. GPU'suz Sunucu ve Mobil Uygulama Mimarisi

Hedef dağıtım ortamında **ekran kartı (GPU) bulunmamakta**, yalnızca CPU, RAM ve disk kaynakları mevcuttur.

| Bileşen | Seçim | Gerekçe ve Maliyet |
|---|---|---|
| **Saat Bölgesi Bulucu** | `R1` Klasik Bulucu (varsayılan, ~15–25 ms CPU) + Opsiyonel `R2` (`y0.pt` varsa fallback) | GPU'suz sunucuda YOLO tespitinin CPU maliyeti (~250–400 ms) yerine R1 IoU=0,83 ile milisaniyeler içinde çalışır. |
| **Öznitelik Çıkarıcı** | Donmuş CNN (`DenseNet121` ~8M param, `EfficientNet-B0` ~5M param) + El Yapımı (`geo + tex`) | `torch.inference_mode()` + `torch.set_num_threads()` ile tek görüntü ~80–150 ms CPU çıkarımı, toplam RAM < 500 MB. |
| **Sınıflandırıcı / Topluluk** | Scikit-learn (`LogisticRegression`, `Shrinkage LDA`, `RF`/`ExtraTrees`) + kalibre Youden eşiği | Çıkarım < 1 ms, sıfır ek VRAM/RAM yükü, yorumlanabilir öznitelikler. |
| **Sunucu API** | FastAPI + Uvicorn (`POST /api/v1/analyze`, `GET /api/v1/health`, `GET /mobile`) | Bellek içi EXIF düzeltme ve analiz; ham çocuk fotoğrafı diske kalıcı olarak kaydedilmez (KVKK/GDPR). |
| **Mobil İstemci** | Mobil PWA Web Arayüzü (`/mobile`) + Flutter (`cdt_api_client.dart`) + React Native (`cdtApiClient.ts`) | Kameradan çekilen fotoğrafı `multipart/form-data` ile sunucuya iletir, kırpılmış saati, skoru, risk bandını, geometrik öznitelikleri ve "tanı koymaz" uyarısını gösterir. |
