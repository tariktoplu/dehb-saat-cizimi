# Yöntem Kararları (v1, 17.11.2026)

Bu belge projenin teknik karar kaydıdır: hangi ön işleme, veri artırma, model kolu, ayar, metrik ve doğrulama protokolünün deneneceğini ve nedenini söyler. Uygulama planı (`docs/superpowers/plans/2026-11-17-dehb-saat-siniflandirma.md`) ve `configs/experiments.yaml` bu belgeden türetilir. Karar değişirse **önce bu belge** güncellenir (en alttaki değişiklik günlüğüne tarihli satır), sonra yaml, sonra plan.

## 0. Sabit olgular ve kısıtlar

| Konu | Durum |
|---|---|
| Görev | İkili sınıflandırma: DEHB (1) / sağlam (0), yalnızca saat çiziminden |
| Veri | 49 telefon fotoğrafı, hepsi 3120×4160 JPEG. `dataset/dehb` 39, `dataset/saglam` 10 |
| Oturumlar | DEHB: 39'u da 03.01.2022, 10:23–11:12. Sağlam: 5'i 03.01.2022 11:56 sonrası, 5'i 09.03.2022 17:30. **Sınıf ile çekim oturumu karışık** |
| Bilinmeyen | Kişi kimliği, yaş, cinsiyet yok. Varsayım: görüntü başına bir çocuk (danışmana sorulacak) |
| Sayfa içeriği | Saatin yanında alakasız yazı ve hesaplamalar var; model yalnızca saate bakmalı |
| Harici veri | Eğitimde harici veri seti **yok**. Ön eğitimli ağırlıklar (ImageNet, COCO) **serbest** (danışman onayı, 17.11.2026) |
| Donanım | GTX 1650, 4 GB VRAM, yerel. Ham veri barındırılan servise gitmez; **Colab kullanılmaz** |
| Referans değerler | Çoğunluk sınıfı: doğruluk %79,6, dengeli doğruluk 0,50, MCC 0. Danışmanın el yazısı çalışması (V00): doğruluk %72, AUC 0,75 |
| Dil | Sistem tanı koymaz; "uzman değerlendirmesini destekleyen karar destek aracı" |

Çıkarım: 49 görüntü ve 10 sağlam örnekle hiçbir sonuç kesin değildir. Bu yüzden tek bir yöntem seçilmez; **birden çok kol aynı bölmeler üzerinde karşılaştırılır** ve her sonuç kontrol modelleriyle birlikte raporlanır.

## 1. Kaynak anahtarı

`kaynak` alanlarında kullanılan kimlikler. Numaralar `docs/literatur/makaleler/indirme_durumu.csv`, `V..` kimlikleri `makaleler/v3/` dosya adlarıyla aynıdır.

| Kimlik | Kaynak | Bu projede dayanak olduğu konu |
|---|---|---|
| V00 | Yıldız Budak, Adak, Sarıgedik 2025 + YL tezi | Danışmanın yöntemi: YOLO11s, LabelImg, Forest CNN, metrik tablosu |
| 01, 02, 03, 11 | Ghanizadeh 2013; Kibby 1999, 2002; Cohen 2000 | DEHB'de saat çiziminde neyin bozulduğu (rakam yerleşimi, akrep-yelkovan) |
| 14 | Amini 2021 | MobileNetV2 donuk + GAP; artırma aralıkları; azınlığı fazla çoğaltma |
| 15 | Chen 2020 | VGG/ResNet/DenseNet karşılaştırması |
| 16 | Sato 2022 | Otomatik kare kırpma, Grad-CAM |
| 18, 19 | Park & Lee 2021; Suermann 2024 | Saat bileşenlerini bölütleme, kural tabanlı ara çıktılar |
| 20 | Harbi 2015 | Saat çizimi bölütleme |
| 29 | Bone 2025 | Telefon fotoğrafı + otomatik kırpma + ViT özniteliği + doğrusal model + iç içe LOOCV |
| 32, V30 | Moetesum 2015, 2020 | İskelet, bağlı bileşen, kural tabanlı öznitelik |
| 34 | Sauvola 2000 | Uyarlamalı eşikleme |
| 42 | Simard 2003 | Elastik bozulma |
| 47 | Vandewiele 2021 | Aşırı örnekleme yalnızca bölme sonrası |
| 49, 52 | Vabalas 2019; Varoquaux 2018 | Küçük örneklemde iç içe CV, hata çubukları |
| 50, 53 | DeGrave 2021; Geirhos 2020 | Kısayol öğrenme denetimi |
| G1, G2 | Grad-CAM; focal loss | Açıklanabilirlik; dengesizlik kaybı |
| V01, V28 | Kunhoth 2023, 2026 | Donmuş DenseNet öznitelikleri + SVM; yumuşak oylama; düşük güvende ikinci model |
| V02 | Vydeki 2024 | Baş katman şablonu: GAP + Dense 128 + Dropout 0,5 |
| V03 | Langer 2024 | Artırma reçetesi (perspektif, bulanıklık, ±10°), TTA ±2°, dengeli batch |
| V06 | Hu 2026 | Saat kırpma kuralı (bağlı bileşen, yoğunluk < 0,6, en-boy oranı); ViT |
| V07 | Ramlan 2026 | Histogram özniteliği + CNN özniteliği birleştirme |
| V08 | Ahmad Khair 2026 | CNN özniteliği + SVM; artırmanın zarar verebilmesi |
| V09 | Caesar 2026 | İki aşamalı ince ayar; olumsuz sonuç örneği |
| V10 | Hendr 2023 | Çizimi kırp + en-boy koruyarak doldur; GoogLeNet son katman eğitimi |
| V17, V19 | Diagnostics 2025; Verma 2026 | Gri + CLAHE + Canny kanal birleştirme; CNN + GLCM hibrit |
| V20 | Ruiz-Vazquez 2020 | Morfolojik birleştirme ile sayfadan çizim bulma |
| V21 | Alwadai 2026 | CNN + kural tabanlı geometri hibriti |
| V23 | Mahendran 2023 | Çizgi kalınlığı artırması |
| V26 | Sensors 2026 | HOG + basit sınıflandırıcı; test yalnızca orijinal görüntü |
| V31 | PMC9838515 | Kamera fotoğrafında sayfa/perspektif düzeltme |

## 2. Veri sözleşmesi ve denetim

- **Manifest** (`manifests/data_v1.csv`): `image_id`, `path`, `label`, `label_name`, `session` (dosya adındaki tarih), `capture_time`, `sha256`, `width`, `height`, `file_kb`. Ham dosyalara dokunulmaz; hash uyuşmazlığında hat durur.
- **Görüntü yükleme tek fonksiyondan** yapılır ve EXIF yönü uygulanır. Kutu koordinatları bu yönlendirilmiş piksel düzleminde tutulur.
- **Kişi kimliği** yoktur. Kırpılmış saatler üzerinde algısal hash ile olası aynı-çizim tekrarları aranır; bulunursa aynı gruba konur ve bölme grup bazlı yapılır.
- **Denetim çıktısı**: sınıf ve oturum çapraz tablosu, sınıf başına parlaklık, keskinlik, renk ortalaması, dosya boyutu.

## 3. Saat bölgesini bulma (ROI)

Üç yöntem, elle çizilen kutulara karşı IoU ile karşılaştırılır.

| Kimlik | Yöntem | Ayar | Kaynak |
|---|---|---|---|
| R0 | **Elle kutu, etikete kör.** Görüntüler karıştırılmış ve anonim adlarla (`0001.jpg` …) dışa aktarılır; kullanıcı her görüntüde saate tek kutu çizer. Çıktı YOLO txt biçimi (LabelImg ile aynı) | Kırpma: kutu + %10 kenar payı, kareye beyazla doldurma | V00, V10 |
| R1 | Klasik: gri → uyarlamalı eşik → morfolojik kapama (yapı elemanı kısa kenarın ~%1,5'i) → bağlı bileşenler → yoğunluk < 0,6 ve en-boy oranı 0,6–1,6 olan en büyük bileşen; bulunamazsa Hough daire | `configs/roi.yaml` | V06, V20, 16 |
| R2 | YOLO11s tek sınıflı "saat" dedektörü (`yolo11s.pt`), dış fold'un eğitim kısmında eğitilir, fold dışı kutu üretir | imgsz 640, 100 epok, sabır 20 | V00 |

Kararlar:
- Sınıflandırma deneylerinin **varsayılan girdisi R0 kırpmasıdır**; böylece kırpma hatası ile sınıflandırma hatası karışmaz.
- R1 ve R2, IoU ortalaması ve IoU ≥ 0,7 başarı oranıyla raporlanır. Uygulama (arayüz) R2'yi, o bulamazsa R1'i kullanır; ikisi de bulamazsa "analiz edilemedi".
- Uçtan uca duyarlılık deneyi: ana kollar bir kez de fold dışı R2 kırpmalarıyla koşulur.
- R0 kutuları tanı etiketi taşımaz; R2'nin eğitimi sınıf bilgisini kullanmaz.

## 4. Ön işleme varyantları

Hepsi kırpılmış saat üzerinde çalışır; parametreler `configs/preprocess.yaml` içindedir.

| Kimlik | İçerik | Kaynak |
|---|---|---|
| P0 | Gri tonlama, hedef boyuta küçültme, /255 | 14, V02 |
| P1 | P0 + aydınlatma düzeltme (gri / büyük medyan bulanıklığıyla kestirilen arka plan) + CLAHE (clip 2,0; 8×8) | V19, V26, V08 |
| P2 | P1 + Sauvola eşikleme (pencere 25, k 0,2) → ikili mürekkep görüntüsü | 34, 32 |
| P3 | Üç kanal: [P1 gri, CLAHE, Canny kenar] | V17, V19 |
| P4 | Kenar koruyucu bilateral filtre + aydınlatma düzeltme + Sauvola maskesiyle kağıt zemini beyazlatma (mürekkep dışı zemin = 255) + 3 kanal [zemin-temiz CLAHE, Sauvola ikili, mesafe dönüşümü] | 34, 50, 53, V17, V19 |

- Varsayılan: el yapımı öznitelikler **P2**, CNN kolları **P1**. Diğerleri ablasyonla denenir.
- P2 ve P4 parlaklık/kağıt dokusu bilgisini ve JPEG zemin bloklarını siler; oturum/kamera kısayoluna karşı en güçlü savunmalardır.
- Boyutlar: CNN öznitelik ve sınıflandırma 224, el yapımı 256, YOLO dedektör 640.
- Geçerlilik: mürekkep oranı < 0,002 ("boş"), > 0,5 ("çok koyu"), Laplacian varyansı < 8,0 ("çok bulanık") veya kırpma < 64 piksel ise `valid=False`; skor üretilmez.

## 5. Veri artırma

Yalnızca dış fold'un eğitim kısmına, bölmeden sonra uygulanır. Doğrulama ve test görüntüleri her zaman orijinaldir. İç çapraz doğrulamada (inner-CV) aynı görüntünün artırılmış kopyaları asla doğrulama katına sızdırılmaz; iç doğrulama yalnızca orijinal eğitim görüntüleri üzerinde ölçülür.

| Kimlik | İçerik | Kaynak |
|---|---|---|
| A0 | Yok | V08 (artırma zarar verebilir) |
| A1 | Geometrik hafif: döndürme ±10°, ölçek 0,85–1,15, kaydırma ±%10, shear ±5° | 14, V01, V03 |
| A2 | A1 + fotometrik: parlaklık/kontrast ±%25, Gauss bulanıklığı σ ≤ 1,5, Gauss gürültüsü, perspektif ≤ 0,05 | V03, V00, 25 |
| A3 | A2 + çizgi: kalınlık (1–2 piksel genişletme/aşındırma), elastik bozulma (α 34, σ 5) | V23, 42 |
| A4 | A2 + yerel grid bükülmesi (5×5 mesh) + 2B aydınlatma/gölge gradyanı + gamma (0,75–1,30) + çizgi kalınlığı + mikro cutout | 35, 44, V23 |
| A5 | Kontrollü stokastik çizim politikası: hafif afin (±8°, 0,88–1,12) ardından {elastik, grid bükülme, çizgi kalınlığı, 2B gölge, gamma, fotometrik, mikro cutout} havuzundan rastgele 1–2 dönüşüm | 44, V03 |
| A6 | Mobil saha ve JPEG dayanıklılığı: A5 + rastgele JPEG sıkıştırma (kalite 25–75) + odak/hareket bulanıklığı (σ 0,6–2,2 / 3–7 px) + genişletilmiş pozlama/gölge | 29, 31, 46, V03 |

- **Yasak:** yatay/dikey çevirme, 90°/180° döndürme, mixup/cutmix, GAN. Saat yönünü ve rakam yerlerini bozarlar ya da bu veri boyutunda fayda göstermemişlerdir (V03).
- **İstisna, yalnızca kontrol deneyi olarak:** Y1a kolu danışmanın tez kodundaki çağrının aynısıdır ve Ultralytics varsayılanlarını (yatay çevirme açık) kullanır. Amaç danışmanın yöntemini birebir tekrarlamak ve çevirmenin etkisini Y1b ile karşılaştırarak göstermektir.
- Artırma kopya sayısı: klasik ve donmuş öznitelik kollarında eğitim görüntüsü başına DEHB 4, sağlam 16 kopya (sınıfları dengeler; 14). Yoğun artırma seçeneğinde (`_heavy`) DEHB 6, sağlam 24 kopya.
- TTA: −2°…+2° arasında 5 sabit döndürme, olasılıkların ortalaması (V03). Ablasyon olarak denenir.
- Her artırma seti **A0 ile karşılaştırılır**; fark tekrarların standart sapması içindeyse "kanıtlanmadı" yazılır.

## 6. Model kolları

`ana` = önceden belirlenmiş birincil kol, `karş.` = karşılaştırma, `abl.` = tek değişkenli ablasyon.

### K: Kontroller (kısayol denetimi)

| Kimlik | Tanım | Kaynak |
|---|---|---|
| K0 | Çoğunluk sınıfı | 52 |
| K1 | "Kör" model: tam sayfanın yalnızca genel istatistikleri (parlaklık ort./sd, RGB ortalamaları, keskinlik, doygunluk, dosya boyutu) → lojistik regresyon. Saat içeriğini görmez | 53, 50 |
| K1s | K1 + oturum ve çekim saati. Oturumun tek başına ne kadar ayırdığını gösterir | 53 |
| K2 | Arka plan modeli: saat kutusu maskelenmiş tam sayfa, F1 ile aynı hat | 50 |
| K3 | Etiket permütasyonu: H1 ve F1 için 1000 permütasyon, p değeri | 49, 52 |

Bir ana kolun "saatten öğrendiği" ancak K1 ve K2'yi eşli bootstrap ile geçerse söylenir.

### H: El yapımı öznitelikler + klasik sınıflandırıcı

Öznitelik grupları:
- **geo** (saate özgü, ~22 öznitelik): mürekkep oranı, dış çerçevenin daireselliği ve elips oranı, mürekkep ağırlık merkezinin kayması, dört çeyrekteki mürekkep ve dengesizliği, çerçeve içi bileşen sayısı (rakam sayısının vekili), bileşenlerin açısal dağılımı (en büyük açısal boşluk), yarıçap ortalaması/sapması, merkezden geçen doğru parçası sayısı, akrep-yelkovan açı farkı ve uzunluk oranı, çizgi kalınlığı ort./sd, iskelet uç ve dal noktaları, sol-sağ ve üst-alt simetri. Eksik bileşen `NaN` verir, fold içinde medyanla doldurulur. Dayanak: 01, 03, 11, 32, V21.
- **tex**: LBP (P=8, R=1, 10 kutu), GLCM (6 istatistik), Hu momentleri (7), entropi, Gabor (4 yön × 2 frekans, ort./sd), HOG → fold içi PCA (10 bileşen). Dayanak: V19, V26, V01.

| Kimlik | Öznitelik | Sınıflandırıcı | Rol | Kaynak |
|---|---|---|---|---|
| H1 | geo + tex, P2, A0 | Lojistik regresyon (L2) | **ana** | 29, V26 |
| H2 | geo + tex | Doğrusal SVM | karş. | V08 |
| H3 | geo + tex | RBF SVM | karş. | V01 |
| H4 | geo + tex | Rastgele orman (300 ağaç) | karş. | V00 |
| H5 | yalnızca geo | Lojistik regresyon | abl. (yorumlanabilir) | 01, 03 |
| H6 | yalnızca tex | Doğrusal SVM | abl. | V26 |
| H7 | H1 + A1 kopyaları | Lojistik regresyon | abl. | 14 |
| H8 | geo+tex, P2, A3 (kalınlık + elastik) | Lojistik regresyon (Youden) | abl. | 42, V23, 01 |
| H9 | geo+tex, P2, A4 (grid + gölge + cutout) | Lojistik regresyon (Youden) | abl. | 35, 44, 01 |
| H10 | geo+tex, P2, A5 (stokastik çizim) | Rastgele orman (Youden) | karş. | 44, V00, 04 |
| H11 | geo+tex, P2, A5 | ExtraTrees (Youden) | karş. | 04, 19 |
| H12 | geo+tex, P2, A0 | Lasso L1 + feat_jitter | abl. | 29, 04 |
| H13 | geo+tex, P2, A6 (kamera+JPEG) | Rastgele orman (Youden) | karş. | 44, 46, 04 |
| H14 | geo+tex, P2, A6 | Sıkı düzenlileştirilmiş RF (`rf_reg`: `max_depth∈{2,3}`, `min_samples_leaf∈{3,5}`, `max_samples=0.7`) | karş. (anti-overfit) | 01, 11, 53 |
| H15 | geo+tex, P2, A6 | Rastgele altuzay torbalı L2-norm LR (`bag_lr`, büzüştürülmüş iç-CV `f1macro`) | karş. (anti-overfit F1) | 01, 11, 53 |

Ortak hat: fold içi medyan doldurma → standartlaştırma → sınıflandırıcı, `class_weight="balanced"`. Izgara: C ∈ {0,005; 0,01; 0,05; 0,1; 0,5; 1; 10}; RBF için gamma ∈ {scale; 0,01}; orman ve ExtraTrees için max_depth ∈ {2; 3; 5; sınırsız}.

### F: Donmuş ön eğitimli CNN öznitelikleri + klasik sınıflandırıcı

Gövde eğitilmez; ImageNet ağırlıklı ağın havuzlanmış özniteliği alınır. Danışmanın "Forest CNN" karşılaştırmasının karşılığıdır.

| Kimlik | Gövde | Sınıflandırıcı | Rol | Kaynak |
|---|---|---|---|---|
| F1 | ResNet50, P1, 224, A0 | Standartlaştırma → lojistik regresyon (L2) | **ana** | 29, V08, V01 |
| F2 | ResNet50 | Rastgele orman ("Forest CNN") | karş. | V00 |
| F3 | ResNet50 | Doğrusal SVM | karş. | V08, V01 |
| F4 | MobileNetV2 | Lojistik regresyon | abl. (gövde) | 14 |
| F5 | DenseNet121 | Lojistik regresyon | abl. | 15, V01 |
| F6 | EfficientNet-B0 | Lojistik regresyon | abl. | V08, 25 |
| F7 | GoogLeNet | Lojistik regresyon | abl. | V10 |
| F8 | ViT-B/16 | Lojistik regresyon | abl. | 29, V06 |
| F9 | F1 + A2 kopyaları | Lojistik regresyon | abl. (artırma) | V03 |
| F10 | F1 + TTA | Lojistik regresyon | abl. | V03 |
| F11 | F1, girdi P3 | Lojistik regresyon | abl. (ön işleme) | V17, V19 |
| F12 | F1, girdi P2 | Lojistik regresyon | abl. | 34 |
| F13 | ResNet50 özniteliği + geo + tex | Lojistik regresyon | karş. (hibrit) | V19, V07, V21 |
| F14 | DenseNet121, P1, A0 | Shrinkage LDA (Youden) | karş. | 15, 52, V01 |
| F15 | DenseNet121, P1, A1 | Lojistik regresyon (Youden) | abl. (artırma) | 15, 14 |
| F16 | DenseNet121, P1, A3 | Lojistik regresyon (Youden) | abl. (artırma) | 15, 42, V23 |
| F17 | DenseNet121, P1, A4 | Lojistik regresyon (Youden) | abl. (artırma) | 15, 35, 44 |
| F18 | DenseNet121, P1, A5 | Lojistik regresyon (Youden) | karş. (artırma) | 15, 44, V01 |
| F19 | DenseNet121, P1, A5 | Shrinkage LDA (Youden) | karş. | 15, 52, 44 |
| F20 | DenseNet121 + TTA, P1, A5 | Lojistik regresyon (Youden) | abl. (A5+TTA) | 15, V03, 44 |
| F21 | EfficientNet-B0, P1, A5 | SelectKBest + LR (Youden) | karş. | V08, 25, 04 |
| F22 | DenseNet121 + geo + tex, P1, A5 | Lojistik regresyon (Youden) | karş. (hibrit) | V19, V21, 01 |
| F23 | DenseNet121 + EfficientNet-B0 + geo + tex, P1, A5 | SelectKBest + Shrinkage LDA (Youden) | karş. (çoklu hibrit) | V01, V28, V19, 52 |
| F24 | DenseNet121, P2 (Sauvola ikili), A5 | Shrinkage LDA (Youden) | abl. (parlaklıksız) | 34, 15, 50 |
| F25 | DenseNet121, P4 (zemin beyazlatma), A6 | Lojistik regresyon (Youden) | karş. (kamera+kısayolsuz) | 15, 34, 50, 53 |
| F26 | DenseNet121, P1, A6 (kamera+JPEG) | Lojistik regresyon (Youden) | karş. (kamera dayanıklı) | 15, 31, 46 |
| F27 | DenseNet121 + EfficientNet-B0 + geo + tex, P4, A6 | SelectKBest + LR (Youden) | karş. (çoklu P4 hibrit) | V01, V19, 50 |
| F28 | DenseNet121, P1, A6 | Fold-içi PCA darboğazı (`k∈{4,8,12}`) + güçlü L2 LR (`pca_lr`, Youden) | karş. (anti-overfit) | 15, 52, 53 |
| F29 | DenseNet121, P1, A6 | 0-hiperparametreli L2 kosinüs prototip sınıflandırıcı (`nc_cosine`, Youden) | karş. (anti-overfit) | 15, 52 |
| F30 | DenseNet121, P4, A6 | P4 zemin beyazlatma + fold-içi PCA darboğazı (`pca_lr`, Youden) | karş. (anti-overfit) | 15, 34, 50, 53 |
| F31 | DenseNet121, P1, A4 | Rastgele altuzay torbalı L2-norm LR (`bag_lr`, büzüştürülmüş iç-CV `f1macro`) | karş. (anti-overfit F1) | 15, 35, 52 |
| F32 | DenseNet121, P1, A6 | Kamera dayanıklı `A6` + rastgele altuzay torbalı L2-norm LR (`bag_lr`, `f1macro`) | karş. (anti-overfit F1) | 15, 46, 52 |
| F33 | DenseNet121, P1, A4 | 0-hiperparametreli kosinüs prototip (`nc_cosine`, büzüştürülmüş iç-CV `f1macro`) | karş. (anti-overfit F1) | 15, 35, 52 |

### T: İnce ayar (yüksek aşırı öğrenme riski; ikincil)

| Kimlik | Tanım | Kaynak |
|---|---|---|
| T1 | MobileNetV2, gövde donuk; baş: GAP + Dense 128 + Dropout 0,5 + sigmoid. Adam 1e-3, batch 16, en çok 50 epok, sabır 10, ağırlıklı BCE, A2 | 14, V02 |
| T2 | T1 + ikinci aşama: son iki blok açılır, Adam 1e-4, en çok 30 epok | V09, 29 |
| T3 | GoogLeNet, yalnızca son katmanlar; Adam 1e-4, batch 20, Dropout 0,5, en çok 100 epok, sabır 15 | V10 |
| T4 | T1, kayıp focal (γ = 2) | G2 |

Erken durdurma, dış eğitim kısmından ayrılan tabakalı %20'lik iç doğrulama ile yapılır; dış test görüntüleri hiçbir kararda kullanılmaz.

### Y: YOLO11 kolları (danışmanın yöntemi)

| Kimlik | Tanım | Rol | Kaynak |
|---|---|---|---|
| Y0 | Tek sınıflı saat dedektörü (R2) | ROI | V00 |
| Y1a | **Tezdeki çağrının aynısı**: `YOLO("yolo11s.pt").train(data, epochs=100, batch=16, imgsz=640)`, diğer her şey Ultralytics varsayılanı. Saat kutusu `dehb`/`kontrol` sınıfıyla etiketlenir, tam sayfa girdi | karş. (birebir tekrar) | V00 |
| Y1b | Y1a ile aynı görev, açık ve güvenli ayarlar: `optimizer="AdamW"`, `lr0=0.001`, `patience=20`, `fliplr=0`, `flipud=0`, `mosaic=0`, `degrees=10`, `translate=0.1`, `scale=0.15`, `shear=5`, `hsv_h=0`, `hsv_s=0`, `hsv_v=0.3` | karş. | V00 |
| Y2 | `yolo11s-cls.pt`, kırpılmış saat (P1), imgsz 224, 100 epok, batch 16, `optimizer="AdamW"`, `lr0=0.001`, `patience=20`, `fliplr=0`, `flipud=0`, `auto_augment=None`, `erasing=0`, `scale=0.85`, `hsv_v=0.3` | **ana** | V00 |
| Y3 | Y2, girdi kırpılmamış tam sayfa (imgsz 640) | abl. (kırpmanın etkisi) | V00, 50 |
| Y4 | `yolo11n-cls.pt`, Y2 ayarları | abl. (kapasite) | V00 |
| Y5 | Y2 + eğitim klasörüne A2 kopyaları | abl. (artırma) | V03 |

- Y1 kollarında görüntü skoru: `s_d` = en yüksek güvenli `dehb` kutusu, `s_k` = en yüksek güvenli `kontrol` kutusu (yoksa 0). Skor `s_d / (s_d + s_k)`. İkisi de 0 ise durum `analiz_edilemedi`, skor 0,5 sayılır ve **sayısı raporlanır**; sessizce düşürülmez. Karışıklık matrisi danışmanınki gibi `conf=0.25` eşiğiyle, AUC `conf=0.001` ile toplanan skorlardan hesaplanır.
- Not: Ultralytics'te `optimizer="auto"` iken `lr0` yok sayılır. Y1a bu yüzden tez kodundaki gibi varsayılanla koşar; Y1b ve Y2'de optimizer açıkça verilir.
- 4 GB VRAM: batch 16 belleğe sığmazsa batch 8 kullanılır ve sapma `config.snapshot.yaml` içine yazılır.

### E: Topluluk

| Kimlik | Tanım | Kaynak |
|---|---|---|
| E1 | H1, F1 ve Y2 fold dışı olasılıklarının ağırlıksız ortalaması | V01, V28 |
| E2 | H1 ve F1 ortalaması (eğitim gerektirmeyen derin kol) | V01 |
| E3 | H10, F18, F21 ve F22 ortalaması (CPU-dostu artırmalı çoklu kol) | V01, V28, 05 |
| E4 | H9, F17, F18 ve F22 ortalaması (A4/A5 çoklu artırma + klinik hibrit) | V01, V28, 52 |
| E5 | H13, F17, F25 ve F26 ortalaması (P4 zemin beyazlatma + A6 kamera/JPEG dayanıklı topluluk) | V01, V28, 53 |
| E6 | H14, F28, F29 ve F30 ortalaması (düşük kapasiteli anti-overfit ve kamera/kısayol dayanıklı topluluk) | V01, V28, 52, 53 |
| E7 | H15, F31, F32 ve F33 ortalaması (rastgele altuzay torbalama + 0-hiperparametre prototip + büzüştürülmüş iç-CV `F1-Makro` eşikli topluluk) | V01, V28, 52, 53 |

Üyeler önceden sabittir; sonuçlara bakarak üye seçilmez.

## 7. Sınıf dengesizliği

Varsayılan `class_weight="balanced"` (klasik kollar) ve ağırlıklı kayıp (T kolları). Ablasyon olarak: (a) azınlık sınıfını daha çok artırma (Bölüm 5), (b) fold içi SMOTE / ADASYN / `feat_jitter` (yalnızca öznitelik kolları; 47), (c) focal loss (T4). Eşik 0,5 ile raporlanır; ayrıca iç CV'de Youden J ile seçilen eşik (`class_weight+youden`) sızıntısız olarak yalnızca iç doğrulama katlarından öğrenilir.

## 8. Doğrulama protokolü

- **Sabit test kümesi yok.** 49 görüntüde %15'lik test kümesi yaklaşık 1–2 sağlam örnek içerir; anlamsızdır.
- **Dış döngü:** tekrarlı tabakalı 5-kat, 10 tekrar (`manifests/splits_v1.csv`, tohum 42). Her fold'da test kısmında 2 sağlam bulunur. Manifest bir kez üretilir, değişmez; tüm kollar aynı bölmeleri kullanır.
- **Hesap bütçesi:** klasik ve donmuş öznitelik kolları 10 tekrarın hepsinde; eğitim gerektiren derin kollar (T, Y) ilk 3 tekrarda koşar. Kollar arası karşılaştırma ortak tekrarlar üzerinde yapılır.
- **İç döngü:** hiperparametre seçimi dış eğitim kısmında tabakalı 4-kat ile. Derin kollarda arama yok; ayarlar bu belgede önceden sabit.
- **Fold içinde öğrenilenler:** doldurma, ölçekleme, PCA, öznitelik seçimi, sınıf ağırlığı, eşik, artırma, SMOTE.
- **İkincil kontrol:** H1 ve F1 için LOOCV (29).
- **Duyarlılık analizi:** yalnızca 03.01.2022 oturumu (39 DEHB + 5 sağlam) ile H1 ve F1 tekrar koşulur; oturum etkisini sınırlamak için.

## 9. Metrikler ve istatistik

- **Birincil:** ROC-AUC, dengeli doğruluk, MCC. Her tekrar için fold dışı tahminler birleştirilip hesaplanır; tekrarlar üzerinden ortalama ± SD verilir.
- **İkincil:** duyarlılık, özgüllük, kesinlik, yanlış pozitif oranı, doğruluk (danışmanın tablosuyla aynı biçim), F1 (DEHB ve makro), PR-AUC (iki sınıf için ayrı), Brier, karışıklık matrisi.
- F1 birincil değildir: herkese "DEHB" diyen model F1 = 0,886 alır.
- **Belirsizlik:** görüntü başına tekrar-ortalaması olasılıklar üzerinde tabakalı bootstrap %95 güven aralığı (2000 örnekleme); özgüllük için Wilson aralığı (n = 10; örn. 9/10 → 0,60–0,98).
- **Şanstan fark:** permütasyon testi (K3). **Kollar arası fark:** eşli bootstrap ile ΔAUC güven aralığı.
- Sayılar yalnızca kaydedilmiş `predictions.csv` dosyalarından üretilir.

## 10. Kazananı seçme ve raporlama kuralı

1. Ana kollar önceden bellidir: **H1, F1, Y2**. Y1a/Y1b danışmanın yönteminin karşılığı olarak her tabloda yer alır.
2. Bir kol ancak K0, K1 ve K2'yi eşli bootstrap aralığı sıfırı dışlayacak şekilde geçerse "saat çiziminden ayırt ediyor" denir. Geçemezse sonuç "kısayol riski ayrıştırılamadı" diye raporlanır.
3. Uygulamaya girecek hat: AUC ortalaması en yüksek ana kol. Farklar güven aralığı içindeyse daha basit ve yorumlanabilir olan (H1 > F1 > Y2 > E1) seçilir.
4. Ablasyon sonuçları ana tablonun ayarlarını geriye dönük değiştirmez; ayrı tabloda verilir.
5. Komşu alan (yetişkin demans) sonuçları beklenti olarak sunulmaz. Tüm bulgular keşif niteliğindedir.

## 11. Açıklanabilirlik

- H kolları: lojistik regresyon katsayıları ve permütasyon önemi; hangi çizim özelliğinin kararı yönlendirdiği 01/03/11 bulgularıyla karşılaştırılır.
- F, T ve Y2 kolları: Grad-CAM (G1). Y3 (tam sayfa) için ısı haritası enerjisinin saat kutusu içinde kalan oranı raporlanır (16, 50).
- Y1 kolları: tahmin kutuları ve güven skorları.

## 12. Uygulama (arayüz, GPU'suz sunucu ve mobil entegrasyon)

- **Yerel Arayüz (Streamlit):** `app/main.py`. Akış: fotoğraf yükle → saat bul (R2, sonra R1) → ön işleme → seçilen hat → olasılık, öznitelik tablosu, kırpılmış saat, ısı haritası, uyarı metni.
- **GPU'suz Sunucu API ve Mobil PWA:** `src/cdt/api.py` (`cdt serve`). Yalnızca CPU, RAM ve depolama bulunan sunucu için `torch.inference_mode()` + klasik `R1` bulucu (veya varsa `y0.pt`) ile `/api/v1/analyze`, `/api/v1/health`, `/api/v1/model-info` REST uç noktaları ve mobil kamera destekli `/mobile` web arayüzü; Flutter ve React Native istemci şablonları (`mobile/`).
- Geçersiz girdide ya da saat bulunamadığında "analiz edilemedi". Düşük güvenli tahminde (olasılık 0,4–0,6) "uzman incelemesi önerilir" (V28). Ham fotoğraflar bellekte işlenir, sunucu diskinde saklanmaz.

## 13. Danışmana sorulacak açık sorular

1. Görüntü başına bir çocuk mu var, yoksa aynı çocuğun birden çok sayfası olabilir mi?
2. Yaş, sınıf düzeyi ve cinsiyet bilgisi paylaşılabilir mi? (Saat çizimi yaşla güçlü değişir; 11.)
3. Veri, V00'daki el yazısı çalışmasıyla aynı çocuklardan mı? Sayfadaki yazılar o görev mi?
4. Daha fazla sağlam örnek toplanabilir mi? (10 örnek özgüllük tahminini çok belirsiz bırakıyor.)

## Değişiklik günlüğü

- 17.11.2026: v1. Üç derin araştırma turu, `docs/literatur/makaleler/` altındaki tam metinler ve danışmanın çalışması (V00) temel alınarak yazıldı. Ön eğitimli ağırlıkların serbest olduğu danışmandan teyit edildi.
- 30.11.2026: v2. Açık kontur geometrik öznitelik düzeltmesi ve 8 yeni klinik öznitelik, A4/A5 veri artırma setleri, gruplu sızıntısız iç-CV, Shrinkage LDA / L1 / SelectKBest / ExtraTrees, iç-CV Youden eşik kalibrasyonu, yeni karşılaştırma/ablasyon deneyleri (`H8–H12`, `F14–F24`, `E3–E4`) ve GPU'suz CPU sunucu + FastAPI/mobil entegrasyon mimarisi eklendi (`docs/literatur/ileri_literatur_ve_yontemler.md`). Ana kollar (`H1, F1, Y2`) değişmeden korundu.
- 01.12.2026: v3. Zorlama testlerinde tespit edilen 5 bulgu için iyileştirmeler: `youden_threshold` `np.inf` ve `0.85` tavan hatası giderildi; `P4` (bilateral + kağıt zemini beyazlatma + 3 kanal) ön işleme ve `A6` (JPEG + odak/hareket bulanıklığı) artırma setleri eklendi; `R1` klasik bulucuya masa kenarı temizliği ve şekil/halka puanlaması eklendi; `H13, F25–F27, E5` deneyleri ile FastAPI warmup ve manuel `box` desteği tanımlandı.
- 03.12.2026: v4. Düşük kapasiteli aşırı öğrenme karşıtı modeller (`pca_lr`, `nc_cosine`, `rf_reg`), `H14, F28–F30, E6` kolları ve 6'lı anti-overfitting test protokolü (Train–OOF açığı + ECE, LPOCV, Cross-Session `20220103↔20220309`, görünmemiş taze tohum CV + Double-Nested Seçici, algısal hash/kosinüs yakın-kopya denetimi, tam boru hattı permütasyon testi) eklendi.
- 03.12.2026: v5. Aşırı öğrenmeyi azaltarak F1-Makro, F1 (DEHB) ve MCC'yi iyileştirmek üzere rastgele altuzay torbalı L2-norm LR (`bag_lr`), `0.50`'ye %25 büzüştürülmüş iç-CV `F1-Makro` eşik kalibrasyonu (`f1macro_threshold`) ve `H15, F31–F33, E7` kolları eklendi.
