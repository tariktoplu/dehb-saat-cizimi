---
baslik: Saat Çizimlerinin Görüntü İşleme ile Analizi
alt_baslik: BSM 401 Bilgisayar Mühendisliği Tasarımı — 3. Ara Rapor (Uygulama ve Geliştirme)
ogrenci: Tarık Toplu
danisman: M. Fatih Adak
kurum: Sakarya Üniversitesi, Bilgisayar ve Bilişim Bilimleri Fakültesi, Bilgisayar Mühendisliği Bölümü
tarih: 19.11.2026
---

> Bu sistem tanı koymaz. Çocukların saat çizimi fotoğraflarından, uzman değerlendirmesini destekleyecek bir karar destek aracının yapılabilirliği incelenmektedir. Bütün sonuçlar 49 görüntülük küçük bir veriye dayanır ve keşif niteliğindedir.

# 1. Giriş

İkinci ara rapordan bu yana proje literatür ve tasarım aşamasından uygulama aşamasına geçti. Bu dönemde yapılanlar:

- **Veri seti geldi:** 49 telefon fotoğrafı (39 DEHB, 10 sağlam). Sayfalarda saatin yanında alakasız yazılar ve hesaplamalar bulunuyor; modelin yalnızca saate bakması gerekiyor.
- **Hedefli literatür taraması:** Statik çizim veya el yazısı görüntüsünden sınıflandırma yapan çalışmalar üç tur halinde tarandı ve görüntü tabanlı makalelerin tam metinleri incelendi. Bulgular bir yöntem karar belgesinde toplandı. Danışmanın grubunun DEHB el yazısı çalışması [1] projenin temel karşılaştırma yöntemi olarak alındı.
- **Yazılım altyapısı:** Python ile `cdt` paketi geliştirildi. Kapsamı: veri sözleşmesi, bölme protokolü, saat bölgesi bulma, ön işleme, öznitelik çıkarımı, altı model kolu, metrikler ve istatistik, Streamlit arayüzü. 100 otomatik test yazıldı.
- **Veri denetimi:** Sınıf ile fotoğraf çekim koşulları arasında güçlü bir karıştırıcı bulundu (Bölüm 4).
- **İlk sonuçlar:** Altı koldaki 40'a yakın deney ve kontrol modeli çalıştırıldı (Bölüm 4.4). En önemli bulgu: saat çizimini hiç görmeyen bir model, fotoğraf istatistikleriyle saat kollarından daha iyi ayırt ediyor.

Proje, 1. raporda tanımlanan kapsamdan farklı olarak yalnızca OpenCV ile görüntü işleme yapmıyor; makine öğrenmesi ile sınıflandırma da içeriyor. Bu kapsam genişletmesi Bölüm 7'de değişiklik yönetimi altında kayda geçirildi.

# 2. Projenin gerçekleştirilen kısmı

## 2.1 Geliştirme ortamının kurulumu ve yapılandırılması

| Bileşen | Seçim | Not |
|---|---|---|
| İşletim sistemi | Linux (CachyOS) | Yerel çalışma; veri hiçbir bulut servisine gönderilmez |
| Donanım | NVIDIA GTX 1650 (4 GB), 8 çekirdek CPU | 4 GB bellek için batch 16 → 8'e düşme mekanizması |
| Dil ve ortam | Python 3.12, `uv` sanal ortamı | `pyproject.toml` ve `uv.lock` ile birebir yeniden kurulabilir |
| Sürüm kontrolü | Git | Her görev ayrı commit |
| Test | pytest | `uv run pytest`; ağ veya GPU isteyen testler `slow` etiketli |

Kurulum: `uv sync` → `uv run cdt --help`. Bütün sabitler (eşikler, ızgaralar, artırma aralıkları, tohum = 42) `configs/*.yaml` dosyalarında tutuluyor; kodda sabit değer yok.

## 2.2 Kod yapısı

```
configs/        data, roi, preprocess, augment, eval, experiments (deney kataloğu)
src/cdt/        config, data, audit, splits, roi, annotate, preprocess, augment,
                features_handcrafted, features_deep, models_classic, models_finetune,
                yolo_arms, ensemble, metrics, evaluate, explain, predict, cli
app/main.py     Streamlit arayüzü
tests/          100 test + sentetik saat/sayfa üreticisi
manifests/      data_v1.csv (veri), splits_v1.csv (bölmeler; değişmez)
annotations/    saat kutuları (YOLO biçimi) ve kör eşleme tablosu
runs/           her deney: predictions.csv, metrics.json, config.snapshot.yaml
docs/           literatür, karar belgesi, plan, raporlar
```

Her deneyin kimliği `configs/experiments.yaml` içinde tanımlıdır (K0…E2) ve hangi kaynağa dayandığını gösteren bir `kaynak` alanı taşır. `cdt run <kimlik>` komutu deneyi bütün bölmelerde çalıştırır ve sonuçları `runs/` altına yazar. Rapordaki her sayı bu dosyalardan otomatik üretilir.

## 2.3 Kullanılan teknolojiler

| Teknoloji | Kullanım amacı |
|---|---|
| OpenCV, scikit-image | Görüntü yükleme, aydınlatma düzeltme, CLAHE, Sauvola eşikleme, bağlı bileşenler, Hough, iskelet, LBP/GLCM/HOG/Gabor |
| scikit-learn, imbalanced-learn | Lojistik regresyon, SVM, rastgele orman, iç içe CV, SMOTE |
| PyTorch, torchvision | ImageNet ön eğitimli CNN'ler (ResNet50, MobileNetV2, DenseNet121, EfficientNet-B0, GoogLeNet, ViT-B/16), ince ayar, Grad-CAM |
| Ultralytics YOLO11 | Danışmanın yöntemi [1]: saat dedektörü ve DEHB/kontrol sınıflandırması |
| pandas, NumPy, SciPy | Veri tabloları, bootstrap, Wilson aralığı, permütasyon testi |
| Streamlit | Karar destek arayüzü |

## 2.4 Algoritma ve yöntem açıklamaları

### Saat bölgesini bulma (R1, klasik bulucu)

Hu vd. [2] ve Ruiz-Vazquez vd. [3] çalışmalarından uyarlandı.

```
GİRDİ: sayfa fotoğrafı
1. Uzun kenarı 1000 piksele küçült, gri tona çevir
2. Uyarlamalı eşikleme ile mürekkep maskesi çıkar
3. Morfolojik kapama (kısa kenarın %1,5'i) → yakın çizgileri birleştir
4. Bağlı bileşenleri bul; her biri için sınırlayıcı kutu
5. Aday koşulları: kısa kenar ≥ sayfanın %8'i, uzun kenar ≤ %70'i,
   en-boy oranı 0,6–1,6, mürekkep yoğunluğu 0,005–0,6
6. Koşulu sağlayan en büyük bileşen = saat; yoksa Hough daire dene
ÇIKTI: normalize kutu (xc, yc, w, h) ya da "bulunamadı"
```

### Kör etiketleme (R0)

Saat kutuları elle çizildi. Görüntüler karışık sırada, `0001.jpg` gibi anonim adlarla ve sınıf bilgisi olmadan gösterildi; etiketleyen kişi hangi görüntünün hangi sınıfa ait olduğunu bilmedi. Kutular yalnızca saatin yerini içerir, tanı bilgisi içermez.

### Ön işleme

```
1. Kare kırpma: kutu + %10 pay, taşan kısım beyazla doldurulur
2. Aydınlatma düzeltme: arka plan = kapama + Gauss bulanıklığı; görüntü / arka plan
3. P1 = CLAHE(düzeltilmiş)             (CNN kolları)
4. P2 = Sauvola(düzeltilmiş) → ikili   (geometrik öznitelikler)
5. P3 = [düzeltilmiş, CLAHE, Canny] üç kanal
6. Geçerlilik: mürekkep oranı < 0,002 → "boş"; > 0,5 veya ham ortalama < 40 → "çok koyu"
```

### El yapımı öznitelikler

Klinik literatürde DEHB'de rakam yerleşimi ile akrep ve yelkovan ayarının bozulduğu bildiriliyor [4, 5]. Bu bulgulara dayanarak 22 geometrik öznitelik tanımlandı:
- Dış çerçeve: dairesellik, elips oranı.
- Konum ve denge: mürekkep ağırlık merkezinin kayması, dört çeyrekte mürekkep dağılımı ve dengesizliği.
- Rakamlar: çerçeve içi bileşen sayısı (rakam sayısının vekili), çevredeki bileşenlerin açısal dağılımı ve en büyük açısal boşluk, yarıçap tutarlılığı.
- Akrep ve yelkovan: merkezden çıkan doğru parçalarının sayısı, aralarındaki açı farkı, uzunluk oranı.
- Çizgi: kalınlık; iskeletin uç ve dal noktaları.
- Simetri: sol-sağ ve üst-alt.

Bunlara doku öznitelikleri (LBP, GLCM, Hu momentleri, entropi, Gabor, HOG→PCA) eklendi.

### Veri artırma

Yalnızca eğitim katına uygulanır; test görüntüleri her zaman orijinaldir.
- **A1:** döndürme ±10°, ölçek 0,85–1,15, kaydırma ±%10, shear ±5°. Çizim kare dışına taşarsa parametreler yeniden örneklenir.
- **A2:** A1'e ek olarak parlaklık ve kontrast ±%25, Gauss bulanıklığı, Gauss gürültüsü, perspektif.
- **A3:** A2'ye ek olarak çizgi kalınlığı ve elastik bozulma [6].

**Çevirme ve 90°/180° döndürme kullanılmaz:** saat yönünü ve rakam yerlerini bozarlar. Az örnekli sınıfa daha çok kopya üretilir (sağlam 16, DEHB 4).

### Model kolları

| Kol | Tanım | Dayanak |
|---|---|---|
| K (kontrol) | K0 çoğunluk sınıfı; K1 yalnız sayfa istatistikleri (saati görmez); K1s + çekim oturumu; K2 saat maskelenmiş sayfa; K3 etiket permütasyonu | Kısayol öğrenme [7, 8] |
| H | El yapımı öznitelik + LR / doğrusal SVM / RBF SVM / RF | [4, 5, 9] |
| F | Donmuş ImageNet CNN öznitelikleri + LR / SVM / RF. F2, danışmanın "Forest CNN" karşılaştırmasının karşılığı | [1, 10, 11] |
| T | İnce ayar: MobileNetV2 (GAP + Dense 128 + Dropout 0,5), GoogLeNet; ağırlıklı BCE / focal loss | [12, 13] |
| Y | YOLO11: Y1a danışmanın çağrısının birebir tekrarı; Y1b çevirme kapalı güvenli ayarlar; Y2 kırpılmış saatte YOLO11s-cls | [1] |
| E | Topluluk: H1, F1 ve Y2 olasılıklarının ortalaması | [11] |

### Doğrulama protokolü

```
dış döngü: tabakalı 5-kat × 10 tekrar (her test katında 2 sağlam)
  her kat için:
    eğitim kısmında: doldurma, ölçekleme, PCA, sınıf ağırlığı, artırma öğrenilir
    iç döngü: tabakalı 4-kat ile hiperparametre seçimi (ROC-AUC)
    derin kollar: eğitimden ayrılan %20 ile erken durdurma
    test kısmı: yalnızca tahmin; etiket koşucu dışına çıkmaz
metrikler: her tekrarda birleşik kat-dışı tahminler → AUC, dengeli doğruluk, MCC
belirsizlik: bootstrap %95 GA; özgüllük için Wilson; şanstan fark için permütasyon
```

Sabit test kümesi kullanılmadı. 49 görüntüde %15'lik bir test kümesi yalnızca 1–2 sağlam örnek içerirdi ve anlamlı bir ölçüm sağlamazdı [14, 15].

# 3. Gerçekleştirilen çalışmaların ekran görüntüleri

![Şekil 1. Sistem mimarisi](fig/mimari.png)

![Şekil 2. Tek fotoğraf analiz akışı](fig/akis.png)

![Şekil 6. Arayüz — geçerli girdi. Sayfa, kodla üretilmiş sentetik bir test sayfasıdır; gerçek çocuk çizimi gösterilmemektedir. Skor yalnızca akışı göstermek içindir.](fig/arayuz_1.png)

![Şekil 7. Arayüz — geçersiz girdi. Boş sayfada sistem skor üretmez ve "analiz edilemedi" döndürür.](fig/arayuz_bos.png)

Komut satırı akışı:

```
uv run cdt manifest        # veri manifesti + SHA-256
uv run cdt audit           # sınıf × oturum tablosu, fotoğraf istatistikleri
uv run cdt splits          # değişmez bölme manifesti
uv run cdt blind-export    # karışık, anonim etiketleme kopyaları
uv run cdt annotate        # kör saat kutusu etiketleme aracı
uv run cdt roi-eval        # klasik bulucu vs. elle kutular (IoU)
uv run cdt run K1 H1 F1    # deneyleri çalıştır
uv run cdt tables          # rapor tablolarını üret
```

# 4. Test senaryoları ve test sonuçları

## 4.1 Yazılım testleri

<!-- INCLUDE testler.md -->

## 4.2 Veri denetimi

- Fotoğrafların tümü 3120×4160 piksel. Sınıf dağılımı 39 DEHB, 10 sağlam.
- **Çekim oturumu sınıfla karışık:** 39 DEHB fotoğrafının tamamı 03.01.2022'de çekilmiş. Sağlamların 5'i aynı gün, 5'i 09.03.2022'de çekilmiş.
- Fotoğrafın genel istatistikleri sınıflar arasında belirgin biçimde farklı (Şekil 4). Sayfa parlaklığının standart sapması DEHB'de 57,5 ± 4,6, sağlamda 68,6 ± 3,5.
- Aynı çizimin tekrarı bulunmadı: en benzer iki çizim arasındaki fark 78/256 bit, eşik 20.

![Şekil 4. Sınıflara göre fotoğraf istatistikleri (saat içeriği değil)](fig/denetim.png)

## 4.3 Saat bölgesi bulma

Klasik bulucu (R1), etikete kör çizilmiş elle kutulara (R0) karşı ölçüldü: ortalama IoU **0,83**; görüntülerin **%92**'sinde IoU ≥ 0,7. Elle kutulardan alınan 49 kırpmanın tamamı ön işlemenin geçerlilik denetiminden geçti.

## 4.4 Ön deney sonuçları

<!-- INCLUDE tablolar.md -->

<!-- INCLUDE kontroller.md -->

![Şekil 5. Kolların AUC karşılaştırması](fig/sonuc_auc.png)

<!-- INCLUDE yorum.md -->

# 5. Karşılaşılan problemler ve çözüm önerileri

| Problem | Çözüm | Durum |
|---|---|---|
| Sayfalarda saatin yanında alakasız yazı ve hesaplar var | Saat bölgesi bulma (elle, klasik, YOLO11), kare kırpma, maskeli sayfa kontrolü | Çözüldü |
| Sınıf ile çekim oturumu ve fotoğraf koşulları karışık; saati görmeyen model AUC 0,945 alıyor | Kontrol modelleri (K1, K2), Sauvola ikili girdi, yalnız 03.01.2022 oturumuyla duyarlılık analizi, danışmandan aynı koşullarda ek sağlam örnek talebi | Kısmen; veri toplamayla çözülebilir |
| Çok az ve dengesiz veri (10 sağlam) | Sabit test yerine tekrarlı CV, sınıf ağırlığı, az örnekli sınıfa fazla artırma, Wilson ve bootstrap aralıkları | Çözüldü (yöntemsel) |
| Kişi kimliği ve yaş yok | Görüntü başına bir çocuk varsayımı; algısal hash ile kopya taraması (kopya yok) | Danışmana soruldu |
| Klasik bulucu ilk sürümde tüm sayfayı seçiyordu | Aday kutuya üst boyut sınırı eklendi; IoU 0,83 | Çözüldü |
| OpenCV 5'te API değişikliği (HoughLinesP çıktı biçimi) | Sürümden bağımsız okuma | Çözüldü |
| GPU belleği 4 GB | YOLO ve ince ayarda batch 16 → 8 otomatik düşüş, kayıt altında | Çözüldü |
| Ultralytics'te yatay çevirme varsayılan olarak açık | Danışman yöntemi birebir (Y1a) ve çevirme kapalı (Y1b) olarak ayrı koşuluyor | Çözüldü |

# 6. Mühendislik standartları

- **Yazılım yaşam döngüsü ve kalite:** ISO/IEC/IEEE 12207 süreç yaklaşımı. Gereksinim, tasarım (karar belgesi), uygulama, doğrulama (otomatik testler) ve kayıt (git) adımları ayrı ayrı izlenebilir. Ürün kalitesi değerlendirmesinde ISO/IEC 25010'un işlevsel uygunluk, güvenilirlik ve sürdürülebilirlik nitelikleri esas alındı.
- **Yazılım testi:** ISO/IEC/IEEE 29119 kavramlarıyla birim testleri ve sentetik veriyle entegrasyon testleri.
- **Kişisel veri:** 6698 sayılı KVKK ve GDPR ilkeleri. Ham veri yalnızca yerel bilgisayarda işleniyor; hiçbir harici servise ve yapay zekâ API'sine gönderilmiyor. Raporlarda gerçek çocuk çizimi gösterilmiyor.
- **Tıbbi yazılım bağlamı:** Sistem tıbbi cihaz olarak tasarlanmamıştır ve tanı koymaz. IEC 62304 ve tıbbi cihaz mevzuatının gerektirdiği klinik doğrulama yapılmadığı açıkça belirtiliyor; arayüz her çıktıda uyarı gösteriyor.
- **Makine öğrenmesi raporlaması:** Sızıntısız değerlendirme ilkeleri [14, 15] ve TRIPOD+AI raporlama listesinin örneklem, doğrulama ve belirsizlik maddeleri izlendi.
- **Kod standardı:** PEP 8; tip ipuçları; yapılandırma kodun dışında (YAML); sabit tohum (42).

# 7. Değişiklik yönetimi

- **Tek karar kaydı:** Teknik kararlar `docs/literatur/yontem_kararlari.md` dosyasındadır. Bir karar değişirse önce bu belge (tarihli değişiklik günlüğüyle), sonra `configs/experiments.yaml`, sonra uygulama planı güncellenir.
- **Değişmez manifestler:** Veri manifesti SHA-256 ile korunuyor. Veri değişirse hat durur. Bölme manifesti bir kez üretildi; yeniden üretim gerekirse yeni sürüm adıyla (`splits_v2`) ve gerekçesiyle yapılır.
- **Deney izlenebilirliği:** Her koşu kendi klasörüne o anki yapılandırmanın bir kopyasını (`config.snapshot.yaml`) yazar. Raporlanan sayılar yalnızca bu klasörlerden üretilir.
- **Ön kayıtlı karşılaştırma:** Ana kollar (H1, F1, Y2) ve topluluk üyeleri sonuçlar görülmeden belirlendi. Ablasyonlar ana tabloyu geriye dönük değiştirmez.
- **Sürüm kontrolü:** Her görev ayrı commit. Plan dosyasında görev durum tablosu ve tarihli günlük tutuluyor.
- **Kapsam değişikliği:** Projeye makine öğrenmesi ile sınıflandırma eklenmesi ve danışmanın YOLO11 yönteminin karşılaştırma kolu olarak alınması bu kanaldan kayda geçirildi.

# 8. Güncellenmiş proje planı

![Şekil 3. Güncellenmiş zaman çizelgesi](fig/gantt.png)

| Dönem | İş | Çıktı |
|---|---|---|
| 20.11 – 24.11 | Kısayol azaltma deneyleri: saat içinde normalize girdi, yalnızca ikili (P2) girdiyle derin kollar, oturum içi analizlerin genişletilmesi | Ek tablo |
| 21.11 – 03.12 | Kalan ablasyonlar (ROI × kol, ön işleme, artırma, TTA, dengesizlik), tam permütasyon testleri | Ablasyon tabloları, kazanan hat |
| 01.12 – 05.12 | Grad-CAM, öznitelik önemi, hata analizi | Açıklanabilirlik bölümü |
| 03.12 – 07.12 | Kazanan hattın arayüze aktarılması, çevrimdışı duman testi | Çalışan prototip |
| 06.12 – 10.12 | 4. rapor; 11.12 sunumu | Final rapor ve sunum |

**Danışmana sorular:**
1. Aynı çocuğun birden fazla fotoğrafı var mı?
2. Yaş ve sınıf bilgisi paylaşılabilir mi?
3. Veri, el yazısı çalışmasıyla [1] aynı çocuklardan mı geliyor?
4. Aynı koşullarda çekilmiş ek sağlam örnek toplanabilir mi?

# 9. Kaynaklar

1. Ö. Yıldız Budak, M. F. Adak, E. Sarıgedik, "A Novel Approach to ADHD Detection Using Handwriting and Image Processing," in *Proc. 7th Int. Congress on Human-Computer Interaction, Optimization and Robotic Applications (ICHORA)*, IEEE, 2025, doi: 10.1109/ICHORA65333.2025.11017072.
2. M. Hu et al., "A novel vision transformer model produces clock drawing test scores as accurate as expert human coders," *Scientific Reports*, vol. 16, art. 4032, 2026, doi: 10.1038/s41598-025-34064-6.
3. D. Ruíz-Vazquez et al., "Exploring Convolutional Neural Networks Architectures for the Classification of Hand-Drawn Shapes in Learning Therapy Applications," *Computación y Sistemas*, vol. 24, no. 4, pp. 1483–1497, 2020.
4. A. Ghanizadeh, S. Safavi, M. Berk, "Clock face drawing test performance in children with ADHD," *Basic and Clinical Neuroscience*, vol. 4, no. 1, 2013.
5. M. Y. Kibby, M. J. Cohen, G. W. Hynd, "Clock face drawing in children with attention-deficit/hyperactivity disorder," *Archives of Clinical Neuropsychology*, vol. 17, no. 6, pp. 531–546, 2002.
6. P. Y. Simard, D. Steinkraus, J. C. Platt, "Best practices for convolutional neural networks applied to visual document analysis," in *Proc. ICDAR*, 2003.
7. R. Geirhos et al., "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, pp. 665–673, 2020.
8. A. J. DeGrave, J. D. Janizek, S.-I. Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal," *Nature Machine Intelligence*, vol. 3, pp. 610–619, 2021.
9. J. Kunhoth, S. Al-Maadeed, M. Saleh, Y. Akbari, "CNN feature and classifier fusion on novel transformed image dataset for dysgraphia diagnosis in children," *Expert Systems with Applications*, vol. 231, art. 120740, 2023.
10. M. B. Bone et al., "A vision transformer approach for fully automated and scalable dementia screening using clock drawing test images," *Alzheimer's & Dementia: DADM*, vol. 17, e70171, 2025.
11. S. Amini et al., "An AI-assisted method for dementia detection using images from the clock drawing test," *Journal of Alzheimer's Disease*, vol. 83, no. 2, pp. 581–589, 2021, doi: 10.3233/JAD-210299.
12. A. Hendr, U. Ozgunalp, M. Erbilek Kaya, "Diagnosis of Autism Spectrum Disorder Using Convolutional Neural Networks," *Electronics*, vol. 12, no. 3, art. 612, 2023.
13. N. Langer et al., "A deep learning approach for automated scoring of the Rey–Osterrieth complex figure," *eLife*, vol. 13, RP96017, 2024.
14. A. Vabalas, E. Gowen, E. Poliakoff, A. J. Casson, "Machine learning algorithm validation with a limited sample size," *PLoS ONE*, vol. 14, no. 11, e0224365, 2019.
15. G. Varoquaux, "Cross-validation failure: Small sample sizes lead to large error bars," *NeuroImage*, vol. 180, pp. 68–77, 2018.
