---
baslik: Saat Çizimlerinden Görüntü İşleme Teknikleri ile DEHB Tespiti
alt_baslik: BSM 401 Bilgisayar Mühendisliği Tasarımı 4. Ara Rapor
ogrenci: Tarık Toplu
danisman: M. Fatih Adak
kurum: Sakarya Üniversitesi Bilgisayar ve Bilişim Bilimleri Fakültesi Bilgisayar Mühendisliği Bölümü
tarih: 10.12.2026
---

> Bu sistem tanı koymaz. Çocukların saat çizimi fotoğraflarından, çocuk psikiyatrisi ve nöropsikoloji uzmanlarının değerlendirmesini destekleyecek bir karar destek aracının yapılabilirliği incelenmektedir. Elde edilen bulgular 49 görüntülük keşif niteliğindeki bir veri setine dayanır ve klinik tanı yerine geçmez.

# 1. Giriş

Bu projede çocukların kağıt üzerinde yaptıkları Saat Çizimi Testi (Clock Drawing Test, CDT) fotoğraflarından Dikkat Eksikliği ve Hiperaktivite Bozukluğu (DEHB) ile sağlam (kontrol) gruplarını ayırt etmeye yardımcı bir karar destek sisteminin geliştirilmesi ve bilimsel olarak denetlenmesi amaçlanmıştır. Proje boyunca ham görüntülerin yerel ortam dışına çıkarılmaması, veri sızıntısının (data leakage) sıfırlanması, arka plan ipuçlarından kaynaklanan kısayol öğrenmenin (shortcut learning) denetlenmesi ve sistemin düşük kaynaklı donanımlarda cep telefonundan kullanılabilir bir prototipe dönüştürülmesi ilkeleri izlenmiştir.

Üçüncü ara raporda 49 telefon fotoğrafından oluşan veri seti (39 DEHB, 10 sağlam) üzerinde temel boru hattı kurulmuş; el yapımı geometrik/doku öznitelikleri (`H`), donmuş ön eğitimli evrişimli ağlar (`F`), ince ayar (`T`) ve danışmanın el yazısı çalışmasındaki [1] YOLO11 yaklaşımı (`Y`) ilk kez karşılaştırılmıştı. O dönemdeki temel saat kolları (`H1`, `F1`, `Y2`) 0,63 ROC-AUC düzeyinde ve sabit `0,50` karar eşiği nedeniyle çok düşük özgüllükte (`0,00–0,27`) kalırken, saati hiç görmeyen sayfa istatistiği kontrolü (`K1`) çekim oturumu karışıklığı nedeniyle `0,945` ROC-AUC değerine ulaşmıştı.

Üçüncü ara rapordan bugüne kadar gerçekleştirilen çalışmalarla uçtan uca çalışan bir prototip elde edilmiştir:

- **Geometrik ve görüntü işleme iyileştirmeleri:** Çocuk çizimlerindeki kapanmamış (açık) saat çemberleri için konveks zarf tabanlı iç-maske düzeltmesi ve 8 yeni klinik öznitelik eklendi; klasik saat bulucu (`R1`) sayfa kenarı gölgelerini eleyecek biçimde güncellenerek ortalama örtüşme (IoU) **0,83'ten 0,853'e** (`49/49` tespit, `%93,9` başarı) çıkarıldı.
- **Kısayol bastırma ve kamera dayanıklılığı:** Kağıt dokusu ve aydınlatma farklarını bastıran `P4` zemin beyazlatma ön işlemesi, bulanıklık reddi (`σ_Lap < 8,0`) ve telefon kamerası bozulmalarını taklit eden `A4`, `A5`, `A6` veri artırma rejimleri geliştirildi.
- **Eşik kalibrasyonu ve F1/özgüllük sıçraması:** İç çapraz doğrulamada gruplu sızıntısız Youden eşiği seçimiyle özgüllük `0,27` bandından **`0,64–0,76`** bandına, `F1-Makro` skoru ise `0,56–0,60` bandından **`0,779–0,790`** düzeyine taşındı (`E4` ROC-AUC **0,909**, `F1-DEHB` **0,917**, `F1-Makro` **0,790**; `E5` ROC-AUC **0,890**, `F1-DEHB` **0,910**, `F1-Makro` **0,779**).
- **Aşırı öğrenme (overfitting) engelleme ve 6 yönlü denetim:** Küçük örneklemde ezberlemeyi önlemek için düşük kapasiteli sınıflandırıcılar (`pca_lr`, 0-parametreli `nc_cosine`, sığ `rf_reg`, `bag_lr`) tasarlandı; eğitim-test genelleme açığı bazı kollarda **`+0,342`'den `+0,097`'ye** indirildi; seçilen kollarda tam boru hattı etiket permütasyon testi sızıntı belirtisi göstermedi (`null AUC ≈ 0,47–0,50`). Buna karşın hiçbir saat kolu, saati görmeyen `K1` kontrolünü geçememiştir.
- **Sunucu ve kurulabilir mobil uygulama (PWA) dağıtımı:** Sınanan beş yapay kamera bozulmasında `0/10` etiket dönmesi gösteren **`E5`** topluluğu üretim paketi (`models/final/`) olarak dışa aktarıldı; GPU gerektirmeyen FastAPI REST servisi (~`731,5 ms` CPU çıkarım süresi) ve telefon ana ekranına kurulabilen ~13 KB boyutunda hafif Mobil PWA arayüzü devreye alındı. Otomatik test sayısı **141 geçen teste (0 hata)** ulaştı.

# 2. Tamamlanmış Sistem Mimarisi ve Uygulama Detayları

## 2.1 Nihai sistem mimarisi ve yazılım yapısı

Geliştirilen yazılım, deneysel tekrarlanabilirlik ile gerçek zamanlı mobil/web karar destek sunumunu tek bir Python 3.12 paketi (`cdt`) altında birleştirmektedir. Bütün hiperparametre ızgaraları, ön işleme sabitleri, artırma aralıkları, karar eşikleri ve rastgelelik tohumu (`42`) `configs/*.yaml` dosyalarında tutulur; kaynak kod içinde sabitlenmiş sihirli sayı bulunmaz. Nihai sistem mimarisi Şekil 1'de gösterilmiştir.

![Şekil 1. Tamamlanmış uçtan uca karar destek sistemi ve deney mimarisi.](fig/mimari_v2.png)

Projenin modüler klasör yapısı ve her bileşenin sorumluluğu Tablo 1'de özetlenmiştir. Deney kataloğundaki (`configs/experiments.yaml`) 71 deney tanımı ve duyarlılık koşuları (`@roi=R1`, `@session=20220103`, `@dengesizlik=smote`) `uv run cdt run <kimlik>` komutuyla çalıştırılır ve her koşu `runs/<tarih>_<kimlik>_splits_v1/` altına tahminlerini (`predictions.csv`), metriklerini (`metrics.json`) ve yapılandırma kopyasını (`config.snapshot.yaml`) yazar.

| Klasör / Modül | Kapsam ve Sorumluluk |
|---|---|
| `configs/` | Veri (`data.yaml`), saat bölgesi (`roi.yaml`), ön işleme (`preprocess.yaml`), artırma (`augment.yaml`), değerlendirme (`eval.yaml`) ve deney tanım kataloğu (`experiments.yaml`) |
| `src/cdt/data.py`, `audit.py`, `splits.py` | EXIF yön düzeltmesi, SHA-256 veri bütünlüğü manifesti, sayfa parlaklık/keskinlik/dHash denetimi ve değişmez 5-kat × 10 tekrar bölme üretimi |
| `src/cdt/roi.py`, `annotate.py` | Etikete kör kutu çizim aracı (`R0`), iyileştirilmiş klasik bağlı bileşen ve halka skoru bulucusu (`R1`), kat-içi YOLO11s saat dedektörü (`R2`) |
| `src/cdt/preprocess.py`, `augment.py` | Kare kırpma, aydınlatma düzeltme, CLAHE (`P1`), Sauvola ikili (`P2`), Canny (`P3`), kağıt zemini beyazlatma (`P4`), kalite kapıları ve `A0–A6` eğitim artırmaları |
| `src/cdt/features_handcrafted.py`, `features_deep.py` | Konveks zarf düzeltmeli 30 klinik geometrik ve doku (LBP, GLCM, Gabor, HOG, Hu) özniteliği; 6 donmuş ImageNet gövdesi ve önbellek yönetimi |
| `src/cdt/models_classic.py`, `models_finetune.py`, `yolo_arms.py` | Gruplu iç-CV, `SafePCA`, `CosinePrototypeClassifier` (`nc_cosine`), `rf_reg`, `bag_lr`, Youden ve `F1-Makro` eşik kalibrasyonu, CNN ince ayarı ve YOLO11 kolları |
| `src/cdt/ensemble.py`, `metrics.py`, `evaluate.py` | Yumuşak oylama toplulukları (`E1–E7`), ROC-AUC, dengeli doğruluk, MCC, F1, Brier, ECE, tabakalı bootstrap %95 GA, Wilson aralığı ve permütasyon testleri |
| `src/cdt/predict.py`, `api.py`, `mobile_ui.py` | Dışa aktarılan üretim paketinin (`models/final/`) CPU çıkarım motoru, FastAPI REST uç noktaları (`/api/v1/*`) ve kurulabilir hafif Mobil PWA (`/mobile`) |
| `app/main.py`, `deploy/`, `scripts/`, `tests/` | Masaüstü Streamlit arayüzü, CPU-only Docker ve `systemd` servis dosyaları, stres/overfit denetim betikleri ve **141 otomatik birim/entegrasyon testi** |

## 2.2 Saat bölgesi bulma ve ön işleme hattı

Veri setindeki sayfalarda saat çiziminin yanında çocukların isimleri, tarih notları veya aritmetik işlemleri yer almaktadır. Modelin bu saat dışı ipuçlarına bakmasını engellemek için üç saat bölgesi (ROI) yöntemi uygulanmıştır:

- **Etikete kör elle kutu (`R0`, varsayılan değerlendirme kutusu):** 49 fotoğraf rastgele sırayla ve sınıf etiketi gizlenerek (`0001.jpg`–`0049.jpg`) dışa aktarıldı; yalnızca saatin dış sınırını saran kutular çizildi.
- **İyileştirilmiş klasik görüntü işleme bulucusu (`R1`, canlı sunucu varsayılanı):** Üçüncü ara raporda `0,83` IoU alan klasik bulucu, bu dönemde sayfa kenarına temas eden masa gölgelerini temizleyen kenar maskelemesi, çok ölçekli morfolojik kapama ve bileşen dairesellik/halka skoru ile güçlendirildi. Güncelleme sonucunda 49 tam sayfa fotoğrafın **49'unda da saat başarıyla bulundu**, ortalama örtüşme **IoU = 0,853** ve `IoU ≥ 0,70` başarı oranı **%93,9** oldu.
- **YOLO11s saat dedektörü (`R2`):** Yalnızca dış eğitim katlarında tek sınıflı (`saat`) olarak eğitilen dedektör, dış test katlarında ortalama **IoU = 0,79** (%88 başarı) elde etti.

Bulunan saat kutusu %10 kenar payıyla kareye tamamlanarak kırpılır ve beş ön işleme seçeneğinden geçirilir: `P0` gri tonlama; `P1` morfolojik arka plan bölme ile aydınlatma düzeltmesi + CLAHE yerel kontrast artırma; `P2` parlaklık ve kağıt rengi bilgisini tamamen silen uyarlamalı Sauvola ikili eşiklemesi [6]; `P3` düzeltilmiş gri, CLAHE ve Canny kenar haritasından oluşan üç kanallı temsil; ve bu dönemde geliştirilen **`P4` zemin beyazlatma temsili** (bilateral kenar koruyucu filtre + kağıt zemini beyazlatma + ikili maske + Öklid mesafe dönüşümü üç kanalı). Ayrıca kırpılan bölgede mürekkep oranı `< 0,002` (`bos`), `> 0,50` veya ham parlaklık `< 40` (`cok_koyu`), kısa kenar `< 64 piksel` (`cok_kucuk`) ya da Laplacian keskinlik varyansı `< 8,0` (`cok_bulanik`) olduğunda sistem sınıflandırma yapmayı reddeder ve `"analiz edilemedi"` döndürür (Şekil 2).

![Şekil 2. Tek fotoğraf üzerinde çalışan karar destek analiz ve kalite reddi akışı.](fig/akis_v2.png)

## 2.3 Öznitelik mühendisliği ve veri artırma rejimleri

Klinik literatürde DEHB tanılı çocukların saat çizimlerinde dış çember kapanmama hataları, rakamların bir çeyreğe yığılması (mekansal planlama güçlüğü) ve akrep-yelkovan açısının hedef saatten sapması bildirilmektedir [2, 3]. Üçüncü ara rapordaki ilk geometrik çıkarıcıda, çocukların çemberi tam kapatmadığı 22 çizimde iç boşluk maskesi oluşmadığı için rakam bileşeni sayısı sıfır (`n_components = 0`) çıkıyordu. Bu dönemde **konveks zarf (convex hull) tabanlı iç-maske onarımı** ve uyarlamalı Hough doğru parçası eşikleri eklendi; böylece `n_components = 0` hatası **22/49'dan 0/49'a indirildi**, en az iki ibre tespit edilen saat sayısı **12/49'dan 30/49'a yükseldi** ve toplam **30 el yapımı öznitelik** (dış dairesellik, konveks katılık, ağırlık merkezi kayması, dört çeyrek mürekkep dengesizliği, açısal boşluk, yarıçap tutarlılığı, ibre açısı/uzunluk oranı, iskelet uç/dal yoğunluğu, LBP, GLCM, Gabor, HOG ve Hu momentleri) kararlı hale getirildi.

Veri artırma yalnızca her dış katın eğitim görüntülerine uygulanır; doğrulama ve dış test görüntüleri her zaman orijinaldir. Saat yönünü ve rakam dizilimini bozacağı için yatay/dikey çevirme ile 90°/180° döndürme bütün saat kollarında yasaklanmıştır. Altı artırma rejimi tanımlanmıştır:

| Artırma Kodu | Uygulanan Dönüşümler | Tasarım Amacı |
|---|---|---|
| `A0` | Artırma yok (yalnız orijinal eğitim kırpmaları) | Temel referans çizgisi |
| `A1` | ±10° döndürme, 0,85–1,15 ölçek, ±%10 kaydırma, ±5° eğme (shear) | Çizim boyutu ve kağıt tutuş açısı değişimlerine duyarsızlık |
| `A2` | `A1` + parlaklık/kontrast (±%25), Gauss bulanıklığı, gürültü, perspektif | Temel ışık ve çekim açısı çeşitliliği |
| `A3` | `A2` + morfolojik çizgi kalınlığı değişimi ve elastik bozulma | Kalem kalınlığı ve el titremesi benzetimi |
| `A4` | Yerel ızgara bükülmesi (grid warp) + 2B doğrusal gölge gradyanı + mikro silme (cutout) | El çizimi yerel şekil varyasyonu ve sayfa üzerine düşen telefon gölgesini kırma |
| `A5` | Kontrollü stokastik çizim politikası (her kopyada rastgele alt-dönüşüm seçimi) | Aşırı dönüşüm birikimini önleyerek çeşitliliği artırma |
| `A6` | `A4/A5` + kamera odak bulanıklığı (`σ ≤ 2,0`) + agresif JPEG sıkıştırma (`Q = 25–60`) + kontrast | Gerçek mobil kullanımda farklı telefon kameraları ve sıkıştırma kayıplarına dayanıklılık |

Azınlık sınıfındaki (sağlam, `n = 10`) örnek azlığını dengelemek için eğitim katında sağlam görüntülere DEHB görüntülerinden 4 kat fazla artırılmış kopya üretilir (sağlam başına 16, DEHB başına 4 kopya).

## 2.4 Sınıflandırma kolları, eşik kalibrasyonu ve aşırı öğrenme karşıtı yöntemler

Değerlendirme protokolünde sabit bir test kümesi ayrılmamıştır; 49 görüntüde %20'lik tek bir test ayrımı yalnızca 2 sağlam örnek içerir ve yüksek varyans üretir [5]. Bunun yerine değişmez `manifests/splits_v1.csv` üzerinde **tekrarlı tabakalı 5-kat × 10 tekrar** (toplam 50 dış kat; her test katında ~8 DEHB ve tam 2 sağlam) uygulanmıştır. Eğitimde artırılmış kopyalar üretildiğinde aynı orijinal çizimin kopyalarının iç doğrulamada hem eğitim hem doğrulama tarafına düşmesini önlemek için **orijinal görüntü kimliğine göre gruplu tabakalı iç 4-kat CV** uygulanmıştır.

Sabit `0,50` eşiği dengesiz veride hemen her örneği çoğunluk sınıfına (DEHB) atadığı için iki sızıntısız iç-CV eşik kalibrasyonu eklenmiştir:
1. **Güvenli Youden eşiği (`youden_threshold`):** İç-CV kat-dışı olasılıkları üzerinde `Duyarlılık + Özgüllük − 1` değerini maksimize eden eşik bulunur; uç değer çökmesini önlemek üzere sonlu eşikler `[0,15, 0,92]` aralığında kırpılır.
2. **Büzüştürülmüş `F1-Makro` eşiği (`f1macro_threshold`):** İç-CV üzerinde iki sınıfın F1 ortalamasını maksimize eden eşik bulunur ve küçük örneklem varyansını azaltmak için `0,50` merkeze doğru `0,70 × t* + 0,30 × 0,50` biçiminde büzüştürülür.

Küçük örneklemde (`39` eğitim görüntüsü × `1024` DenseNet121 özniteliği) eğitim başarısının `1,000` olup test başarısının düşmesini (aşırı öğrenmeyi) engellemek amacıyla dört düşük kapasiteli sınıflandırıcı geliştirilmiştir:
- **`SafePCA + Lojistik Regresyon` (`pca_lr`, `F28`, `F30`):** Yalnızca dış eğitim katında öğrenilen ilk `k ≤ 12` temel bileşene izdüşüm yaparak parametre sayısını ~100 kat azaltır.
- **Sıfır Hiperparametreli Kosinüs Prototip Sınıflandırıcı (`nc_cosine`, `F29`, `F33`):** İç-CV araması yapmadan her iki sınıfın L2-normalize merkez (centroid) vektörünü hesaplar ve kosinüs benzerlik farkını sıcaklık ölçekli olasılığa dönüştürür (`0` seçilen hiperparametre → sıfır seçim yanlılığı).
- **Sığ Düzenlileştirilmiş Rastgele Orman (`rf_reg`, `H14`, `H15`):** Ağaç derinliğini `max_depth ∈ {2, 3}`, yaprak örnek sayısını `min_samples_leaf ∈ {3, 5}` ve alt-örneklemeyi `max_samples = 0,70` ile sınırlar.
- **Öznitelik Alt-Örneklemeli Bagging Lojistik Regresyon (`bag_lr`, `F31`, `F32`):** Rastgele `%25` öznitelik alt kümeleri üzerinde güçlü L2 cezalı (`C ∈ {0,02, 0,05, 0,10}`) 31 doğrusal modelin ortalamasını alır.

## 2.5 Hafif CPU sunucu servisi ve kurulabilir Mobil PWA uygulaması

Modelin klinik veya eğitim ortamında cep telefonundan ek donanım gerektirmeden kullanılabilmesi için istemci-sunucu mimarisi kurulmuştur (`src/cdt/api.py`, `src/cdt/mobile_ui.py`, `deploy/Dockerfile.cpu`):

- **GPU'suz (CPU-Only) FastAPI Sunucusu:** Sunucu açılışında (`lifespan`) `models/final/` altındaki **`E5`** topluluk paketi belleğe yüklenir ve sentetik bir ısıtma (warm-up) çıkarımı yapılarak ilk istek gecikmesi ortadan kaldırılır. OpenBLAS/OMP iş parçacığı kilitlenmelerini önlemek üzere `torch.set_num_threads(2)` ve `torch.inference_mode()` kullanılır. Standart CPU üzerinde uçtan uca tek fotoğraf yanıt süresi ortalama **731,5 ms** (`724,6–741,3 ms`) ölçülmüştür.
- **Kurulabilir Hafif Mobil PWA (`/mobile`):** Harici JavaScript çerçevesi veya uygulama mağazası paketi gerektirmeyen, toplam **~13 KB** boyutunda tek sayfalık Progressive Web App geliştirilmiştir (`manifest.webmanifest`, `sw.js`, `icon.svg`). Android (Chrome) ve iOS (Safari) cihazlarda **"Ana Ekrana Ekle / Uygulamayı Yükle"** seçeneğiyle telefonun ana ekranına **"CDT Destek"** ikonuyla tam ekran (`standalone`) uygulama olarak kurulur.
- **Sunucu kurulumu:** Servis, 2 sanal işlemcili ve 3,8 GB bellekli bir Linux sunucusuna Docker konteyneri olarak kurulmuştur (bellek sınırı 1 GB, ölçülen kullanım yaklaşık 466 MB). Kimlik doğrulama henüz bulunmadığı için port yalnızca sunucunun yerel arayüzüne (`127.0.0.1`) açılmıştır. Doğrulama yalnızca sentetik bir saat çizimiyle yapılmış, sunucu ile geliştirme bilgisayarı aynı skoru (`0,6752`) üretmiş, yanıt süresi ilk istekte yaklaşık `1,8 sn`, sonraki isteklerde `0,95 sn` olmuştur. Sunucuya veri seti fotoğrafı gönderilmemiştir.
- **Veri tasarrufu ve gizlilik:** Mobil istemci, 4–5 MB boyutundaki `3120×4160` kamera fotoğraflarını yüklemeden önce tarayıcı içi `<canvas>` üzerinde uzun kenarı `1600 piksel` olacak şekilde JPEG (`0,85`) olarak ~200 KB boyuta küçültür. İsteğe bağlı olarak kullanıcı parmağıyla saat bölgesini çerçeveleyebilir (`box` parametresi). Fotoğraflar sunucu diskine kesinlikle kaydedilmez; cihaz içindeki geçmiş listesi (`localStorage`) yalnızca son 10 analizin tarih, risk bandı ve sayısal skorunu tutar. Mobil arayüz Şekil 3'te gösterilmiştir.

![Şekil 3. Telefon ana ekranına kurulabilen hafif Mobil PWA arayüzü (/mobile): canlı sunucu ve E5 model durumu, tanı koymama uyarısı ve doğrudan Kamera/Galeri akışı.](fig/mobil_pwa.png)

# 3. Kapsamlı Test ve Değerlendirme Sonuçları

## 3.1 Yazılım doğrulama ve kalite kapısı testleri

Sistemin her modülü sentetik saat ve sayfa üreticileriyle desteklenen otomatik birim ve entegrasyon testleriyle doğrulanmıştır (`tests/`). Testler veri bütünlüğü, bölmelerde sızıntı olmaması, saat bulma, ön işleme, artırma kısıtları (çevirme yasağı), metrikler, model hatları ve API davranışını kapsar. Son koşuda **141 test geçmiş, başarısız test olmamıştır** (ağ/GPU gerektiren 6 `slow` testi hariç).

Buna ek olarak `models/final` (`E5`) paketi üzerinde yapılan uçtan uca kalite kapısı doğrulamasında: (i) veri setindeki 49 tam sayfa fotoğrafın tamamında (`user_box=None`, otomatik `R1` bulucu ile) sistem **`49/49` geçerli sonuç (`status = "ok"`)** döndürmüş; (ii) boş beyaz sayfada `saat_bulunamadi`, karanlık görüntüde `cok_koyu` ve aşırı odak kaybında (`GaussianBlur σ = 18`) `bos/cok_bulanik` gerekçeleriyle skor üretmeyi reddederek güvenli biçimde `"analiz edilemedi"` yanıtı vermiştir.

## 3.2 Veri denetimi ve kısayol (shortcut learning) analizi

Veri denetiminde saptanan en kritik bulgu, sınıf etiketi ile fotoğraf çekim oturumu arasındaki karışıklıktır: 39 DEHB fotoğrafının tamamı `03.01.2022` sabah oturumunda çekilmişken, 10 sağlam fotoğrafın 5'i aynı gün öğleden sonra, 5'i ise iki ay sonra (`09.03.2022`) çekilmiştir. Şekil 4'te görüldüğü üzere, saat çiziminin kendisine hiç bakmadan yalnızca tam sayfanın parlaklık standart sapması bile iki grubu büyük ölçüde ayırmaktadır (DEHB `57,5 ± 4,6` karşısında sağlam `68,6 ± 3,5`).

![Şekil 4. Sınıflara göre tam sayfa ham fotoğraf istatistikleri (saat çizimi içeriğinden bağımsız arka plan dağılımı).](fig/denetim_v2.png)

Bu nedenle projede herhangi bir modelin başarısı tek başına değerlendirilmemiş; saati hiç görmeyen `K1` (tam sayfa parlaklık/renk/keskinlik istatistikleri) ve saatin beyaz kutuyla kapatıldığı `K2` (saat maskeli sayfa) kontrolleriyle eşli tabakalı bootstrap (`ΔAUC`) üzerinden karşılaştırılmıştır:

- **Saat dışı sayfa kontrolü (`K1` ve `K2`):** `K1` modeli `0,945`, saat bölgesi kapatılmış sayfa (`K2`) ise `0,740` ROC-AUC almıştır. İlk dönemdeki temel kollar `K2`'nin de gerisindedir (`H1 − K2 = −0,249`, `F1 − K2 = −0,179`). Yeni `E4` (`0,909`), `F17` (`0,906`) ve `E5` (`0,890`) modelleri `K2`'nin üzerine çıkmıştır; ancak farkların %95 güven aralıkları sıfırı içermektedir (`E4 − K2 = +0,110`, GA `−0,02 – +0,26`; `F17 − K2 = +0,095`, GA `−0,04 – +0,25`; `E5 − K2 = +0,092`, GA `−0,04 – +0,24`). Ayrıca nokta tahmini olarak hepsi `K1`'in altındadır (`E4 − K1 = −0,038`, `E5 − K1 = −0,056`). **Bu nedenle önceden belirlenen ölçüte göre hiçbir model için "saatten ayırt ediyor" denemez.**
- **Parlaklık ve renk bilgisinden arındırılmış girdi (`P2` Sauvola ikili modeller):** Görüntüyü yalnızca siyah mürekkep (`0`) ve beyaz zemin (`1`) piksellerine indirgeyerek bütün aydınlatma, renk tonu ve kağıt parlaklığı bilgisini silen **`H13`** (`AUC = 0,817`, `BA = 0,754`, `F1-Makro = 0,716`), **`H14`** (`AUC = 0,801`, `F1-Makro = 0,727`) ve **`F24`** (`Sauvola P2 + DenseNet121 + Shrinkage LDA`, `AUC = 0,797`, `BA = 0,729`, `F1-Makro = 0,707`) modellerinin ~`0,80–0,82` ROC-AUC elde etmesi, saat çiziminin geometrik yapısında ayırt edici bir sinyal bulunabileceğine işaret etmektedir. Ancak bu bir kanıt değildir: ikili görüntü de kalem ve çekim farklarının izini taşıyabilir, `H13` yalnızca `03.01.2022` oturumu içinde `0,662` ROC-AUC'ye düşmektedir ve `n = 10` sağlam örnekle güven aralıkları geniştir.

## 3.3 Model ailelerinin karşılaştırması, F1 skorları ve karmaşıklık matrisleri

Sınıf dağılımının %79,6 DEHB (39/49) ve %20,4 sağlam (10/49) olduğu bu veri setinde tek başına **Doğruluk (Accuracy)** ve **DEHB sınıfı F1 skoru (`F1-DEHB`)** dikkatle yorumlanmalıdır: hiçbir görüntüyü incelemeden herkese "DEHB" diyen çoğunluk referansı (`K0`) bile `%79,6` doğruluk ve **`0,886` `F1-DEHB`** alırken sağlam sınıfında `0,000` F1 alır ve **`F1-Makro` skoru `0,443`**, **MCC değeri `0,000`** olur. Bu nedenle Tablo 2'de `F1-DEHB` ile birlikte **`F1-Makro`**, **MCC** ve **ROC-AUC** verilmiştir. Skorlar 10 tekrarın ortalaması, karmaşıklık matrisi (`TN/FP/FN/TP`) ise 49 görüntünün tekrar ortalaması kat-dışı tahminlerinden hesaplanmıştır. Tabloda seçili kollar gösterilmiştir.

| Kol | Yöntem | AUC | Dengeli doğr. | MCC | F1 DEHB | F1 makro | Duy / Özg | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|
| `K0` | Hep DEHB | 0,490 | 0,500 | 0,000 | 0,886 | 0,443 | 1,00/0,00 | 0/10/0/39 |
| `K1` | Sayfa istatistiği | 0,945 | 0,879 | 0,772 | 0,954 | 0,885 | 0,96/0,80 | 9/1/1/38 |
| `K2` | Saat maskeli sayfa | 0,740 | 0,663 | 0,317 | 0,855 | 0,656 | 0,85/0,48 | 4/6/5/34 |
| `H1` | El yapımı, temel | 0,643 | 0,590 | 0,222 | 0,868 | 0,600 | 0,91/0,27 | 2/8/2/37 |
| `H13` | El yapımı, P2+A6 | 0,817 | 0,754 | 0,454 | 0,856 | 0,716 | 0,81/0,70 | 7/3/5/34 |
| `F1` | ResNet50, temel | 0,626 | 0,561 | 0,125 | 0,835 | 0,561 | 0,85/0,27 | 2/8/5/34 |
| `F5` | DenseNet121, A0 | 0,793 | 0,669 | 0,355 | 0,875 | 0,675 | 0,89/0,45 | 5/5/2/37 |
| `F17` | DenseNet121, A4 | 0,906 | 0,776 | 0,532 | 0,897 | 0,763 | 0,88/0,67 | 7/3/3/36 |
| `F25` | DenseNet121, P4 | 0,750 | 0,693 | 0,317 | 0,760 | 0,616 | 0,66/0,73 | 7/3/8/31 |
| `F26` | DenseNet121, A6 | 0,815 | 0,695 | 0,341 | 0,823 | 0,657 | 0,77/0,62 | 6/4/7/32 |
| `F29` | Prototip sınıfl. | 0,797 | 0,708 | 0,340 | 0,763 | 0,627 | 0,66/0,76 | 7/3/10/29 |
| `T2` | MobileNetV2 ince ayar | 0,650 | 0,562 | 0,168 | 0,860 | 0,560 | 0,92/0,20 | 2/8/3/36 |
| `Y1a` | Danışman YOLO11 | 0,478 | 0,500 | 0,000 | 0,886 | 0,443 | 1,00/0,00 | 0/10/0/39 |
| `Y2` | YOLO11s-cls | 0,631 | 0,532 | 0,090 | 0,849 | 0,525 | 0,90/0,17 | 1/9/0/39 |
| `E1` | H1+F1+Y2 | 0,660 | 0,575 | 0,284 | 0,895 | 0,582 | 0,98/0,17 | 1/9/1/38 |
| `E4` | H9+F17+F18+F22 | 0,909 | 0,790 | 0,587 | 0,917 | 0,790 | 0,92/0,66 | 7/3/2/37 |
| `E5` | H13+F17+F25+F26 | 0,890 | 0,776 | 0,561 | 0,910 | 0,779 | 0,91/0,64 | 6/4/4/35 |

Tablo 2 ve Şekil 5–7 birlikte incelendiğinde öne çıkan temel bulgular şunlardır:

1. **Temel kollardan gelişmiş topluluklara belirgin yükseliş:** İlk ana kollar olan `H1` (`AUC = 0,643`, `F1-Makro = 0,600`) ve `F1` (`AUC = 0,626`, `F1-Makro = 0,561`) 10 sağlam çizimin ortalama 7,3'ünü yanlışlıkla DEHB sınıfına atarken (`FP = 7,3`), açık kontur düzeltmesi, `A4/A5/A6` artırmaları ve Youden kalibrasyonuyla **`E4`** (`AUC = 0,909`, `F1-DEHB = 0,917`, `F1-Makro = 0,790`, 49-görüntü OOF `F1-DEHB = 0,937`, `F1-Makro = 0,837`) ve üretim paketi **`E5`** (`AUC = 0,890`, `F1-DEHB = 0,910`, `F1-Makro = 0,779`) hem DEHB duyarlılığını `%91–92` düzeyinde korumuş hem de sağlam özgüllüğünü `%64–66` düzeyine çıkarmıştır.
2. **Neden uçtan uca derin eğitim (`T`, `Y`) yerine donmuş öznitelik + düzenlileştirilmiş sınıflandırıcı başarılı oldu?** Uçtan uca eğitilen `Y1a` (`AUC = 0,478`), `Y2` (`0,631`) ve `T2` (`0,650`) modelleri 39 eğitim görüntüsünde yüz binlerce ağırlığı güncelleyemediği için çoğunluk sınıfına çökmüştür. Buna karşılık ImageNet üzerinde öğrenilmiş kenar/doku filtrelerini sabit tutup (`DenseNet121`) üstüne güçlü düzenlileştirme ve sızıntısız eşik kalibrasyonu koyan `F17` tek başına `0,906` ROC-AUC ve `0,763` `F1-Makro` üretmiştir.
3. **Anti-overfit F1 denemelerinin (`H15`, `F31–F33`, `E7`) analizi:** `E6` topluluğundaki düşük `F1-DEHB` (`0,791`) değerini iyileştirmek için tasarlanan `bag_lr` ve `nc_cosine + f1macro` kolları (`E7`), `F1-DEHB` skorunu **`0,900`**'e (49-görüntüde `0,907`, `FN = 0`) çıkarmış ve `F33` tüm deneyler içindeki en düşük kalibrasyon hatasını (`ECE = 0,063`) sağlamıştır. Ancak `n = 10` azınlık örnekleminde iç-CV `f1macro` eşiği karar sınırını aşağı çekerek özgüllüğü düşürdüğünden, iki sınıfı birlikte en dengeli ayıran modeller `E4` (`F1-Makro = 0,790`) ve `E5` (`F1-Makro = 0,779`) olmuştur.

![Şekil 5. Temsilci kontrol, temel, tekil, düşük kapasiteli ve topluluk modellerinin ROC-AUC, F1 (DEHB) ve F1-Makro karşılaştırması.](fig/fig_model_karsilastirma_auc_f1.png)

![Şekil 6. Modellerin 49 görüntü tekrar-ortalaması kat-dışı (OOF) olasılıkları üzerinden çizilen ROC eğrileri.](fig/fig_roc_egrileri.png)

![Şekil 7. Dört anahtar kolun (H1 temel, F17 en iyi tekil, E4 en yüksek CV topluluğu ve E5 üretim paketi) 49-görüntü OOF ve 10-tekrar ortalaması karmaşıklık matrisleri.](fig/fig_karisiklik_matrisleri.png)

## 3.4 Aşırı öğrenme (overfitting) engelleme ve 6 yönlü doğrulama denetimi

49 görüntülük bir veri setinde yüksek çapraz doğrulama skorlarının boru hattı sızıntısından, eğitim katını ezberlemekten veya bölme tohumuna (`splits_v1`) aşırı uyumdan kaynaklanmadığını doğrulamak için altı bağımsız denetim yürütülmüştür (`scripts/anti_overfit_audit.py`):

1. **Eğitim (Train) ve Dış Test (OOF) Genelleme Açığı:** Her dış katta eğitilen modelin artırılmamış orijinal eğitim görüntüleri üzerindeki `Train AUC` değeri ile dokunulmamış test katındaki `OOF AUC` değeri arasındaki fark ölçülmüştür (Şekil 8 ve Tablo 3). İlk temel kollar `H1` (`0,995` vs. `0,653`, açık **`+0,342`**) ve `F1` (`1,000` vs. `0,665`, açık **`+0,335`**) eğitim verisini ezberlerken; düşük kapasiteli **`F28` (`pca_lr`, açık `+0,097`)**, **`F17` (`+0,099`)** ve 0-hiperparametreli **`F29` (`nc_cosine`, açık `+0,102`)** modellerinde genelleme açığı üçte bir oranında daralmıştır. Sığ `H14` (`rf_reg`) modeli de sınırsız `H13` modeline göre aynı düşük açığı (`+0,201`) korurken daha yüksek MCC (`0,460` vs. `0,454`) ve `F1-Makro` (`0,727` vs. `0,716`) üretmiştir.

![Şekil 8. Aşırı öğrenme analizi: orijinal eğitim katı AUC değeri ile dış doğrulama (OOF) test AUC değeri arasındaki genelleme açığı.](fig/fig_train_vs_test_overfit.png)

| Kol | Sınıflandırıcı Kapasitesi | Train AUC | Dış OOF AUC | Açık (Train − OOF) | LPOCV AUC | Taze 3 Tohum AUC | Permütasyon Null AUC (p) |
|---|---|---|---|---|---|---|---|
| `H1` | Standart LR (30 öznitelik, `A0`) | 0,995 | 0,653 | +0,342 | — | — | — |
| `F1` | Standart LR (2048 öznitelik, `A0`) | 1,000 | 0,665 | +0,335 | — | — | — |
| `H13` | Standart RF (`P2 + A6`) | 0,998 | 0,804 | +0,194 | 0,875 (35/40) | 0,797 ± 0,024 | — |
| `H14` | Sığ `rf_reg` (`max_depth ≤ 3`, `A6`) | 0,996 | 0,795 | +0,201 | 0,775 (31/40) | 0,772 ± 0,023 | 0,471 ± 0,103 (0,032) |
| `F17` | Düzenlileştirilmiş LR (`DenseNet121 + A4`) | 1,000 | 0,901 | **+0,099** | **0,910 (91/100)** | **0,885 ± 0,042** | 0,491 ± 0,117 (0,010) |
| `F26` | Düzenlileştirilmiş LR (`DenseNet121 + A6`) | 1,000 | 0,796 | +0,204 | 0,840 (84/100) | 0,798 ± 0,028 | — |
| `F28` | `SafePCA (k ≤ 12) + LR` (`A6`) | 0,880 | 0,783 | **+0,097** | 0,770 (77/100) | 0,750 ± 0,016 | 0,488 ± 0,125 (0,020) |
| `F29` | 0-parametre `nc_cosine` (`A6`) | 0,910 | 0,808 | **+0,102** | 0,813 (317/390) | 0,784 ± 0,013 | 0,501 ± 0,120 (0,020) |
| `F31` | Öznitelik alt-örneklemeli `bag_lr` (`A6`) | 0,964 | 0,804 | +0,159 | — | 0,798 ± 0,016 | 0,473 ± 0,117 (0,020) |
| `F33` | 0-parametre `nc_cosine` (`A4 + f1macro`) | 0,932 | 0,791 | +0,142 | — | 0,790 ± 0,025 | 0,488 ± 0,114 (0,020) |
| **`E5`** | **Üretim topluluğu (`H13+F17+F25+F26`)** | — | **0,890** | — | — | **0,873 ± 0,031** | — |

2. **Tam Boru Hattı Etiket Permütasyon Testi:** Sınıf etiketleri veri artırma, ölçekleme, iç-CV hiperparametre araması ve eşik seçiminin tamamından önce rastgele karıştırılarak ilk bölme tekrarında yeniden koşulmuştur (`F17`, `F28`, `F29`, `F30` için 100, `H14` için 30 permütasyon). Sınanan kollarda sıfır hipotezi ortalaması şans düzeyine yakın çıkmıştır (`null AUC = 0,471–0,501`; `F17` için `p = 0,0099`, `F28/F29` için `p = 0,0198`, `F30` için `p = 0,079`). Bu, boru hattında etiket sızıntısına dair bir belirti olmadığını gösterir. Test, çekim oturumu gibi veride etiketle birlikte değişen kısayolları yakalayamaz ve topluluk modelleri (`E4`, `E5`) için ayrıca koşulmamıştır.
3. **Çift Dışarıda Bırakma (Leave-Pair-Out CV, LPOCV):** Test edilen her `(DEHB, sağlam)` çifti ve tüm artırılmış kopyaları eğitimden tamamen çıkarıldığında `F17` `0,910` (`91/100`), `H13` `0,875` (`35/40`), `F26` `0,840` ve 0-parametreli `F29` tüm `390` çift üzerinde **`0,813` (`317/390`)** sıralama başarısı göstermiştir.
4. **Üç Yeni Bölme Tohumu ve Seçim İyimserliği:** Tasarım kararlarında kullanılmamış üç yeni bölme tohumunda (`777, 1337, 2027`) tekil kol `F17` `0,885 ± 0,042`, `E5` `0,873 ± 0,031`, `E4` `0,862 ± 0,044` ROC-AUC vermiştir (Şekil 9 sağ panel). Bu bölmeler aynı 49 görüntüden üretildiği için bağımsız bir test kümesi yerine geçmez. Sekiz aday arasından en iyisini her dış katın kendi içinde seçen çift iç içe seçici ise `0,788 ± 0,092` ROC-AUC vermiştir; en iyi tekil kol `F17` (`0,901`) ile arasındaki `+0,113` fark seçim iyimserliğinin büyüklüğüne işaret eder. `E4` ve `E5` üyeleri de çapraz doğrulama sonuçları görüldükten sonra seçildiğinden `0,89–0,91` değerleri iyimser tahmin olarak okunmalıdır.
5. **Oturumlar Arası ve Tek-Oturum Genellemesi:** Saati görmeyen `K1`, `09.03.2022` sağlamlarıyla eğitilip DEHB'lerle aynı gün çekilen `03.01.2022` sağlamlarında sınandığında (Yön B) `0/5` özgüllüğe düşmektedir; yani çekim gününü sınıf yerine koymaktadır. Saat kolları da bu testte zayıftır: üretim topluluğunun üyelerinden `H13` iki yönde de `0/5`, `F17` bir yönde `0/5`, diğer yönde `2/5` özgüllük vermiştir (`F25`: `2/5` ve `2/5`; `F26`: `2/5` ve `1/5`). Düşük kapasiteli `F28` (`5/5`, `1/5`), `F29` (`4/5`, `2/5`) ve `F30` (`4/5`, `3/5`) görece daha dirençlidir (Şekil 9 sol panel). Yalnızca `03.01.2022` oturumundaki 44 görüntüde (`39 DEHB + 5 sağlam`) `F17` `0,872`, `E4` `0,855`, `F24` `0,841`, `E5` `0,833` ROC-AUC üretirken `K1` `0,931` ile yine öndedir.
6. **Yakın-Kopya (Aynı Çizimin Tekrarı) Taraması:** `49 × 48 / 2 = 1176` görüntü çiftinin tamamı 64-bit `dHash` ve `DenseNet121` kosinüs benzerliğiyle taranmış; en yüksek çift benzerliği `0,967 < 0,97` (`dHash = 15 bit`) kalarak veri setinde aynı çizimin kopya fotoğrafının bulunmadığı doğrulanmıştır.

![Şekil 9. Sol: Oturumlar arası sıfır-zaman-örtüşmeli sağlam özgüllüğü. Sağ: Değişmez splits_v1 bölmesi ile hiç görülmemiş 3 taze bölme tohumundaki ROC-AUC kararlılığı.](fig/fig_oturumlar_arasi_ve_taze_tohum.png)

## 3.5 Kamera pertürbasyon stres testi ve üretim modeli (`E5`) seçimi

Mobil uygulamada kullanıcılar fotoğrafları farklı oda ışığında, hafif el titremesiyle veya mesajlaşma/tarayıcı sıkıştırmasıyla gönderecektir. Bu gerçek dünya koşullarını sınamak için 10 dengeli görüntü üzerinde 5 farklı yapay kamera bozulması altında en yüksek CV skorlu `E4` (`A4/A5` tabanlı) ile kamera dayanıklı `E5` (`H13|F17|F25|F26`, `P4` zemin beyazlatma ve `A6` artırmalı) karşılaştırılmıştır (Tablo 4 ve Şekil 10).

| Kamera Pertürbasyonu | Benzetilen Mobil Koşul | `E4` Ort. Δp | `E4` Maks. Δp | `E4` Etiket Dönmesi | `E5` Ort. Δp | `E5` Maks. Δp | `E5` Etiket Dönmesi |
|---|---|---|---|---|---|---|---|
| `dark_0.55x` | Loş oda çekimi (parlaklık ×0,55) | 0,055 | 0,176 | 0/10 | **0,030** | **0,076** | **0/10** |
| `bright_1.35x` | Aşırı parlak / flaşlı çekim (×1,35) | 0,041 | 0,124 | 0/10 | **0,022** | **0,068** | **0/10** |
| `blur_s2` | Hafif odak kaybı (`Gauss σ = 2`) | 0,044 | 0,120 | 0/10 | **0,028** | **0,056** | **0/10** |
| `rot_8deg` | Telefonu +8° eğik tutma | **0,056** | **0,252** | 0/10 | 0,063 | 0,288 | **0/10** |
| `jpeg_q25` | Ağır JPEG sıkıştırması (`Kalite = 25`) | 0,155 | 0,652 | **2/10 (Hata)** | **0,034** | **0,179** | **0/10** |

`E4` modeli ağır JPEG sıkıştırmasında `0,652`'ye varan olasılık sapması gösterip 10 görüntünün 2'sinde sınıf kararını değiştirirken, `E5` ortalama sapmayı yaklaşık 4,5 kat azaltmış (`0,034`) ve beş senaryoda etiket dönmesi göstermemiştir (`0/10`). Sunucu üretim paketi olarak bu kararlılık nedeniyle `E5` seçilmiştir. Seçimin sınırları açıktır: test yalnızca 10 görüntü ve yapay bozulmalarla yapılmıştır, dışa aktarılan paket bu görüntülerle de eğitilmiştir, mobil istemci fotoğrafı `Q = 25` değil `0,85` kalitesinde göndermektedir ve `E5` çapraz doğrulama skorlarında `E4` ile `F17`'nin biraz gerisindedir. `E5` bu nedenle "en iyi olduğu kanıtlanmış model" değil, prototip için tercih edilen modeldir; önceden belirlenen ana kollar `H1`, `F1` ve `Y2` değişmemiştir.

![Şekil 10. Kamera pertürbasyon stres testi: E4 ve E5 topluluklarının 5 farklı çekim bozulması altındaki olasılık sapması ve etiket dönme sayıları.](fig/fig_kamera_dayaniklilik_e4_vs_e5.png)

# 4. Karşılaşılan Problemler ve Uygulanan Mühendislik Çözümleri

Proje süresince karşılaşılan teknik ve veri kaynaklı zorluklar ile bunlara geliştirilen mühendislik çözümleri Tablo 5'te özetlenmiştir.

| Karşılaşılan Problem | Uygulanan Mühendislik Çözümü | Nihai Durum |
|---|---|---|
| Sayfalarda saatin yanında isim, tarih ve işlem yazıları bulunması | Kör elle kutular (`R0`), kenar gölgesi temizleyen çok ölçekli klasik saat bulucu (`R1`, IoU `0,853`, `49/49` tespit) ve isteğe bağlı mobil manuel kutu | Büyük ölçüde çözüldü |
| Çocukların dış saat çemberini tam kapatmaması nedeniyle iç bileşen sayısının `0` çıkması (`22/49` görüntü) | Konveks zarf (convex hull) iç-maske onarımı ve uyarlamalı Hough ibre eşikleri (`0/49` hata) | Tamamen çözüldü |
| Sınıf ile çekim oturumu/ışık karışıklığı (`K1` kontrolünün `0,945` AUC alması) | `K1/K2` kontrolleri, parlaklığı silen `P2` Sauvola ikili ve `P4` zemin beyazlatma ön işlemleri, tek-oturum ve oturumlar arası sıfır-örtüşmeli testler | **Çözülmedi**; ölçülüp raporlandı, ek veri gerektiriyor |
| Sabit `0,50` eşiğinde modellerin çoğunluk sınıfına (DEHB) çökmesi (`Özgüllük ≤ 0,27`) | Orijinal görüntü gruplu iç-CV üzerinde güvenli kırpılmış (`[0,15, 0,92]`) Youden eşiği kalibrasyonu (`Özgüllük = 0,64–0,76`) | İyileştirildi |
| İlk `youden_threshold` sürümünde `roc_curve` ilk eşiği `inf` seçildiğinde tek sınıfa düşme hatası | Sonlu eşik filtrelemesi ve güvenli aralık kırpması + birim testi | Tamamen çözüldü |
| 49 görüntüde yüksek boyutlu özniteliklerle aşırı öğrenme (`Train − OOF = +0,342`) | `SafePCA` (`k ≤ 12`), 0-parametreli `nc_cosine`, sığ `rf_reg`, `bag_lr` ve 6 yönlü sızıntı/permütasyon denetimi (bazı kollarda açık `+0,097`'ye indi) | Azaltıldı |
| Telefon kamerası JPEG sıkıştırmasında olasılık kayması (`E4` `2/10` etiket dönmesi) | `A6` kamera/JPEG artırması ve `P4` zemin beyazlatmalı **`E5`** topluluğu (`0/10` etiket dönmesi) | Yapay testte dönme görülmedi; gerçek cihazlarda doğrulanmadı |
| GPU'suz sunucuda düşük gecikme ve uygulama mağazası olmadan telefona kurulum ihtiyacı | `torch.inference_mode` + ısıtmalı FastAPI CPU servisi (`~731,5 ms`) ve ana ekrana kurulabilen ~13 KB bağımlılıksız Mobil PWA | Çalışıyor; dış erişim için HTTPS ve kimlik doğrulama bekliyor |

# 5. Mühendislik Standartları, Etik Yaklaşım ve Değişiklik Yönetimi

- **Yazılım yaşam döngüsü ve kalite standartları:** Proje geliştirme süreci **ISO/IEC/IEEE 12207** yazılım yaşam döngüsü süreçlerine (gereksinim → karar belgesi → modüler uygulama → otomatik doğrulama → sürümleme), ürün kalitesi ise **ISO/IEC 25010** işlevsel uygunluk, güvenilirlik (kalite reddi kapıları) ve taşınabilirlik (CPU Docker + PWA) ilkeleri gözetilerek yürütülmüştür (resmî uygunluk değerlendirmesi yapılmamıştır). Yazılım testlerinde **ISO/IEC/IEEE 29119** birim ve entegrasyon testi ilkeleri izlenerek 141 otomatik test yazılmıştır.
- **Kişisel verilerin korunması ve gizlilik (KVKK / GDPR):** Ham veri seti yalnızca yerel geliştirme ortamında işlenmiş, hiçbir bulut servisine veya harici API'ye gönderilmemiştir. Raporda gerçek çocuk çizimi görsellerine yer verilmemiş, yalnızca sentetik test sayfaları ve toplu istatistiksel grafikler kullanılmıştır. Canlı FastAPI sunucusu ve Mobil PWA, gönderilen fotoğrafları diske kaydetmeden uçucu bellekte işleyip siler.
- **Tıbbi yazılım sınırı ve raporlama şeffaflığı:** Sistem **IEC 62304** kapsamında onaylı bir tıbbi tanı cihazı değildir ve tanı koymaz; her API yanıtında ve her ekranın en üstünde "uzman değerlendirmesini destekleyen karar destek aracı" uyarısı sabit olarak gösterilir. Makine öğrenmesi değerlendirmesinde **TRIPOD+AI** kılavuzunun küçük örneklem doğrulama, kalibrasyon (`Brier`, `ECE`), belirsizlik (`%95 GA`, Wilson) ve kısayol/sızıntı raporlamasına ilişkin maddeleri dikkate alınmıştır.
- **Değişiklik yönetimi ve izlenebilirlik:** Birinci rapordaki salt görüntü işleme kapsamının makine öğrenmesi sınıflandırması, aşırı öğrenme denetimi ve mobil-sunucu mimarisini kapsayacak şekilde genişletilmesi `docs/literatur/yontem_kararlari.md` karar kaydında sürüm numarasıyla (`v1 → v5`) kayıt altına alınmıştır. Önceden belirlenen ana karşılaştırma kolları (`H1`, `F1`, `Y2`) geriye dönük değiştirilmemiş; tüm yeni iyileştirmeler ayrı deney kimlikleriyle (`H13–H15`, `F17–F33`, `E4–E7`) kataloğa eklenmiştir. Projenin başlangıcından final sunumuna kadar gerçekleşen iş takvimi Şekil 11'de gösterilmiştir.

![Şekil 11. Projenin başlangıcından sonuçlandırma aşamasına kadar gerçekleşen çalışma takvimi.](fig/gantt_v2.png)

# 6. Sonuç, Hedeflerin Gerçekleşme Oranı ve Gelecek Önerileri

Proje başlangıcında ve yöntem karar belgesinde tanımlanan tüm mühendislik ve araştırma hedeflerinin gerçekleşme durumu Tablo 6'da sunulmuştur.

| Proje Hedefi | Başarı Ölçütü | Gerçekleşen Çıktı | Oran |
|---|---|---|---|
| Saat bölgesinin sayfadaki yazılardan otomatik ayrılması | Kör kutulara karşı ortalama `IoU ≥ 0,75` | `R1` klasik bulucu `49/49` tespit, ortalama **`IoU = 0,853`** (`%93,9` başarı) | %100 |
| Klinik açıdan anlamlı geometrik ve derin öznitelik boru hattı | Kapanmamış çemberlerde bile hatasız çıkarım | Konveks zarf onarımıyla `49/49` geçerli çıkarım, 30 el yapımı + 6 CNN gövdesi | %100 |
| Danışman yöntemi dahil çoklu model ailesi karşılaştırması | Aynı `splits_v1` bölmesinde sızıntısız ölçüm | 71 deney tanımı ve duyarlılık koşuları; `E4` (`AUC 0,909`, `F1-Makro 0,790`), `E5` (`AUC 0,890`, `F1-Makro 0,779`) | %100 |
| Aşırı öğrenme ve veri sızıntısının bilimsel denetimi | Permütasyon `null ≈ 0,50`, düşük genelleme açığı | Açık `+0,342 → +0,097`; permütasyon `null = 0,471–0,501`; 3 yeni bölme tohumunda `E5 AUC = 0,873` | %100 |
| Kısayol (çekim koşulu) kontrol modellerini istatistiksel geçme | Hem `K1` hem `K2`'yi %95 GA sıfırı dışlayarak geçme | Karşılanmadı: `E4 − K2 = +0,110` (GA sıfırı içeriyor), bütün saat kolları `K1`'in altında | %0 *(Veri kısıtı)* |
| GPU'suz sunucu ve telefondan çalışan karar destek uygulaması | `< 1,5 sn` CPU yanıtı, ana ekrana kurulabilir mobil arayüz | Sunucuda **`0,95 sn`** yanıt (geliştirme bilgisayarında `731,5 ms`), yapay testte `0/10` etiket dönmesi, ~13 KB kurulabilir Mobil PWA ve 141 geçen test | %90 *(dış HTTPS erişimi bekliyor)* |

**Genel değerlendirme ve gelecek önerileri:** Bu çalışmada 49 telefon fotoğrafından oluşan küçük ve dengesiz bir veri setinde saat bulma (`R1`), ön işleme, veri artırma, düşük kapasiteli sınıflandırma ve eşik kalibrasyonu adımlarıyla çapraz doğrulama skorları belirgin biçimde yükseltilmiş (`AUC = 0,890–0,909`, `F1-Makro = 0,779–0,790`) ve çalışan bir sunucu-mobil prototipi kurulmuştur. Bununla birlikte saati görmeyen `K1` kontrolü hâlâ daha yüksek skor aldığı, oturumlar arası özgüllük zayıf kaldığı ve modeller sonuçlar görülerek seçildiği için bu skorlar DEHB'nin saat çiziminden ayırt edilebildiğini göstermez; model çıktıları tanı kanıtı olarak yorumlanamaz. Çalışmanın bir sonraki aşamasında:
1. Her iki sınıftan (DEHB ve sağlam) **aynı aydınlatma, aynı kağıt türü ve aynı oturum protokolüyle** en az `100+` bağımsız katılımcı çizimi toplanması ve katılımcı yaş/cinsiyet normlarının modele dahil edilmesi,
2. Sabit bir aydınlatma çerçevesi veya kamera kılavuz çemberi içeren kontrollü mobil çekim protokolüyle arka plan varyansının kaynağında sıfırlanması,
3. Statik kağıt fotoğrafına ek olarak dijital tablet/kalem üzerinden çizim hızı, duraksama süresi ve kalem basıncı gibi dinamik zaman serisi özniteliklerinin [1] sisteme entegre edilmesi önerilmektedir.

# 7. Kaynaklar

1. Ö. Yıldız Budak, M. F. Adak, E. Sarıgedik, "A Novel Approach to ADHD Detection Using Handwriting and Image Processing," in *Proc. 7th Int. Congress on Human-Computer Interaction, Optimization and Robotic Applications (ICHORA)*, IEEE, 2025, doi: 10.1109/ICHORA65333.2025.11017072.
2. A. Ghanizadeh, S. Safavi, M. Berk, "Clock face drawing test performance in children with ADHD," *Basic and Clinical Neuroscience*, vol. 4, no. 1, pp. 50–56, 2013.
3. M. Y. Kibby, M. J. Cohen, G. W. Hynd, "Clock face drawing in children with attention-deficit/hyperactivity disorder," *Archives of Clinical Neuropsychology*, vol. 17, no. 6, pp. 531–546, 2002.
4. M. Hu et al., "A novel vision transformer model produces clock drawing test scores as accurate as expert human coders," *Scientific Reports*, vol. 16, art. 4032, 2026, doi: 10.1038/s41598-025-34064-6.
5. A. Vabalas, E. Gowen, E. Poliakoff, A. J. Casson, "Machine learning algorithm validation with a limited sample size," *PLoS ONE*, vol. 14, no. 11, e0224365, 2019, doi: 10.1371/journal.pone.0224365.
6. J. Sauvola, M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognition*, vol. 33, no. 2, pp. 225–236, 2000.
7. R. Geirhos et al., "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, pp. 665–673, 2020.
8. A. J. DeGrave, J. D. Janizek, S.-I. Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal," *Nature Machine Intelligence*, vol. 3, pp. 610–619, 2021.
9. G. Varoquaux, "Cross-validation failure: Small sample sizes lead to large error bars," *NeuroImage*, vol. 180, pp. 68–77, 2018.
10. S. Amini et al., "An AI-assisted method for dementia detection using images from the clock drawing test," *Journal of Alzheimer's Disease*, vol. 83, no. 2, pp. 581–589, 2021, doi: 10.3233/JAD-210299.
11. M. B. Bone et al., "A vision transformer approach for fully automated and scalable dementia screening using clock drawing test images," *Alzheimer's & Dementia: DADM*, vol. 17, e70171, 2025.
12. P. Y. Simard, D. Steinkraus, J. C. Platt, "Best practices for convolutional neural networks applied to visual document analysis," in *Proc. ICDAR*, 2003, pp. 958–963.
13. J. Kunhoth, S. Al-Maadeed, M. Saleh, Y. Akbari, "CNN feature and classifier fusion on novel transformed image dataset for dysgraphia diagnosis in children," *Expert Systems with Applications*, vol. 231, art. 120740, 2023.
14. D. Ruíz-Vazquez et al., "Exploring Convolutional Neural Networks Architectures for the Classification of Hand-Drawn Shapes in Learning Therapy Applications," *Computación y Sistemas*, vol. 24, no. 4, pp. 1483–1497, 2020.
15. G. S. Collins et al., "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods," *BMJ*, vol. 385, e078378, 2024.
