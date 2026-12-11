---
baslik: Saat Çizimlerinden Görüntü İşleme Teknikleri ile DEHB Tespiti
alt_baslik: BSM 401 Bilgisayar Mühendisliği Tasarımı — 4. Ara Rapor (Sonuçlandırma ve Değerlendirme)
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
- **Sunucu ve kurulabilir mobil uygulama (PWA) dağıtımı:** Sınanan beş yapay kamera bozulmasında `0/10` etiket dönmesi gösteren **`E5`** topluluğu üretim paketi (`models/final/`) olarak dışa aktarıldı; GPU gerektirmeyen FastAPI REST servisi (~`731,5 ms` CPU çıkarım süresi) ve telefon ana ekranına kurulabilen ~13 KB boyutunda hafif Mobil PWA arayüzü devreye alındı. Otomatik test sayısı **142 geçen teste (0 hata)** ulaştı.

## 1.1 Projenin başından bugüne genel değerlendirme

Proje dört raporluk bir çizgide ilerlemiştir (öneri ve planlama; analiz ve tasarım; uygulama; sonuçlandırma). Kararlar tek bir karar kaydında (`docs/literatur/yontem_kararlari.md`) tutulmuştur.

Projenin sayılarla özeti {{T:sayilar}}'de verilmiştir. Bütün değerler `runs/` altındaki tahmin dosyalarından veya test çıktılarından üretilmiştir.

**{{T:sayilar}}.** Projenin sayılarla özeti.

| Ölçü | Değer |
|---|---|
| Veri | 49 telefon fotoğrafı (39 DEHB, 10 sağlam), her biri 3120×4160 piksel, iki çekim oturumu |
| Deney kataloğu | 71 deney tanımı; 43 kolun metrikleri `tum_metrikler_ozeti.csv` dosyasında |
| Değerlendirme | 5-kat × 10 tekrar tabakalı çapraz doğrulama (50 dış kat), sabit test kümesi yok |
| En yüksek çapraz doğrulama skoru | `E4` topluluğu: ROC-AUC 0,909, F1 (DEHB) 0,917, F1 makro 0,790 |
| Saati görmeyen kontrol (`K1`) | ROC-AUC 0,945; hiçbir saat kolu bunu geçemedi |
| Üretim paketi | `E5` topluluğu; CPU'da ortalama 731,5 ms |
| Otomatik test | 142 geçen test, 0 başarısız |
| Şekil ve tablo | Bu raporda 12 şekil ve 11 tablo; tam metrikler `tum_metrikler_ozeti.csv` dosyasında |

**Dürüst özet:** Çalışan bir karar destek prototipi kurulmuş ve ölçüm hattı sızıntıya karşı sıkı denetlenmiştir. Buna karşılık 49 görüntülük veride sınıf ile çekim oturumu iç içe geçtiği için hiçbir saat modelinin "saatten ayırt ettiği" iddia edilemez. Bu sonuç bir başarısızlık değil, ölçüm hattının işe yaradığının kanıtıdır: kısayol tam da bu denetimlerle bulunmuştur.

# 2. Tamamlanmış Sistem Mimarisi ve Uygulama Detayları

## 2.1 Nihai sistem mimarisi ve yazılım yapısı

Geliştirilen yazılım, deneysel tekrarlanabilirlik ile gerçek zamanlı mobil/web karar destek sunumunu tek bir Python 3.12 paketi (`cdt`) altında birleştirmektedir. Bütün hiperparametre ızgaraları, ön işleme sabitleri, artırma aralıkları, karar eşikleri ve rastgelelik tohumu (`42`) `configs/*.yaml` dosyalarında tutulur; kaynak kod içinde sabitlenmiş sihirli sayı bulunmaz. Nihai sistem mimarisi {{F:mimari}}'de gösterilmiştir.

![{{F:mimari}}. Tamamlanmış uçtan uca karar destek sistemi ve deney mimarisi.](fig/mimari_v2.png)

Projenin modüler klasör yapısı ve her bileşenin sorumluluğu yukarıda özetlenmiştir. Deney kataloğundaki (`configs/experiments.yaml`) 71 deney tanımı ve duyarlılık koşuları (`@roi=R1`, `@session=20220103`, `@dengesizlik=smote`) `uv run cdt run <kimlik>` komutuyla çalıştırılır ve her koşu `runs/<tarih>_<kimlik>_splits_v1/` altına tahminlerini (`predictions.csv`), metriklerini (`metrics.json`) ve yapılandırma kopyasını (`config.snapshot.yaml`) yazar.

Kaynak kod `src/cdt/` altında şu modüllerde toplanır: `data`, `audit`, `splits` (veri ve bölmeler); `roi`, `annotate` (saat bulma ve kör etiketleme); `preprocess`, `augment` (P0–P4, A0–A6); `features_handcrafted`, `features_deep` (öznitelikler); `models_classic`, `models_finetune`, `yolo_arms`, `ensemble` (model kolları ve topluluklar); `metrics`, `evaluate` (ölçüm); `predict`, `api`, `mobile_ui` (çıkarım, REST servisi, mobil uygulama); ayrıca `app/main.py` (Streamlit), `deploy/` ve 142 test (`tests/`).

## 2.2 Saat bölgesi bulma ve ön işleme hattı

Veri setindeki sayfalarda saat çiziminin yanında çocukların isimleri, tarih notları veya aritmetik işlemleri yer almaktadır. Modelin bu saat dışı ipuçlarına bakmasını engellemek için üç saat bölgesi (ROI) yöntemi uygulanmıştır:

- **Etikete kör elle kutu (`R0`, varsayılan değerlendirme kutusu):** 49 fotoğraf rastgele sırayla ve sınıf etiketi gizlenerek (`0001.jpg`–`0049.jpg`) dışa aktarıldı; yalnızca saatin dış sınırını saran kutular çizildi.
- **İyileştirilmiş klasik görüntü işleme bulucusu (`R1`, canlı sunucu varsayılanı):** Üçüncü ara raporda `0,83` IoU alan klasik bulucu, bu dönemde sayfa kenarına temas eden masa gölgelerini temizleyen kenar maskelemesi, çok ölçekli morfolojik kapama ve bileşen dairesellik/halka skoru ile güçlendirildi. Güncelleme sonucunda 49 tam sayfa fotoğrafın **49'unda da saat başarıyla bulundu**, ortalama örtüşme **IoU = 0,853** ve `IoU ≥ 0,70` başarı oranı **%93,9** oldu.
- **YOLO11s saat dedektörü (`R2`):** Yalnızca dış eğitim katlarında tek sınıflı (`saat`) olarak eğitilen dedektör, dış test katlarında ortalama **IoU = 0,79** (%88 başarı) elde etti.

Bulunan saat kutusu %10 kenar payıyla kareye tamamlanarak kırpılır ve beş ön işleme seçeneğinden geçirilir: `P0` gri tonlama; `P1` morfolojik arka plan bölme ile aydınlatma düzeltmesi + CLAHE yerel kontrast artırma; `P2` parlaklık ve kağıt rengi bilgisini tamamen silen uyarlamalı Sauvola ikili eşiklemesi [6]; `P3` düzeltilmiş gri, CLAHE ve Canny kenar haritasından oluşan üç kanallı temsil; ve bu dönemde geliştirilen **`P4` zemin beyazlatma temsili** (bilateral kenar koruyucu filtre + kağıt zemini beyazlatma + ikili maske + Öklid mesafe dönüşümü üç kanalı). Ayrıca kırpılan bölgede mürekkep oranı `< 0,002` (`bos`), `> 0,50` veya ham parlaklık `< 40` (`cok_koyu`), kısa kenar `< 64 piksel` (`cok_kucuk`) ya da Laplacian keskinlik varyansı `< 8,0` (`cok_bulanik`) olduğunda sistem sınıflandırma yapmayı reddeder ve `"analiz edilemedi"` döndürür ({{F:akis}}).

![{{F:akis}}. Tek fotoğraf üzerinde çalışan karar destek analiz ve kalite reddi akışı.](fig/akis_v2.png)

Aynı akışın her adımının çıktısı {{F:onisleme}}'de görülmektedir. Gerçek çocuk çizimi yayımlanmadığı için panel, `tests/synthetic.py` ile üretilen sentetik bir saat ve gürültülü sayfa üzerinde, üretimdeki kodun kendisiyle hazırlanmıştır: sayfa, `R1` kutusu, kare kırpma ve `P0–P4` temsilleri.

![{{F:onisleme}}. Sentetik saat sayfası üzerinde saat bulma, kırpma ve P0–P4 ön işleme temsilleri (üretim kodu, sentetik veri).](fig/f_onisleme_paneli.png)

## 2.3 Öznitelik mühendisliği ve veri artırma rejimleri

Klinik literatürde DEHB tanılı çocukların saat çizimlerinde dış çember kapanmama hataları, rakamların bir çeyreğe yığılması (mekansal planlama güçlüğü) ve akrep-yelkovan açısının hedef saatten sapması bildirilmektedir [2, 3]. Üçüncü ara rapordaki ilk geometrik çıkarıcıda, çocukların çemberi tam kapatmadığı 22 çizimde iç boşluk maskesi oluşmadığı için rakam bileşeni sayısı sıfır (`n_components = 0`) çıkıyordu. Bu dönemde **konveks zarf (convex hull) tabanlı iç-maske onarımı** ve uyarlamalı Hough doğru parçası eşikleri eklendi; böylece `n_components = 0` hatası **22/49'dan 0/49'a indirildi**, en az iki ibre tespit edilen saat sayısı **12/49'dan 30/49'a yükseldi** ve toplam **30 el yapımı öznitelik** (dış dairesellik, konveks katılık, ağırlık merkezi kayması, dört çeyrek mürekkep dengesizliği, açısal boşluk, yarıçap tutarlılığı, ibre açısı/uzunluk oranı, iskelet uç/dal yoğunluğu, LBP, GLCM, Gabor, HOG ve Hu momentleri) kararlı hale getirildi.

Veri artırma yalnızca her dış katın eğitim görüntülerine uygulanır; doğrulama ve dış test görüntüleri her zaman orijinaldir. Saat yönünü ve rakam dizilimini bozacağı için yatay/dikey çevirme ile 90°/180° döndürme bütün saat kollarında yasaklanmıştır. Altı artırma rejimi tanımlanmıştır:

Rejimler: `A0` yok; `A1` ±10° döndürme, ölçek 0,85–1,15, ±%10 kaydırma, ±5° eğme; `A2` A1 + parlaklık/kontrast, bulanıklık, gürültü, perspektif; `A3` A2 + çizgi kalınlığı ve elastik bozulma; `A4` yerel ızgara bükülmesi, gölge gradyanı, mikro silme; `A5` rastgele alt-dönüşüm politikası; `A6` A4/A5 + kamera bulanıklığı ve agresif JPEG sıkıştırma.

{{F:artirma}}'da A0–A6 rejimlerinin aynı sentetik saat üzerindeki örnek çıktıları verilmiştir. Çevirme ve 90°/180° döndürme hiçbir rejimde bulunmaz.

![{{F:artirma}}. A0–A6 veri artırma rejimlerinin aynı sentetik saat üzerindeki örnek çıktıları.](fig/f_artirma_paneli.png)

Azınlık sınıfındaki (sağlam, `n = 10`) örnek azlığını dengelemek için eğitim katında sağlam görüntülere DEHB görüntülerinden 4 kat fazla artırılmış kopya üretilir (sağlam başına 16, DEHB başına 4 kopya).

## 2.4 Sınıflandırma kolları, eşik kalibrasyonu ve aşırı öğrenme karşıtı yöntemler

Değerlendirme protokolünde sabit bir test kümesi ayrılmamıştır; 49 görüntüde %20'lik tek bir test ayrımı yalnızca 2 sağlam örnek içerir ve yüksek varyans üretir [5]. Bunun yerine değişmez `manifests/splits_v1.csv` üzerinde **tekrarlı tabakalı 5-kat × 10 tekrar** (toplam 50 dış kat; her test katında ~8 DEHB ve tam 2 sağlam) uygulanmıştır. Eğitimde artırılmış kopyalar üretildiğinde aynı orijinal çizimin kopyalarının iç doğrulamada hem eğitim hem doğrulama tarafına düşmesini önlemek için **orijinal görüntü kimliğine göre gruplu tabakalı iç 4-kat CV** uygulanmıştır.

Sabit `0,50` eşiği dengesiz veride hemen her örneği çoğunluk sınıfına (DEHB) atadığı için iki sızıntısız iç-CV eşik kalibrasyonu eklenmiştir:
1. **Güvenli Youden eşiği (`youden_threshold`):** İç-CV kat-dışı olasılıkları üzerinde `Duyarlılık + Özgüllük − 1` değerini maksimize eden eşik bulunur; uç değer çökmesini önlemek üzere sonlu eşikler `[0,15, 0,92]` aralığında kırpılır.
2. **Büzüştürülmüş `F1-Makro` eşiği (`f1macro_threshold`):** İç-CV üzerinde iki sınıfın F1 ortalamasını maksimize eden eşik bulunur ve küçük örneklem varyansını azaltmak için `0,50` merkeze doğru `0,70 × t* + 0,30 × 0,50` biçiminde büzüştürülür.

Küçük örneklemde (`39` eğitim görüntüsü × `1024` DenseNet121 özniteliği) eğitim başarısının `1,000` olup test başarısının düşmesini (aşırı öğrenmeyi) engellemek amacıyla dört düşük kapasiteli sınıflandırıcı geliştirilmiştir:
Dört düşük kapasiteli sınıflandırıcı kullanılmıştır: `pca_lr` (eğitim katında öğrenilen en fazla 12 temel bileşene izdüşüm + LR), `nc_cosine` (hiperparametresiz kosinüs prototip sınıflandırıcı), `rf_reg` (derinliği 2–3 ile sınırlı rastgele orman) ve `bag_lr` (%25 öznitelik alt kümeleriyle 31 güçlü L2 cezalı LR'nin ortalaması).

### Algoritma özetleri

Eşik kalibrasyonu ve topluluk kararı aşağıdaki adımlarla çalışır. Bütün adımlar yalnızca dış katın eğitim kısmını kullanır.

```
EŞİK KALİBRASYONU (youden_threshold)
GİRDİ: dış eğitim görüntüleri G (orijinal kimlik gruplu), etiketler y
1. G üzerinde gruplu tabakalı iç 4-kat oluştur (artırılmış kopyalar kendi orijinaliyle aynı kata girer)
2. Her iç kat için: modeli kalan katlarda eğit, kat-dışı olasılık p_oof üret
3. roc_curve(y, p_oof) → (FPR, TPR, eşikler); sonsuz ve uç eşikleri at
4. t* = argmax (TPR − FPR); t* değerini [0,15; 0,92] aralığına kırp
5. Modeli tüm eğitim kısmında yeniden eğit; test katına t* ile karar ver
ÇIKTI: dış test olasılıkları ve eşik t*

TOPLULUK KARARI (E5, models/final)
GİRDİ: kırpılmış saat X (kalite kapıları geçti)
1. H13: P2 ikili görüntüden geometrik + doku öznitelikleri → rastgele orman → p1   (eşik 0,584)
2. F17: P1 görüntü → DenseNet121 gövdesi (donmuş) → düzenlileştirilmiş LR → p2    (eşik 0,912; A4 ile eğitildi)
3. F25: P4 görüntü → DenseNet121 → LR → p3                                         (eşik 0,907; A6 ile eğitildi)
4. F26: P1 görüntü → DenseNet121 → LR → p4                                         (eşik 0,920; A6 ile eğitildi)
5. Her üyenin olasılığı kendi Youden eşiği 0,5'e gelecek biçimde yeniden ölçeklenir
6. p = ortalama(p1, p2, p3, p4)
7. Risk bandı: p < 0,4 düşük · 0,4 ≤ p ≤ 0,6 belirsiz · p > 0,6 yüksek
8. Kalite kapısı başarısızsa skor üretilmez: "analiz edilemedi" (gerekçe: bos, cok_koyu, cok_kucuk, cok_bulanik, saat_bulunamadi)
ÇIKTI: p, risk bandı, uyarı metni
```

## 2.5 Hafif CPU sunucu servisi ve kurulabilir Mobil PWA uygulaması

Modelin klinik veya eğitim ortamında cep telefonundan ek donanım gerektirmeden kullanılabilmesi için istemci-sunucu mimarisi kurulmuştur (`src/cdt/api.py`, `src/cdt/mobile_ui.py`, `deploy/Dockerfile.cpu`):

- **GPU'suz (CPU-Only) FastAPI Sunucusu:** Sunucu açılışında (`lifespan`) `models/final/` altındaki **`E5`** topluluk paketi belleğe yüklenir ve sentetik bir ısıtma (warm-up) çıkarımı yapılarak ilk istek gecikmesi ortadan kaldırılır. OpenBLAS/OMP iş parçacığı kilitlenmelerini önlemek üzere `torch.set_num_threads(2)` ve `torch.inference_mode()` kullanılır. Standart CPU üzerinde uçtan uca tek fotoğraf yanıt süresi ortalama **731,5 ms** (`724,6–741,3 ms`) ölçülmüştür.
- **Kurulabilir Hafif Mobil PWA (`/mobile`):** Harici JavaScript çerçevesi veya uygulama mağazası paketi gerektirmeyen, toplam **~13 KB** boyutunda tek sayfalık Progressive Web App geliştirilmiştir (`manifest.webmanifest`, `sw.js`, `icon.svg`). Android (Chrome) ve iOS (Safari) cihazlarda **"Ana Ekrana Ekle / Uygulamayı Yükle"** seçeneğiyle telefonun ana ekranına **"CDT Destek"** ikonuyla tam ekran (`standalone`) uygulama olarak kurulur.
- **Sunucu kurulumu:** Servis, 2 sanal işlemcili ve 3,8 GB bellekli bir Linux sunucusuna Docker konteyneri olarak kurulmuştur (bellek sınırı 1 GB, ölçülen kullanım yaklaşık 466 MB). Kimlik doğrulama henüz bulunmadığı için port yalnızca sunucunun yerel arayüzüne (`127.0.0.1`) açılmıştır. Doğrulama yalnızca sentetik bir saat çizimiyle yapılmış, sunucu ile geliştirme bilgisayarı aynı skoru (`0,6752`) üretmiş, yanıt süresi ilk istekte yaklaşık `1,8 sn`, sonraki isteklerde `0,95 sn` olmuştur. Sunucuya veri seti fotoğrafı gönderilmemiştir.
- **Sunucudaki modelin eğitim verisi:** `models/final/` paketi (`E5`), veri setindeki 49 görüntünün tamamıyla eğitilerek dışa aktarılmıştır; ayrı bir test görüntüsü bırakılmamıştır. Bu nedenle sunucuda veri setindeki aynı çizimlerin denenmesi iyimser (eğitimde görülmüş) skor üretir ve başarım kanıtı sayılmaz. Başarım yalnızca çapraz doğrulama sonuçlarından (Bölüm 3) okunmalıdır.
- **Uç noktalar:** Servisin dört işlevsel ucu ve üç PWA dosyası {{T:api}}'da özetlenmiştir.

- **Veri tasarrufu ve gizlilik:** Mobil istemci, 4–5 MB boyutundaki `3120×4160` kamera fotoğraflarını yüklemeden önce tarayıcı içi `<canvas>` üzerinde uzun kenarı `1600 piksel` olacak şekilde JPEG (`0,85`) olarak ~200 KB boyuta küçültür. İsteğe bağlı olarak kullanıcı parmağıyla saat bölgesini çerçeveleyebilir (`box` parametresi). Fotoğraflar sunucu diskine kesinlikle kaydedilmez; cihaz içindeki geçmiş listesi (`localStorage`) yalnızca son 10 analizin tarih, risk bandı ve sayısal skorunu tutar. Mobil arayüz {{F:mobil}}'te gösterilmiştir.

**{{T:api}}.** REST uç noktaları ve PWA kaynakları.

| Uç nokta | Yöntem | İşlev |
|---|---|---|
| `/api/v1/health` | GET | Servis ve model durumu |
| `/api/v1/model-info` | GET | Model sürümü, üyeler, eşik ve uyarı metni |
| `/api/v1/analyze` | POST | Fotoğraf (multipart `file` veya JSON `image_base64`) → skor, risk bandı, kırpma, öznitelik özeti; isteğe bağlı `box`, `detector`, `tta`, `return_images` |
| `/mobile`, `/manifest.webmanifest`, `/sw.js`, `/icon.svg` | GET | Kurulabilir mobil uygulama (PWA) kaynakları |

Dağıtım: CPU Docker görüntüsü (1 GB bellek, 1 CPU), yükleme sınırı 12 MB ve 40 megapiksel, aynı anda tek çıkarım, görüntüler diske yazılmaz.

![{{F:mobil}}. Telefon ana ekranına kurulabilen hafif Mobil PWA arayüzü (/mobile): canlı sunucu ve E5 model durumu, tanı koymama uyarısı ve doğrudan Kamera/Galeri akışı.](fig/mobil_pwa.png)

# 3. Kapsamlı Test ve Değerlendirme Sonuçları

## 3.1 Yazılım doğrulama ve kalite kapısı testleri

Sistemin her modülü sentetik saat ve sayfa üreticileriyle desteklenen otomatik birim ve entegrasyon testleriyle doğrulanmıştır (`tests/`). Testler veri bütünlüğü, bölmelerde sızıntı olmaması, saat bulma, ön işleme, artırma kısıtları (çevirme yasağı), metrikler, model hatları ve API davranışını kapsar. Son koşuda **142 test geçmiş, başarısız test olmamıştır** (ağ/GPU gerektiren 6 `slow` testi hariç).

Buna ek olarak `models/final` (`E5`) paketi üzerinde yapılan uçtan uca kalite kapısı doğrulamasında: (i) veri setindeki 49 tam sayfa fotoğrafın tamamında (`user_box=None`, otomatik `R1` bulucu ile) sistem **`49/49` geçerli sonuç (`status = "ok"`)** döndürmüş; (ii) boş beyaz sayfada `saat_bulunamadi`, karanlık görüntüde `cok_koyu` ve aşırı odak kaybında (`GaussianBlur σ = 18`) `bos/cok_bulanik` gerekçeleriyle skor üretmeyi reddederek güvenli biçimde `"analiz edilemedi"` yanıtı vermiştir.

## 3.2 Veri denetimi ve kısayol (shortcut learning) analizi

Veri denetiminde saptanan en kritik bulgu, sınıf etiketi ile fotoğraf çekim oturumu arasındaki karışıklıktır: 39 DEHB fotoğrafının tamamı `03.01.2022` sabah oturumunda çekilmişken, 10 sağlam fotoğrafın 5'i aynı gün öğleden sonra, 5'i ise iki ay sonra (`09.03.2022`) çekilmiştir. {{F:denetim}}'te görüldüğü üzere, saat çiziminin kendisine hiç bakmadan yalnızca tam sayfanın parlaklık standart sapması bile iki grubu büyük ölçüde ayırmaktadır (DEHB `57,5 ± 4,6` karşısında sağlam `68,6 ± 3,5`).

![{{F:denetim}}. Sınıflara göre tam sayfa ham fotoğraf istatistikleri (saat çizimi içeriğinden bağımsız arka plan dağılımı).](fig/denetim_v2.png)

Bu nedenle projede herhangi bir modelin başarısı tek başına değerlendirilmemiş; saati hiç görmeyen `K1` (tam sayfa parlaklık/renk/keskinlik istatistikleri) ve saatin beyaz kutuyla kapatıldığı `K2` (saat maskeli sayfa) kontrolleriyle eşli tabakalı bootstrap (`ΔAUC`) üzerinden karşılaştırılmıştır:

- **Saat dışı sayfa kontrolü (`K1` ve `K2`):** `K1` modeli `0,945`, saat bölgesi kapatılmış sayfa (`K2`) ise `0,740` ROC-AUC almıştır. İlk dönemdeki temel kollar `K2`'nin de gerisindedir (`H1 − K2 = −0,249`, `F1 − K2 = −0,179`). Yeni `E4` (`0,909`), `F17` (`0,906`) ve `E5` (`0,890`) modelleri `K2`'nin üzerine çıkmıştır; ancak farkların %95 güven aralıkları sıfırı içermektedir (`E4 − K2 = +0,110`, GA `−0,02 – +0,26`; `F17 − K2 = +0,095`, GA `−0,04 – +0,25`; `E5 − K2 = +0,092`, GA `−0,04 – +0,24`). Ayrıca nokta tahmini olarak hepsi `K1`'in altındadır (`E4 − K1 = −0,038`, `E5 − K1 = −0,056`). **Bu nedenle önceden belirlenen ölçüte göre hiçbir model için "saatten ayırt ediyor" denemez.**
- **Parlaklık ve renk bilgisinden arındırılmış girdi (`P2` Sauvola ikili modeller):** Görüntüyü yalnızca siyah mürekkep (`0`) ve beyaz zemin (`1`) piksellerine indirgeyerek bütün aydınlatma, renk tonu ve kağıt parlaklığı bilgisini silen **`H13`** (`AUC = 0,817`, `BA = 0,754`, `F1-Makro = 0,716`), **`H14`** (`AUC = 0,801`, `F1-Makro = 0,727`) ve **`F24`** (`Sauvola P2 + DenseNet121 + Shrinkage LDA`, `AUC = 0,797`, `BA = 0,729`, `F1-Makro = 0,707`) modellerinin ~`0,80–0,82` ROC-AUC elde etmesi, saat çiziminin geometrik yapısında ayırt edici bir sinyal bulunabileceğine işaret etmektedir. Ancak bu bir kanıt değildir: ikili görüntü de kalem ve çekim farklarının izini taşıyabilir, `H13` yalnızca `03.01.2022` oturumu içinde `0,662` ROC-AUC'ye düşmektedir ve `n = 10` sağlam örnekle güven aralıkları geniştir.

Kontrollere karşı farkın tamamı {{F:delta}}'da eşli bootstrap aralıklarıyla verilmiştir. İlk dönemin ana kolları (`H1`, `F1`, `Y2`) `K1`'in altında ve aralıkları sıfırın dışında kalmaktadır. Yeni kollar (`H13`, `F17`, `E4`, `E5`) `K1`'e yaklaşmış, `K2`'nin nokta tahmin olarak üzerine çıkmıştır; ancak hiçbirinin aralığı sıfırı dışlamamaktadır. 

![{{F:delta}}. Seçili modellerin saati görmeyen K1 ve saat maskeli K2 kontrollerine karşı ROC-AUC farkı ve eşli bootstrap %95 güven aralığı.](fig/f_delta_auc.png)

Her görüntünün tekrar-ortalamalı skorunu sınıf ve çekim oturumuna göre gösterir. `K1`'in neredeyse tek başına sayfa parlaklığıyla iki sınıfı ayırdığı, saat modellerinde ise 03.01.2022 oturumundaki sağlam çizimlerin  DEHB'lere karıştığı görülür; 09.03.2022 sağlamları  ise çoğunlukla kolayca ayrılır. Bu örüntü oturum etkisinin saat kollarında da tamamen silinmediğini düşündürür.

## 3.3 Model ailelerinin karşılaştırması, F1 skorları ve karmaşıklık matrisleri

Sınıf dağılımının %79,6 DEHB (39/49) ve %20,4 sağlam (10/49) olduğu bu veri setinde tek başına **Doğruluk (Accuracy)** ve **DEHB sınıfı F1 skoru (`F1-DEHB`)** dikkatle yorumlanmalıdır: hiçbir görüntüyü incelemeden herkese "DEHB" diyen çoğunluk referansı (`K0`) bile `%79,6` doğruluk ve **`0,886` `F1-DEHB`** alırken sağlam sınıfında `0,000` F1 alır ve **`F1-Makro` skoru `0,443`**, **MCC değeri `0,000`** olur. Bu nedenle {{T:modeller}}'de `F1-DEHB` ile birlikte **`F1-Makro`**, **MCC** ve **ROC-AUC** verilmiştir. Skorlar 10 tekrarın ortalaması, karmaşıklık matrisi (`TN/FP/FN/TP`) ise 49 görüntünün tekrar ortalaması kat-dışı tahminlerinden hesaplanmıştır. Tabloda seçili kollar gösterilmiştir.

**{{T:modeller}}.** Seçili kolların başarım metrikleri ve karışıklık matrisi sayıları (10 tekrar ortalaması).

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

{{T:modeller}} ve {{F:karsilastirma}} birlikte incelendiğinde öne çıkan temel bulgular şunlardır:

Öne çıkan bulgular: (i) Temel kollar `H1` ve `F1` sağlam çizimlerin çoğunu DEHB sayarken (FP ≈ 7,3), açık kontur düzeltmesi, `A4–A6` artırmaları ve Youden eşiğiyle `E4` (AUC 0,909, F1 makro 0,790) ve `E5` (AUC 0,890, F1 makro 0,779) duyarlılığı %91–92'de tutup özgüllüğü %64–66'ya çıkarmıştır. (ii) Uçtan uca eğitilen `Y1a`, `Y2` ve `T2` 39 görüntüde çoğunluk sınıfına çökmüştür; donmuş öznitelik ve düzenlileştirilmiş sınıflandırıcı (`F17`, AUC 0,906) daha iyidir. (iii) `bag_lr` ve `nc_cosine` ile kurulan `E7`, F1 DEHB'i 0,900'e çıkarmış ama özgüllüğü düşürmüştür; iki sınıfı en dengeli ayıran `E4` ve `E5`'tir.

![{{F:karsilastirma}}. Temsilci kontrol, temel, tekil, düşük kapasiteli ve topluluk modellerinin ROC-AUC, F1 (DEHB) ve F1-Makro karşılaştırması.](fig/fig_model_karsilastirma_auc_f1.png)

### Bütün kolların karışıklık matrisleri ve F1 değerleri

{{F:cmgrid}}, 24 kolun karışıklık matrisini aynı ölçekte gösterir. Hücrelerdeki sayılar 49 görüntünün tekrar-ortalamalı skorunun 0,5 eşiğinde sınıflanmasıyla elde edilmiştir; başlıktaki F1 değerleri aynı matristen hesaplanır (bu yüzden {{T:modeller}}'deki 10 tekrar ortalamalı F1 ile küçük farklar olabilir). Renk, satır oranını (sınıf içi isabet) gösterir; böylece 10 sağlam ile 39 DEHB satırı adil biçimde karşılaştırılır.

![{{F:cmgrid}}. 24 kolun 49 görüntü karışıklık matrisleri (satır: gerçek, sütun: tahmin) ve başlıkta ROC-AUC, F1 (DEHB) ve F1 makro.](fig/f_cm_izgara.png)

Tek bir F1 yerine her iki sınıf için kesinlik, duyarlılık ve F1 {{T:sinifbazli}}'da verilmiştir. "Hep DEHB" diyen `K0` DEHB için 0,886 F1 alırken sağlam için 0 alır; bu yüzden raporda birincil ölçü olarak F1 makro, MCC ve ROC-AUC kullanılmıştır.

**{{T:sinifbazli}}.** Seçili kollarda sınıf bazlı kesinlik, duyarlılık ve F1 (49 görüntü, eşik 0,5).

<!-- INCLUDE ek_sinif_bazli.md -->

Bu tablodan üç sonuç çıkar. Birincisi, `E4` (sağlam F1 0,737) ve `F17` (0,700) sağlam sınıfı ilk dönem kollarından (`H1` 0,286, `F1` 0,235) çok daha iyi yakalar. İkincisi, `Y2` ve `E7` sağlam için kesinlik 1,00 gösterir ama duyarlılık 0,10–0,20'dir: yalnızca bir iki görüntüye "sağlam" derler ve çoğu sağlamı kaçırırlar. Üçüncüsü, `E5` DEHB tarafında `E4` kadar iyi değildir (F1 0,897 ve 0,937) ve sağlam F1'i 0,600'dür; üretim paketi olarak seçilme gerekçesi çapraz doğrulama skoru değil, kamera bozulmasına dayanıklılığıdır (Bölüm 3.5).

Bootstrap güven aralıkları ve 43 kolun tüm metrikleri `docs/raporlar/tum_metrikler_ozeti.csv` ve `auc_bootstrap_ga.csv` dosyalarındadır. Aralıkların genişliği (0,15 ile 0,45 puan arasında) 10 sağlamlı verinin belirsizliğini doğrudan gösterir: `E4`, `F17`, `E5` ve `K1` aralıkları büyük ölçüde örtüşür; bu yüzden sıralamaları kesin değildir. 

### Kesinlik–duyarlılık, kalibrasyon ve eşik

DEHB pozitifken ortalama kesinlik (AP) `K1`, `E4`, `E5`, `F17` için 0,98–0,99, `H1` için 0,83'tür. Sağlam pozitifken (şans düzeyi 0,20) `K1` ve `E4` 0,79, `E5` 0,75, `H13` 0,71, `F17` 0,67, `H1` 0,43'tür; yani `E4` sağlam sınıfı bulmada saati görmeyen `K1` ile aynı AP'dedir, ancak bu 10 sağlam görüntüye dayanır. Kalibrasyon hatası (ECE) `E4` için 0,077, `F17` 0,087, `E5` 0,130, `K1` 0,151'dir; skorlar kalibre olasılık olarak değil, sıralama ve risk bandı için kullanılmalıdır.

Karar eşiği etkisi: `E4` için 0,5 eşiği F1 makro eğrisinin tepesine yakındır (0,79); eşik yükseldikçe özgüllük artar, duyarlılık düşer ve ikisi yaklaşık 0,65–0,70 eşiğinde kesişir (her ikisi 0,77–0,80). `E5` benzer ama özgüllüğü daha yavaş artar. Eşik seçimi klinik bir karardır ve bağımsız veriyle doğrulanmalıdır.


## 3.4 Aşırı öğrenme (overfitting) engelleme ve 6 yönlü doğrulama denetimi

49 görüntülük bir veri setinde yüksek çapraz doğrulama skorlarının boru hattı sızıntısından, eğitim katını ezberlemekten veya bölme tohumuna (`splits_v1`) aşırı uyumdan kaynaklanmadığını doğrulamak için altı bağımsız denetim yürütülmüştür (`scripts/anti_overfit_audit.py`):

1. **Genelleme açığı**: İlk temel kollar eğitimi ezberler (`H1` train 0,995, OOF 0,653, açık +0,342; `F1` +0,335). Düşük kapasiteli `F28`, `F17` ve `F29` açığı +0,10 düzeyine indirir.
2. **Etiket permütasyonu:** Etiketler artırma, ölçekleme, iç-CV ve eşik seçiminden önce karıştırıldığında `F17`, `F28`, `F29`, `F30`, `H14` için null AUC 0,471–0,501 çıkmıştır; boru hattında etiket sızıntısı belirtisi yoktur. Test, oturum gibi etiketle birlikte değişen kısayolları yakalayamaz ve `E4`, `E5` için ayrıca koşulmamıştır.
3. **Çift dışarıda bırakma (LPOCV):** Test çiftinin kopyalarıyla birlikte eğitimden çıkarılması `F17` için 0,910, `H13` 0,875, `F29` 0,813 sıralama başarısı vermiştir.
4. **Taze tohumlar ve seçim iyimserliği:** Hiç kullanılmamış üç bölme tohumunda `F17` 0,885 ± 0,042, `E5` 0,873 ± 0,031, `E4` 0,862 ± 0,044 AUC almıştır; aynı 49 görüntüden üretildikleri için bağımsız test yerine geçmez. Her dış katta en iyi adayı seçen iç içe seçici 0,788 ± 0,092 verir; `F17` ile farkı (+0,113) seçim iyimserliğinin büyüklüğüdür. `E4` ve `E5` üyeleri sonuçlar görüldükten sonra seçildiği için 0,89–0,91 iyimser okunmalıdır.
5. **Oturumlar arası genelleme:** `K1`, 09.03.2022 sağlamlarıyla eğitilip 03.01.2022 sağlamlarında sınandığında özgüllük 0/5'e düşer; çekim gününü sınıf yerine koymaktadır. Saat kollarında da zayıftır (`H13` iki yönde 0/5, `F17` 0/5 ve 2/5); `F28`, `F29`, `F30` görece dirençlidir ({{F:oturum}}). Yalnız 03.01.2022 oturumunda (44 görüntü) `F17` 0,872, `E4` 0,855, `E5` 0,833, `K1` 0,931 AUC verir.
6. **Yakın kopya taraması:** 1176 görüntü çiftinin tamamı `dHash` ve DenseNet121 kosinüs benzerliğiyle taranmış; en yüksek benzerlik 0,967 (`< 0,97`), kopya yoktur.

![{{F:oturum}}. Sol: Oturumlar arası sıfır-zaman-örtüşmeli sağlam özgüllüğü. Sağ: Değişmez splits_v1 bölmesi ile hiç görülmemiş 3 taze bölme tohumundaki ROC-AUC kararlılığı.](fig/fig_oturumlar_arasi_ve_taze_tohum.png)

## 3.5 Kamera pertürbasyon stres testi ve üretim modeli (`E5`) seçimi

Mobil uygulamada kullanıcılar fotoğrafları farklı oda ışığında, hafif el titremesiyle veya mesajlaşma/tarayıcı sıkıştırmasıyla gönderecektir. Bu gerçek dünya koşullarını sınamak için 10 dengeli görüntü üzerinde 5 farklı yapay kamera bozulması altında en yüksek CV skorlu `E4` (`A4/A5` tabanlı) ile kamera dayanıklı `E5` (`H13|F17|F25|F26`, `P4` zemin beyazlatma ve `A6` artırmalı) karşılaştırılmıştır ({{T:kamera}} ve {{F:kamera}}).

**{{T:kamera}}.** Yapay kamera bozulmaları altında E4 ve E5 karşılaştırması.

| Kamera Pertürbasyonu | Benzetilen Mobil Koşul | `E4` Ort. Δp | `E4` Maks. Δp | `E4` Etiket Dönmesi | `E5` Ort. Δp | `E5` Maks. Δp | `E5` Etiket Dönmesi |
|---|---|---|---|---|---|---|---|
| `dark_0.55x` | Loş oda çekimi (parlaklık ×0,55) | 0,055 | 0,176 | 0/10 | **0,030** | **0,076** | **0/10** |
| `bright_1.35x` | Aşırı parlak / flaşlı çekim (×1,35) | 0,041 | 0,124 | 0/10 | **0,022** | **0,068** | **0/10** |
| `blur_s2` | Hafif odak kaybı (`Gauss σ = 2`) | 0,044 | 0,120 | 0/10 | **0,028** | **0,056** | **0/10** |
| `rot_8deg` | Telefonu +8° eğik tutma | **0,056** | **0,252** | 0/10 | 0,063 | 0,288 | **0/10** |
| `jpeg_q25` | Ağır JPEG sıkıştırması (`Kalite = 25`) | 0,155 | 0,652 | **2/10 (Hata)** | **0,034** | **0,179** | **0/10** |

`E4` modeli ağır JPEG sıkıştırmasında `0,652`'ye varan olasılık sapması gösterip 10 görüntünün 2'sinde sınıf kararını değiştirirken, `E5` ortalama sapmayı yaklaşık 4,5 kat azaltmış (`0,034`) ve beş senaryoda etiket dönmesi göstermemiştir (`0/10`). Sunucu üretim paketi olarak bu kararlılık nedeniyle `E5` seçilmiştir. Seçimin sınırları açıktır: test yalnızca 10 görüntü ve yapay bozulmalarla yapılmıştır, dışa aktarılan paket bu görüntülerle de eğitilmiştir, mobil istemci fotoğrafı `Q = 25` değil `0,85` kalitesinde göndermektedir ve `E5` çapraz doğrulama skorlarında `E4` ile `F17`'nin biraz gerisindedir. `E5` bu nedenle "en iyi olduğu kanıtlanmış model" değil, prototip için tercih edilen modeldir; önceden belirlenen ana kollar `H1`, `F1` ve `Y2` değişmemiştir.

![{{F:kamera}}. Kamera pertürbasyon stres testi: E4 ve E5 topluluklarının 5 farklı çekim bozulması altındaki olasılık sapması ve etiket dönme sayıları.](fig/fig_kamera_dayaniklilik_e4_vs_e5.png)

## 3.6 Performans ve yük testi

Mobil istemciden gelen bir isteğin sunucuda ne kadar sürdüğünü ve eşzamanlı isteklerde davranışı ölçmek için `scripts/load_test_api.py` yazılmıştır. Test, yerel FastAPI sunucusuna (`E5` modeli, 2 CPU iş parçacığı, GPU yok) sentetik bir sayfayı (78 KB JPEG) `/api/v1/analyze` ucuna göndererek yapılır; gerçek veri fotoğrafı kullanılmaz. Önce ısınma isteği atılır, ardından 30 ardışık istek ve 1, 2, 4, 8 eşzamanlı istemciyle istemci başına 8 istek gönderilir. Yanıt kırpılmış saat görüntüsünü de (`return_images`) içerir.

**{{T:yuk}}.** API yanıt süreleri ve eşzamanlı yük sonuçları (yerel geliştirme bilgisayarı, CPU).

| Senaryo | İstek | Medyan (p50) | p95 | Verim (istek/sn) | Hata |
|---|---|---|---|---|---|
| Ardışık, tek istemci | 30 | 878 ms | 955 ms | 1,1 | 0 |
| 1 eşzamanlı istemci | 8 | 788 ms | 796 ms | 1,27 | 0 |
| 2 eşzamanlı istemci | 16 | 1647 ms | 1911 ms | 1,15 | 0 |
| 4 eşzamanlı istemci | 32 | 3538 ms | 3815 ms | 1,13 | 0 |
| 8 eşzamanlı istemci | 64 | 6871 ms | 7174 ms | 1,17 | 0 |

Sonuçlar şöyle yorumlanır. (i) Tek istemcide yanıt süresi 787–1008 ms aralığındadır; mobil istemcinin hedefi olan 1,5 sn'nin altındadır. (ii) Sunucu bellek sınırı (1 GB) nedeniyle aynı anda yalnızca bir çıkarım yürüttüğü için verim istemci sayısından bağımsız yaklaşık 1,1–1,3 istek/sn'de sabit kalır ve gecikme istemci sayısıyla doğrusal artar (8 istemcide medyan 6,9 sn). Hiçbir istek hata vermemiş, kuyruğa alınmıştır. (iii) Bu mimari klinik veya sınıf içi tek tük kullanıma yeterlidir, ancak birkaç yüz eşzamanlı kullanıcı için uygun değildir; ölçeklemek için çok işçili sunucu ya da kuyruk gerekir. (iv) Ölçüm, başka işlemlerle paylaşılan bir geliştirme bilgisayarında alınmıştır: aynı test ilk koşuda başka işlemlerin yoğunluğunda medyanı 1412 ms ve en kötü isteği 12,4 sn çıkarmıştır. Bu, canlı sunucuda CPU paylaşımının gecikmeyi belirgin etkileyeceğini gösterir. Bölüm 2.5'teki 731,5 ms ve sunucuda ölçülen 0,95 sn değerleriyle tutarlı büyüklüktedir.

## 3.7 Kullanım senaryosu ve hata durumu testleri

Sistemin geçersiz ve bozuk girdilerde güvenli davrandığını göstermek için API'ye dokuz senaryo gönderilmiştir. Hiçbirinde sunucu çökmemiş, geçersiz görüntülerde skor üretilmemiştir.

**{{T:senaryo}}.** API senaryo testleri ve gözlenen davranış.

| Senaryo | HTTP | Sonuç | Gerekçe / mesaj |
|---|---|---|---|
| Geçerli sentetik sayfa | 200 | `ok`, p = 0,110, band `dusuk` | Skor üretildi (sentetik; klinik anlam taşımaz) |
| JSON (base64) gövdesi | 200 | `ok`, p = 0,110 | Multipart ile aynı skor |
| Boş beyaz sayfa | 200 | `analiz_edilemedi` | `saat_bulunamadi` |
| Karanlık görüntü | 200 | `analiz_edilemedi` | `cok_koyu` |
| Aşırı odak kaybı (σ = 18) | 200 | `analiz_edilemedi` | `saat_bulunamadi` |
| Görüntü olmayan dosya | 400 | Reddedildi | "Geçersiz görüntü dosyası" |
| Boş dosya | 400 | Reddedildi | "Boş görüntü verisi" |
| 12 MB üstü dosya | 413 | Reddedildi | "Görüntü çok büyük (en fazla 12 MB ve 40 megapiksel)" |
| Geçersiz kutu parametresi (`box=2,0.5,0.2,0.2`) | 400 | Reddedildi | "box değerleri 0–1 arasında 4 sayı olmalıdır" |

Aşırı bulanık görüntünün gerekçesi `cok_bulanik` yerine `saat_bulunamadi` çıkmıştır: bulanık sayfada saat bulucu çizimi bulamadığı için görüntü, kırpma kalite kapısına varmadan elenmiştir. İki ret de aynı sonucu (skor yok) üretir. Gerçek kullanımda dar kenarlı ve hafif bulanık bir çizim `cok_bulanik` ile ayrışabilir; bu ayrım gerçek fotoğraflarla ayrıca sınanmamıştır.

**Kullanıcı testi hakkında açıklama:** Bu çalışmada uzmanlarla (çocuk psikiyatristi, psikolog) arayüz kullanılabilirlik testi yapılmamıştır; ders kapsamında ve sınırlı sürede yalnızca geliştirici testi yürütülmüştür. Bu nedenle arayüzün kullanılabilirliğine dair bir iddia yoktur; uzman testi gelecek çalışma olarak Bölüm 6.1'deki sınırlılıklar tablosuna eklenmiştir.

## 3.8 Ablasyon çalışmaları

**Saat bölgesi kaynağı.** Aynı kollar elle çizilmiş kör kutularla (`R0`) ve klasik otomatik bulucuyla (`R1`) eğitilip sınanmıştır. Üretimde `R1` kullanıldığı için bu karşılaştırma önemlidir. El yapımı öznitelikli kollarda (`H1`–`H5`, `H13`) otomatik kutu ROC-AUC'yi 0,01–0,09 düşürür; en iyi saat modellerinden `F25` ve `F26` için düşüş 0,11–0,12'dir. Donmuş CNN öznitelikli temel kollarda (`F1`, `F2`, `F3`) ise otomatik kutu AUC'yi 0,10–0,26 artırır. Bu artış beklenmedik olduğundan dikkatle okunmalıdır: otomatik kutu elle kutudan farklı miktarda sayfa zemini ve komşu mürekkep içerebilir, bu da kısayol sinyalini artırıyor olabilir. Bu bir hipotezdir; ayrıca sınanmamıştır. Pratik sonuç: canlı sunucudaki `R1` ile `R0` ile ölçülmüş CV skorları arasında kaçınılmaz bir uyumsuzluk vardır ve gerçek cihaz başarımı CV skorundan düşük olabilir.

**Oturum duyarlılığı.** Yalnızca 03.01.2022 oturumundaki 44 görüntüde (39 DEHB, 5 sağlam) skorlar tüm veriye göre düşer: `F1` 0,626 → 0,425, `F5` 0,793 → 0,682, `H4` 0,708 → 0,534, `K1` 0,945 → 0,913. Bu tablo 10 tekrarın ortalama AUC değeridir; Bölüm 3.4'te verilen toplu (OOF) tek-oturum değerleriyle küçük farklar gösterebilir. Saati görmeyen `K1`'in bile düşmesi, 09.03.2022 sağlamlarının varlığının skorları şişirdiğini gösterir; saat kollarında düşüş çoğunlukla `K1`'inkinden büyüktür (`F1` −0,20, `H4` −0,17, `F5` −0,11; yalnız `H1` −0,04).

## 3.9 Hata analizi

Hangi görüntülerin yanlış sınıflandığı, çekim oturumuyla birlikte incelenmiştir ({{T:hata}}). Görüntü kimlikleri çocuğu tanıtmaz; çekim tarih ve saatinden oluşur.

**{{T:hata}}.** Kollara göre yanlış sınıflanan görüntü sayıları (49 görüntü, eşik 0,5).

<!-- INCLUDE ek_hata_analizi.md -->

Üç gözlem öne çıkar. (i) `E4`'ün üç yanlış alarmının üçü de DEHB'lerle aynı gün çekilen 03.01.2022 sağlamlarındandır; 09.03.2022 sağlamlarının hepsi doğru sınıflanmıştır. `E5`'te dört yanlış alarmdan üçü yine aynı günden gelir. Bu, modellerin saatten çok oturumu da kullanıyor olabileceği uyarısını destekler (Bölüm 3.4). (ii) `K1`'in yalnızca iki hatası vardır; bu, kısayolun gücünü gösterir. (iii) `F17`, `E4` ve `E5`'in üçünün birden yanlış sınıfladığı görüntü sayısı üçtür (1 sağlam, 2 DEHB); kalan hatalar kollar arasında değişir. Yanlış sınıflanan görüntülerin içeriği (çizimin ne gibi biçimsel özellikler taşıdığı) veri koruma kuralı gereği ajan tarafından görsel olarak incelenmemiştir; böyle bir inceleme klinik uzmanla birlikte yapılmalıdır.

# 4. Karşılaşılan Problemler ve Uygulanan Mühendislik Çözümleri

Proje süresince karşılaşılan teknik ve veri kaynaklı zorluklar ile bunlara geliştirilen mühendislik çözümleri {{T:problem}}'te özetlenmiştir.

**{{T:problem}}.** Karşılaşılan problemler ve uygulanan çözümler.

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

- **Yazılım yaşam döngüsü ve kalite standartları:** Proje geliştirme süreci **ISO/IEC/IEEE 12207** yazılım yaşam döngüsü süreçlerine (gereksinim → karar belgesi → modüler uygulama → otomatik doğrulama → sürümleme), ürün kalitesi ise **ISO/IEC 25010** işlevsel uygunluk, güvenilirlik (kalite reddi kapıları) ve taşınabilirlik (CPU Docker + PWA) ilkeleri gözetilerek yürütülmüştür (resmî uygunluk değerlendirmesi yapılmamıştır). Yazılım testlerinde **ISO/IEC/IEEE 29119** birim ve entegrasyon testi ilkeleri izlenerek 142 otomatik test yazılmıştır.
- **Kişisel verilerin korunması ve gizlilik (KVKK / GDPR):** Ham veri seti yalnızca yerel geliştirme ortamında işlenmiş, hiçbir bulut servisine veya harici API'ye gönderilmemiştir. Raporda gerçek çocuk çizimi görsellerine yer verilmemiş, yalnızca sentetik test sayfaları ve toplu istatistiksel grafikler kullanılmıştır. Canlı FastAPI sunucusu ve Mobil PWA, gönderilen fotoğrafları diske kaydetmeden uçucu bellekte işleyip siler.
- **Tıbbi yazılım sınırı ve raporlama şeffaflığı:** Sistem **IEC 62304** kapsamında onaylı bir tıbbi tanı cihazı değildir ve tanı koymaz; her API yanıtında ve her ekranın en üstünde "uzman değerlendirmesini destekleyen karar destek aracı" uyarısı sabit olarak gösterilir. Makine öğrenmesi değerlendirmesinde **TRIPOD+AI** kılavuzunun küçük örneklem doğrulama, kalibrasyon (`Brier`, `ECE`), belirsizlik (`%95 GA`, Wilson) ve kısayol/sızıntı raporlamasına ilişkin maddeleri dikkate alınmıştır.
- **Değişiklik yönetimi ve izlenebilirlik:** Birinci rapordaki salt görüntü işleme kapsamının makine öğrenmesi sınıflandırması, aşırı öğrenme denetimi ve mobil-sunucu mimarisini kapsayacak şekilde genişletilmesi `docs/literatur/yontem_kararlari.md` karar kaydında sürüm numarasıyla (`v1 → v5`) kayıt altına alınmıştır. Önceden belirlenen ana karşılaştırma kolları (`H1`, `F1`, `Y2`) geriye dönük değiştirilmemiş; tüm yeni iyileştirmeler ayrı deney kimlikleriyle (`H13–H15`, `F17–F33`, `E4–E7`) kataloğa eklenmiştir. Projenin başlangıcından final sunumuna kadar gerçekleşen iş takvimi {{F:gantt}}'de gösterilmiştir.

![{{F:gantt}}. Projenin başlangıcından sonuçlandırma aşamasına kadar gerçekleşen çalışma takvimi.](fig/gantt_v2.png)

# 6. Sonuç, Hedeflerin Gerçekleşme Oranı ve Gelecek Önerileri

Proje başlangıcında ve yöntem karar belgesinde tanımlanan tüm mühendislik ve araştırma hedeflerinin gerçekleşme durumu {{T:hedef}}'da sunulmuştur.

**{{T:hedef}}.** Proje hedeflerinin gerçekleşme oranı.

| Proje Hedefi | Başarı Ölçütü | Gerçekleşen Çıktı | Oran |
|---|---|---|---|
| Saat bölgesinin sayfadaki yazılardan otomatik ayrılması | Kör kutulara karşı ortalama `IoU ≥ 0,75` | `R1` klasik bulucu `49/49` tespit, ortalama **`IoU = 0,853`** (`%93,9` başarı) | %100 |
| Klinik açıdan anlamlı geometrik ve derin öznitelik boru hattı | Kapanmamış çemberlerde bile hatasız çıkarım | Konveks zarf onarımıyla `49/49` geçerli çıkarım, 30 el yapımı + 6 CNN gövdesi | %100 |
| Danışman yöntemi dahil çoklu model ailesi karşılaştırması | Aynı `splits_v1` bölmesinde sızıntısız ölçüm | 71 deney tanımı ve duyarlılık koşuları; `E4` (`AUC 0,909`, `F1-Makro 0,790`), `E5` (`AUC 0,890`, `F1-Makro 0,779`) | %100 |
| Aşırı öğrenme ve veri sızıntısının bilimsel denetimi | Permütasyon `null ≈ 0,50`, düşük genelleme açığı | Açık `+0,342 → +0,097`; permütasyon `null = 0,471–0,501`; 3 yeni bölme tohumunda `E5 AUC = 0,873` | %100 |
| Kısayol (çekim koşulu) kontrol modellerini istatistiksel geçme | Hem `K1` hem `K2`'yi %95 GA sıfırı dışlayarak geçme | Karşılanmadı: `E4 − K2 = +0,110` (GA sıfırı içeriyor), bütün saat kolları `K1`'in altında | %0 *(Veri kısıtı)* |
| GPU'suz sunucu ve telefondan çalışan karar destek uygulaması | `< 1,5 sn` CPU yanıtı, ana ekrana kurulabilir mobil arayüz | Sunucuda **`0,95 sn`** yanıt (geliştirme bilgisayarında `731,5 ms`), yapay testte `0/10` etiket dönmesi, ~13 KB kurulabilir Mobil PWA ve 142 geçen test | %90 *(dış HTTPS erişimi bekliyor)* |

## 6.1 Sınırlılıklar

**{{T:sinirlar}}.** Sonuçların geçerlilik sınırları.

| Sınırlılık | Etkisi | Giderilmesi için gereken |
|---|---|---|
| Yalnızca 10 sağlam çizim | Özgüllük aralıkları çok geniş (Wilson %95 GA yaklaşık 0,40–0,89); tek bir görüntü özgüllüğü 0,10 oynatır | Daha fazla sağlam örnek |
| Sınıf ve çekim oturumu iç içe | Saati görmeyen `K1` en yüksek skoru alır; kısayol dışlanamaz | Aynı koşulda, aynı günde çekilmiş iki sınıf |
| Model seçimi sonuçlar görüldükten sonra | `E4` ve `E5` skorları iyimser | Bağımsız, hiç görülmemiş test kümesi |
| Kişi kimliği ve yaş bilgisi yok | Aynı çocuğun birden fazla çizimi varsayımı doğrulanamaz | Danışmandan veri tanımı |
| Mobil test yalnızca yapay bozulmalarla | Gerçek telefon kameralarında başarım bilinmiyor | Gerçek cihaz ve katılımcı testi |
| Kullanıcı (uzman) testi yapılmadı | Arayüzün kullanılabilirliği uzmanlarla ölçülmedi | Klinisyenlerle kullanılabilirlik çalışması |

## 6.2 Genel değerlendirme ve gelecek öneriler

 Bu çalışmada 49 telefon fotoğrafından oluşan küçük ve dengesiz bir veri setinde saat bulma (`R1`), ön işleme, veri artırma, düşük kapasiteli sınıflandırma ve eşik kalibrasyonu adımlarıyla çapraz doğrulama skorları belirgin biçimde yükseltilmiş (`AUC = 0,890–0,909`, `F1-Makro = 0,779–0,790`) ve çalışan bir sunucu-mobil prototipi kurulmuştur. Bununla birlikte saati görmeyen `K1` kontrolü hâlâ daha yüksek skor aldığı, oturumlar arası özgüllük zayıf kaldığı ve modeller sonuçlar görülerek seçildiği için bu skorlar DEHB'nin saat çiziminden ayırt edilebildiğini göstermez; model çıktıları tanı kanıtı olarak yorumlanamaz. Çalışmanın bir sonraki aşamasında:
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
