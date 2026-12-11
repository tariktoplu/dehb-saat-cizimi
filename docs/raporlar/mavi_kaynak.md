# GİRİŞ

Bu çalışmada, çocukların kâğıt üzerine çizdiği saat çizimlerinin telefon fotoğraflarından Dikkat Eksikliği ve Hiperaktivite Bozukluğu (DEHB) olan ve sağlam çocuk çizimlerini ayırt etmeye çalışan, uzman değerlendirmesini destekleyen bir karar destek prototipi geliştirilmiştir. Sistem tanı koymaz; yalnızca bir risk skoru ve "düşük / belirsiz / yüksek" bandı üretir ve görüntü geçersizse skor yerine "analiz edilemedi" yanıtı verir.

Bu bölümde çalışmanın konusu ve amacı, anlaşılması için gereken ön bilgiler, aynı konuda yapılmış çalışmalar, kullanılan yöntemler ve seçilme nedenleri ile raporun düzeni anlatılmıştır.

## Çalışmanın konusu ve amacı

Saat Çizimi Testi (Clock Drawing Test, CDT), kişiden boş bir sayfaya bir saat çizmesinin ve belirli bir zamanı göstermesinin istendiği, uygulaması kısa ve ucuz bir nöropsikolojik testtir. Test; planlama, görsel-uzamsal beceri, dikkat ve yürütücü işlevler hakkında ipucu verir. Çocuklarda DEHB ile ilişkili farklılıkların saat çizimlerinde görülebildiği bildirilmiştir [2], [3]. Çizimlerin uzmanlarca elle puanlanması ise zaman alıcıdır ve değerlendiriciler arasında farklılık gösterebilir.

Projenin amacı, bu çizimlerin fotoğraflarından başlayarak uçtan uca çalışan, tekrarlanabilir ve sızıntıya karşı denetlenmiş bir görüntü işleme ve makine öğrenmesi hattı kurmak; ardından bu hattı telefondan kullanılabilen bir uygulamaya dönüştürmektir. Çalışmanın özgün yanı yalnızca yüksek bir doğruluk değeri bildirmek değil, 49 görüntülük küçük bir veri setinde sonuçların ne ölçüde saat çiziminden, ne ölçüde fotoğrafın çekilme koşullarından kaynaklandığını ölçmektir.

Projenin kapsamı şunlardır:

- Saat bölgesinin sayfadaki alakasız yazı ve hesaplamalardan ayrılması ve ön işlenmesi.
- El yapımı geometrik ve doku özniteliklerine, ön eğitimli evrişimli sinir ağı (CNN) özniteliklerine ve danışmanın YOLO tabanlı yöntemine dayalı modellerin aynı bölmelerde karşılaştırılması.
- Sınıf ile çekim koşulu arasındaki kısayolu ölçen kontrol modelleri ve sızıntı denetimleri.
- Seçilen modelin GPU gerektirmeyen bir sunucuda ve telefona kurulabilir bir web uygulaması (PWA) olarak yayımlanması.

## Ön bilgiler

**Veri.** Veri seti, danışman tarafından sağlanan 49 telefon fotoğrafından oluşur: 39 DEHB ve 10 sağlam çocuk çizimi. Fotoğrafların tamamı 3120×4160 piksel JPEG biçimindedir. Kişi kimliği, yaş ve cinsiyet bilgisi yoktur; görüntü başına bir çocuk bulunduğu varsayılmıştır. DEHB çizimlerinin hepsi 03.01.2022 oturumunda çekilmiştir; sağlamların beşi aynı oturumda, beşi 09.03.2022'de çekilmiştir. Dolayısıyla sınıf ile çekim oturumu ve parlaklık iç içe geçmiştir ve bu durum kısayol öğrenme riskini doğurur.

**Kısayol öğrenme.** Bir model, asıl ilgilendiğimiz işaret yerine etiketle tesadüfen ilişkili başka bir işareti (arka plan, aydınlatma, kâğıt dokusu) kullanarak yüksek başarım gösterebilir [7], [8]. Küçük örneklemde çapraz doğrulama sonuçlarının hata payı da büyüktür [5], [9]. Bu nedenle bu çalışmada saati hiç görmeyen ve saati maskeleyen kontrol modelleri de eğitilmiş ve sonuçlar bunlarla karşılaştırılmıştır.

**Değerlendirme ölçütleri.** Sınıflar dengesiz olduğundan (%79,6 DEHB) yalnızca doğruluk anlamlı değildir; herkese "DEHB" diyen model %79,6 doğruluk ve 0,886 F1 değeri alır. Bu nedenle birincil ölçütler ROC-AUC, dengeli doğruluk ve Matthews korelasyon katsayısıdır (MCC); duyarlılık, özgüllük, kesinlik, F1, PR-AUC ve Brier skoru ikincil ölçütlerdir.

## İlgili çalışmalar

Çocuklarda saat çizimi ile DEHB ilişkisi klinik çalışmalarda incelenmiştir: Kibby ve ark. DEHB'li çocuklarda saat çiziminin farklılaştığını bildirmiş [3], Ghanizadeh ve ark. saat çizimi testi başarımını DEHB'li çocuklarda ayrıca değerlendirmiştir [2]. Bu çalışmalar uzman puanlamasına dayanır ve otomatik görüntü analizi içermez.

Otomatik analiz yönünde en olgun çalışmalar komşu alanda, yetişkinlerde demans taramasında yapılmıştır: Amini ve ark. CDT görüntülerinden yapay zekâ destekli demans saptama yöntemi önermiş [10]; Hu ve ark. ve Bone ve ark. görü dönüştürücü (Vision Transformer) modellerinin CDT puanlarını uzman puanlayıcılar kadar doğru üretebildiğini veya ölçeklenebilir tarama sağlayabildiğini bildirmiştir [4], [11]. Bu sonuçlar DEHB için doğrudan bir beklenti oluşturmaz; bu raporda komşu alan sonuçları "doğrudan" DEHB sonuçlarından ayrı tutulmuştur.

DEHB'ye doğrudan yakın olan çalışma, danışman grubunun el yazısı ve görüntü işleme ile DEHB saptama yaklaşımıdır [1]; bu proje, o çalışmanın YOLO tabanlı yöntemini deneylere birebir ve güvenli ayarlarla dahil etmiştir. Çocukların çizimlerinde disgrafi tanısı için CNN öznitelik ve sınıflandırıcı birleştirmesi [13] ve çocuk çizimi şekillerinin CNN mimarileriyle sınıflandırılması [14] de yöntem seçiminde dikkate alınmıştır. Belge görüntüsü ikilileştirme için Sauvola yöntemi [6] ve el yazısı/çizimde veri artırma için geometrik bozulmalar [12] ön işleme ve artırma kararlarına dayanak olmuştur.

Genel değerlendirme: Literatürdeki yüksek başarımlar çoğunlukla çok daha büyük veri setlerine veya komşu alanlara aittir. 49 görüntülük bir DEHB veri setinde doğrulama protokolü kritik önemdedir; makine öğrenmesi tahmin modellerinin raporlanması için önerilen TRIPOD+AI yönergesi [15] bu çalışmada raporlama çerçevesi olarak benimsenmiştir.

## Kullanılan yöntemler ve seçilme nedenleri

Tek bir yöntem seçilmemiş, yöntemler aynı bölmeler üzerinde karşılaştırılmıştır (Bölüm 2). Bunun nedeni, küçük veride hangi yaklaşımın genelleştiğinin önceden bilinememesi ve karşılaştırmanın yalnızca aynı sızıntısız bölmelerde adil olmasıdır.

- **Saat bölgesi:** Etikete kör elle çizilmiş kutu (`R0`, varsayılan), klasik otomatik bulucu (`R1`) ve YOLO11s dedektörü (`R2`). Nedeni, model yalnızca saate bakmalı, sayfadaki yazı ve hesaplamalara bakmamalıdır.
- **Ön işleme:** Gri, aydınlatma düzeltme + CLAHE, Sauvola ikili (`P2`), kenar kanallı ve zemin beyazlatmalı (`P4`) sürümler. Nedeni, aydınlatma kısayolunu bastırmak.
- **Model aileleri:** El yapımı öznitelik + klasik sınıflandırıcı (H), donmuş ön eğitimli CNN + klasik sınıflandırıcı (F), ince ayar (T), danışmanın YOLO11 yöntemi (Y) ve topluluklar (E). Ön eğitimli ağırlıklar (ImageNet, COCO) danışman onayıyla serbesttir; harici veri seti eğitimde kullanılmamıştır.
- **Doğrulama:** Tekrarlı tabakalı 5-kat × 10 tekrar çapraz doğrulama, iç döngüde eşik seçimi, bootstrap güven aralıkları ve permütasyon testi.
- **Dağıtım:** GPU gerektirmeyen FastAPI sunucusu ve telefona kurulabilen PWA. Nedeni, uygulama mağazası gerektirmeden her telefondan erişim.

## Raporun düzeni

İkinci bölümde veri seti, saat bölgesi bulma, ön işleme, artırma, modeller ve doğrulama protokolü anlatılmıştır. Üçüncü bölümde sistem mimarisi, sunucu, mobil uygulama ve dağıtım verilmiştir. Dördüncü bölümde deneysel sonuçlar, F1 ve karışıklık matrisleri, kontroller, aşırı öğrenme denetimleri, kamera dayanıklılığı, performans, ablasyon ve hata analizi sunulmuştur. Beşinci bölüm karşılaşılan problemleri ve çözümlerini, altıncı bölüm mühendislik standartlarını, yedinci bölüm değişiklik yönetimini, sekizinci bölüm ticarileşme planını özetler. Dokuzuncu bölümde sonuçlar, hedeflere ulaşma durumu, sınırlılıklar ve öneriler yer almaktadır.

# VERİ SETİ VE YÖNTEM

Bu bölümün ilk paragrafı bölümü özetler: veri seti ve doğrulama kuralları tanıtılmış, ardından saat bölgesinin bulunması, ön işleme, öznitelik ve artırma, model kolları ve eşik kalibrasyonu anlatılmıştır. Bütün bileşenler tek bir karar kaydına (`yontem_kararlari.md`) dayanır ve aynı bölmeler üzerinde değerlendirilir.

## Doğrulama protokolü ve ölçütler

Sabit bir test kümesi ayrılmamıştır; 49 görüntü içinde bu, güvenilmez bir tahmin üretirdi. Bunun yerine dış döngüde tekrarlı tabakalı 5-kat × 10 tekrar çapraz doğrulama kullanılmıştır (tohum 42; her test katında 2 sağlam görüntü). Bölme manifestosu bir kez üretilmiş ve değiştirilmemiştir; bütün kollar aynı bölmeleri kullanır. Derin kollar (ince ayar ve YOLO) ilk 3 tekrarda koşturulmuştur.

Hiperparametre seçimi dış eğitim kısmı içinde tabakalı iç 4-katta yapılır; erken durdurma için dış eğitimden ayrılan %20 kullanılır. Doldurma, ölçekleme, PCA, sınıf ağırlığı, eşik, artırma ve SMOTE gibi öğrenilen her adım yalnızca ilgili katın eğitim kısmından öğrenilir; test görüntüleri her zaman orijinal kalır. Aynı çizimin kopyası bulunsaydı gruplu bölmeye geçilecekti.

Belirsizlik, tabakalı bootstrap ile %95 güven aralığı (özgüllük için Wilson), şanstan fark permütasyon testi ve kollar arası eşli bootstrap ΔAUC ile ölçülür. Bir kolun "saatten ayırt ediyor" sayılabilmesi için saati görmeyen kontrol (`K1`) ve saat maskeli sayfa (`K2`) kontrollerini eşli bootstrap ile geçmesi gerekir. Sayılar yalnızca `runs/` altındaki tahmin dosyalarından üretilmiş, elle kopyalanmamıştır; "analiz edilemedi" tahminleri sayılmış, sessizce düşürülmemiştir.

## Saat bölgesi bulma ve ön işleme hattı

Veri setindeki sayfalarda saat çiziminin yanında çocukların isimleri, tarih notları veya aritmetik işlemleri yer almaktadır. Modelin bu saat dışı ipuçlarına bakmasını engellemek için üç saat bölgesi (ROI) yöntemi uygulanmıştır:

- **Etikete kör elle kutu (`R0`, varsayılan değerlendirme kutusu):** 49 fotoğraf rastgele sırayla ve sınıf etiketi gizlenerek (`0001.jpg`–`0049.jpg`) dışa aktarıldı; yalnızca saatin dış sınırını saran kutular çizildi.
- **İyileştirilmiş klasik görüntü işleme bulucusu (`R1`, canlı sunucu varsayılanı):** Üçüncü ara raporda `0,83` IoU alan klasik bulucu, bu dönemde sayfa kenarına temas eden masa gölgelerini temizleyen kenar maskelemesi, çok ölçekli morfolojik kapama ve bileşen dairesellik/halka skoru ile güçlendirildi. Güncelleme sonucunda 49 tam sayfa fotoğrafın **49'unda da saat başarıyla bulundu**, ortalama örtüşme **IoU = 0,853** ve `IoU ≥ 0,70` başarı oranı **%93,9** oldu.
- **YOLO11s saat dedektörü (`R2`):** Yalnızca dış eğitim katlarında tek sınıflı (`saat`) olarak eğitilen dedektör, dış test katlarında ortalama **IoU = 0,79** (%88 başarı) elde etti.

Bulunan saat kutusu %10 kenar payıyla kareye tamamlanarak kırpılır ve beş ön işleme seçeneğinden geçirilir: `P0` gri tonlama; `P1` morfolojik arka plan bölme ile aydınlatma düzeltmesi + CLAHE yerel kontrast artırma; `P2` parlaklık ve kağıt rengi bilgisini tamamen silen uyarlamalı Sauvola ikili eşiklemesi [6]; `P3` düzeltilmiş gri, CLAHE ve Canny kenar haritasından oluşan üç kanallı temsil; ve bu dönemde geliştirilen **`P4` zemin beyazlatma temsili** (bilateral kenar koruyucu filtre + kağıt zemini beyazlatma + ikili maske + Öklid mesafe dönüşümü üç kanalı). Ayrıca kırpılan bölgede mürekkep oranı `< 0,002` (`bos`), `> 0,50` veya ham parlaklık `< 40` (`cok_koyu`), kısa kenar `< 64 piksel` (`cok_kucuk`) ya da Laplacian keskinlik varyansı `< 8,0` (`cok_bulanik`) olduğunda sistem sınıflandırma yapmayı reddeder ve `"analiz edilemedi"` döndürür ({{F:akis}}).

![{{F:akis}}. Tek fotoğraf üzerinde çalışan karar destek analiz ve kalite reddi akışı.](fig/akis_v2.png)

Aynı akışın her adımının çıktısı {{F:onisleme}}'de görülmektedir. Gerçek çocuk çizimi yayımlanmadığı için panel, `tests/synthetic.py` ile üretilen sentetik bir saat ve gürültülü sayfa üzerinde, üretimdeki kodun kendisiyle hazırlanmıştır: sayfa, `R1` kutusu, kare kırpma ve `P0–P4` temsilleri.

![{{F:onisleme}}. Sentetik saat sayfası üzerinde saat bulma, kırpma ve P0–P4 ön işleme temsilleri (üretim kodu, sentetik veri).](fig/f_onisleme_paneli.png)

## Öznitelik mühendisliği ve veri artırma rejimleri

Klinik literatürde DEHB tanılı çocukların saat çizimlerinde dış çember kapanmama hataları, rakamların bir çeyreğe yığılması (mekansal planlama güçlüğü) ve akrep-yelkovan açısının hedef saatten sapması bildirilmektedir [2, 3]. Üçüncü ara rapordaki ilk geometrik çıkarıcıda, çocukların çemberi tam kapatmadığı 22 çizimde iç boşluk maskesi oluşmadığı için rakam bileşeni sayısı sıfır (`n_components = 0`) çıkıyordu. Bu dönemde **konveks zarf (convex hull) tabanlı iç-maske onarımı** ve uyarlamalı Hough doğru parçası eşikleri eklendi; böylece `n_components = 0` hatası **22/49'dan 0/49'a indirildi**, en az iki ibre tespit edilen saat sayısı **12/49'dan 30/49'a yükseldi** ve toplam **30 el yapımı öznitelik** (dış dairesellik, konveks katılık, ağırlık merkezi kayması, dört çeyrek mürekkep dengesizliği, açısal boşluk, yarıçap tutarlılığı, ibre açısı/uzunluk oranı, iskelet uç/dal yoğunluğu, LBP, GLCM, Gabor, HOG ve Hu momentleri) kararlı hale getirildi.

Veri artırma yalnızca her dış katın eğitim görüntülerine uygulanır; doğrulama ve dış test görüntüleri her zaman orijinaldir. Saat yönünü ve rakam dizilimini bozacağı için yatay/dikey çevirme ile 90°/180° döndürme bütün saat kollarında yasaklanmıştır. Altı artırma rejimi tanımlanmıştır:

Rejimler: `A0` yok; `A1` ±10° döndürme, ölçek 0,85–1,15, ±%10 kaydırma, ±5° eğme; `A2` A1 + parlaklık/kontrast, bulanıklık, gürültü, perspektif; `A3` A2 + çizgi kalınlığı ve elastik bozulma; `A4` yerel ızgara bükülmesi, gölge gradyanı, mikro silme; `A5` rastgele alt-dönüşüm politikası; `A6` A4/A5 + kamera bulanıklığı ve agresif JPEG sıkıştırma.

{{F:artirma}}'da A0–A6 rejimlerinin aynı sentetik saat üzerindeki örnek çıktıları verilmiştir. Çevirme ve 90°/180° döndürme hiçbir rejimde bulunmaz.

![{{F:artirma}}. A0–A6 veri artırma rejimlerinin aynı sentetik saat üzerindeki örnek çıktıları.](fig/f_artirma_paneli.png)

Azınlık sınıfındaki (sağlam, `n = 10`) örnek azlığını dengelemek için eğitim katında sağlam görüntülere DEHB görüntülerinden 4 kat fazla artırılmış kopya üretilir (sağlam başına 16, DEHB başına 4 kopya).

## Sınıflandırma kolları, eşik kalibrasyonu ve aşırı öğrenme karşıtı yöntemler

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

# SİSTEM TASARIMI VE UYGULAMA

Bu bölümde sistemin yazılım mimarisi, CPU üzerinde çalışan sunucu servisi, telefona kurulabilen mobil uygulama ve sunucuya dağıtım anlatılmıştır.

## Nihai sistem mimarisi ve yazılım yapısı

Geliştirilen yazılım, deneysel tekrarlanabilirlik ile gerçek zamanlı mobil/web karar destek sunumunu tek bir Python 3.12 paketi (`cdt`) altında birleştirmektedir. Bütün hiperparametre ızgaraları, ön işleme sabitleri, artırma aralıkları, karar eşikleri ve rastgelelik tohumu (`42`) `configs/*.yaml` dosyalarında tutulur; kaynak kod içinde sabitlenmiş sihirli sayı bulunmaz. Nihai sistem mimarisi {{F:mimari}}'de gösterilmiştir.

![{{F:mimari}}. Tamamlanmış uçtan uca karar destek sistemi ve deney mimarisi.](fig/mimari_v2.png)

Projenin modüler klasör yapısı ve her bileşenin sorumluluğu yukarıda özetlenmiştir. Deney kataloğundaki (`configs/experiments.yaml`) 71 deney tanımı ve duyarlılık koşuları (`@roi=R1`, `@session=20220103`, `@dengesizlik=smote`) `uv run cdt run <kimlik>` komutuyla çalıştırılır ve her koşu `runs/<tarih>_<kimlik>_splits_v1/` altına tahminlerini (`predictions.csv`), metriklerini (`metrics.json`) ve yapılandırma kopyasını (`config.snapshot.yaml`) yazar.

Kaynak kod `src/cdt/` altında şu modüllerde toplanır: `data`, `audit`, `splits` (veri ve bölmeler); `roi`, `annotate` (saat bulma ve kör etiketleme); `preprocess`, `augment` (P0–P4, A0–A6); `features_handcrafted`, `features_deep` (öznitelikler); `models_classic`, `models_finetune`, `yolo_arms`, `ensemble` (model kolları ve topluluklar); `metrics`, `evaluate` (ölçüm); `predict`, `api`, `mobile_ui` (çıkarım, REST servisi, mobil uygulama); ayrıca `app/main.py` (Streamlit), `deploy/` ve 142 test (`tests/`).

## Hafif CPU sunucu servisi ve kurulabilir mobil uygulama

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

## Sunucuya dağıtım ve erişim

Uygulama, CPU'da çalışan Docker görüntüsü olarak bir sanal özel sunucuya (VPS) yerleştirilmiştir ve `https://cdt.degel.dev/mobile` adresinden her ağdan erişilebilir. Kapsayıcı 1 GB bellek ve 1 CPU ile sınırlandırılmıştır. Ters vekil (reverse proxy) olarak sunucudaki mevcut Caddy kullanılmış, TLS sertifikası otomatik alınmıştır; yalnızca bu alan adı için bir blok eklenmiş, sunucudaki diğer hizmetlere dokunulmamıştır.

Analiz uç noktası bir erişim kodu ile korunur: istemci kodu `X-Access-Token` başlığıyla gönderir, sunucu zamanlamaya dayanıklı karşılaştırmayla (`hmac.compare_digest`) doğrular, eksik veya hatalı kodda 401 döner. Mobil arayüz kodu ilk kullanımda sorar ve tarayıcıda saklar. Uygulama dosyalarının (manifest, hizmet işçisi, simgeler) kod gerektirmemesi kurulabilirlik için gereklidir. Bu kodun amacı kaba kuvvet denemeleri veya rastgele kullanımı sınırlamaktır; gerçek bir kimlik doğrulama sistemi değildir ve klinik kullanım için yetersizdir.

Telefonda Chrome'un "Uygulamayı yükle" önerisini göstermesi için HTTPS, bir web uygulama manifestosu, bir hizmet işçisi ve 192 ile 512 piksellik PNG simgeler gerekir; bunlar eklenmiş ve doğrulanmıştır. iPhone'da Safari "Paylaş → Ana Ekrana Ekle" ile kurulur. Fotoğraflar sunucuda diske yazılmaz.

# DENEYSEL SONUÇLAR VE DEĞERLENDİRME

Bu bölümün başında projenin sayısal özeti verilmiş, ardından yazılım doğrulaması, veri denetimi, model karşılaştırması, aşırı öğrenme denetimleri, kamera dayanıklılığı, performans, ablasyon ve hata analizi sunulmuştur.

## Projenin sayılarla özeti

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
| Şekil ve tablo | Tam metrikler Ek A'da ve `tum_metrikler_ozeti.csv` dosyasında |

**Dürüst özet:** Çalışan bir karar destek prototipi kurulmuş ve ölçüm hattı sızıntıya karşı sıkı denetlenmiştir. Buna karşılık 49 görüntülük veride sınıf ile çekim oturumu iç içe geçtiği için hiçbir saat modelinin "saatten ayırt ettiği" iddia edilemez. Bu sonuç bir başarısızlık değil, ölçüm hattının işe yaradığının kanıtıdır: kısayol tam da bu denetimlerle bulunmuştur.

## Yazılım doğrulama ve kalite kapısı testleri

Sistemin her modülü sentetik saat ve sayfa üreticileriyle desteklenen otomatik birim ve entegrasyon testleriyle doğrulanmıştır (`tests/`). Testler veri bütünlüğü, bölmelerde sızıntı olmaması, saat bulma, ön işleme, artırma kısıtları (çevirme yasağı), metrikler, model hatları ve API davranışını kapsar. Son koşuda **142 test geçmiş, başarısız test olmamıştır** (ağ/GPU gerektiren 6 `slow` testi hariç).

Buna ek olarak `models/final` (`E5`) paketi üzerinde yapılan uçtan uca kalite kapısı doğrulamasında: (i) veri setindeki 49 tam sayfa fotoğrafın tamamında (`user_box=None`, otomatik `R1` bulucu ile) sistem **`49/49` geçerli sonuç (`status = "ok"`)** döndürmüş; (ii) boş beyaz sayfada `saat_bulunamadi`, karanlık görüntüde `cok_koyu` ve aşırı odak kaybında (`GaussianBlur σ = 18`) `bos/cok_bulanik` gerekçeleriyle skor üretmeyi reddederek güvenli biçimde `"analiz edilemedi"` yanıtı vermiştir.

## Veri denetimi ve kısayol (shortcut learning) analizi

Veri denetiminde saptanan en kritik bulgu, sınıf etiketi ile fotoğraf çekim oturumu arasındaki karışıklıktır: 39 DEHB fotoğrafının tamamı `03.01.2022` sabah oturumunda çekilmişken, 10 sağlam fotoğrafın 5'i aynı gün öğleden sonra, 5'i ise iki ay sonra (`09.03.2022`) çekilmiştir. {{F:denetim}}'te görüldüğü üzere, saat çiziminin kendisine hiç bakmadan yalnızca tam sayfanın parlaklık standart sapması bile iki grubu büyük ölçüde ayırmaktadır (DEHB `57,5 ± 4,6` karşısında sağlam `68,6 ± 3,5`).

![{{F:denetim}}. Sınıflara göre tam sayfa ham fotoğraf istatistikleri (saat çizimi içeriğinden bağımsız arka plan dağılımı).](fig/denetim_v2.png)

Bu nedenle projede herhangi bir modelin başarısı tek başına değerlendirilmemiş; saati hiç görmeyen `K1` (tam sayfa parlaklık/renk/keskinlik istatistikleri) ve saatin beyaz kutuyla kapatıldığı `K2` (saat maskeli sayfa) kontrolleriyle eşli tabakalı bootstrap (`ΔAUC`) üzerinden karşılaştırılmıştır:

- **Saat dışı sayfa kontrolü (`K1` ve `K2`):** `K1` modeli `0,945`, saat bölgesi kapatılmış sayfa (`K2`) ise `0,740` ROC-AUC almıştır. İlk dönemdeki temel kollar `K2`'nin de gerisindedir (`H1 − K2 = −0,249`, `F1 − K2 = −0,179`). Yeni `E4` (`0,909`), `F17` (`0,906`) ve `E5` (`0,890`) modelleri `K2`'nin üzerine çıkmıştır; ancak farkların %95 güven aralıkları sıfırı içermektedir (`E4 − K2 = +0,110`, GA `−0,02 – +0,26`; `F17 − K2 = +0,095`, GA `−0,04 – +0,25`; `E5 − K2 = +0,092`, GA `−0,04 – +0,24`). Ayrıca nokta tahmini olarak hepsi `K1`'in altındadır (`E4 − K1 = −0,038`, `E5 − K1 = −0,056`). **Bu nedenle önceden belirlenen ölçüte göre hiçbir model için "saatten ayırt ediyor" denemez.**
- **Parlaklık ve renk bilgisinden arındırılmış girdi (`P2` Sauvola ikili modeller):** Görüntüyü yalnızca siyah mürekkep (`0`) ve beyaz zemin (`1`) piksellerine indirgeyerek bütün aydınlatma, renk tonu ve kağıt parlaklığı bilgisini silen **`H13`** (`AUC = 0,817`, `BA = 0,754`, `F1-Makro = 0,716`), **`H14`** (`AUC = 0,801`, `F1-Makro = 0,727`) ve **`F24`** (`Sauvola P2 + DenseNet121 + Shrinkage LDA`, `AUC = 0,797`, `BA = 0,729`, `F1-Makro = 0,707`) modellerinin ~`0,80–0,82` ROC-AUC elde etmesi, saat çiziminin geometrik yapısında ayırt edici bir sinyal bulunabileceğine işaret etmektedir. Ancak bu bir kanıt değildir: ikili görüntü de kalem ve çekim farklarının izini taşıyabilir, `H13` yalnızca `03.01.2022` oturumu içinde `0,662` ROC-AUC'ye düşmektedir ve `n = 10` sağlam örnekle güven aralıkları geniştir.

Kontrollere karşı farkın tamamı {{F:delta}}'da eşli bootstrap aralıklarıyla verilmiştir. İlk dönemin ana kolları (`H1`, `F1`, `Y2`) `K1`'in altında ve aralıkları sıfırın dışında kalmaktadır. Yeni kollar (`H13`, `F17`, `E4`, `E5`) `K1`'e yaklaşmış, `K2`'nin nokta tahmin olarak üzerine çıkmıştır; ancak hiçbirinin aralığı sıfırı dışlamamaktadır. 

![{{F:delta}}. Seçili modellerin saati görmeyen K1 ve saat maskeli K2 kontrollerine karşı ROC-AUC farkı ve eşli bootstrap %95 güven aralığı.](fig/f_delta_auc.png)

Her görüntünün tekrar-ortalamalı skorunu sınıf ve çekim oturumuna göre gösterir. `K1`'in neredeyse tek başına sayfa parlaklığıyla iki sınıfı ayırdığı, saat modellerinde ise 03.01.2022 oturumundaki sağlam çizimlerin  DEHB'lere karıştığı görülür; 09.03.2022 sağlamları  ise çoğunlukla kolayca ayrılır. Bu örüntü oturum etkisinin saat kollarında da tamamen silinmediğini düşündürür.

## Model ailelerinin karşılaştırması, F1 skorları ve karışıklık matrisleri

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

| Kol | DEHB kesinlik | DEHB duyarlılık | DEHB F1 | Sağlam kesinlik | Sağlam duyarlılık | Sağlam F1 | F1 makro |
|---|---|---|---|---|---|---|---|
| `K0` | 0.80 | 1.00 | 0.886 | — | 0.00 | 0.000 | 0.443 |
| `K1` | 0.97 | 0.97 | 0.974 | 0.90 | 0.90 | 0.900 | 0.937 |
| `K2` | 0.85 | 0.87 | 0.861 | 0.44 | 0.40 | 0.421 | 0.641 |
| `H1` | 0.82 | 0.95 | 0.881 | 0.50 | 0.20 | 0.286 | 0.583 |
| `H13` | 0.92 | 0.87 | 0.895 | 0.58 | 0.70 | 0.636 | 0.766 |
| `F1` | 0.81 | 0.87 | 0.840 | 0.29 | 0.20 | 0.235 | 0.537 |
| `F17` | 0.92 | 0.92 | 0.923 | 0.70 | 0.70 | 0.700 | 0.812 |
| `F29` | 0.91 | 0.74 | 0.817 | 0.41 | 0.70 | 0.519 | 0.668 |
| `Y2` | 0.81 | 1.00 | 0.897 | 1.00 | 0.10 | 0.182 | 0.539 |
| `E1` | 0.81 | 0.97 | 0.884 | 0.50 | 0.10 | 0.167 | 0.525 |
| `E4` | 0.93 | 0.95 | 0.937 | 0.78 | 0.70 | 0.737 | 0.837 |
| `E5` | 0.90 | 0.90 | 0.897 | 0.60 | 0.60 | 0.600 | 0.749 |
| `E6` | 0.91 | 0.74 | 0.817 | 0.41 | 0.70 | 0.519 | 0.668 |
| `E7` | 0.83 | 1.00 | 0.907 | 1.00 | 0.20 | 0.333 | 0.620 |

Bu tablodan üç sonuç çıkar. Birincisi, `E4` (sağlam F1 0,737) ve `F17` (0,700) sağlam sınıfı ilk dönem kollarından (`H1` 0,286, `F1` 0,235) çok daha iyi yakalar. İkincisi, `Y2` ve `E7` sağlam için kesinlik 1,00 gösterir ama duyarlılık 0,10–0,20'dir: yalnızca bir iki görüntüye "sağlam" derler ve çoğu sağlamı kaçırırlar. Üçüncüsü, `E5` DEHB tarafında `E4` kadar iyi değildir (F1 0,897 ve 0,937) ve sağlam F1'i 0,600'dür; üretim paketi olarak seçilme gerekçesi çapraz doğrulama skoru değil, kamera bozulmasına dayanıklılığıdır (Bölüm 4.6).

Bootstrap güven aralıkları ve 43 kolun tüm metrikleri `docs/raporlar/tum_metrikler_ozeti.csv` ve `auc_bootstrap_ga.csv` dosyalarındadır. Aralıkların genişliği (0,15 ile 0,45 puan arasında) 10 sağlamlı verinin belirsizliğini doğrudan gösterir: `E4`, `F17`, `E5` ve `K1` aralıkları büyük ölçüde örtüşür; bu yüzden sıralamaları kesin değildir. 

### Kesinlik–duyarlılık, kalibrasyon ve eşik

DEHB pozitifken ortalama kesinlik (AP) `K1`, `E4`, `E5`, `F17` için 0,98–0,99, `H1` için 0,83'tür. Sağlam pozitifken (şans düzeyi 0,20) `K1` ve `E4` 0,79, `E5` 0,75, `H13` 0,71, `F17` 0,67, `H1` 0,43'tür; yani `E4` sağlam sınıfı bulmada saati görmeyen `K1` ile aynı AP'dedir, ancak bu 10 sağlam görüntüye dayanır. Kalibrasyon hatası (ECE) `E4` için 0,077, `F17` 0,087, `E5` 0,130, `K1` 0,151'dir; skorlar kalibre olasılık olarak değil, sıralama ve risk bandı için kullanılmalıdır.

Karar eşiği etkisi: `E4` için 0,5 eşiği F1 makro eğrisinin tepesine yakındır (0,79); eşik yükseldikçe özgüllük artar, duyarlılık düşer ve ikisi yaklaşık 0,65–0,70 eşiğinde kesişir (her ikisi 0,77–0,80). `E5` benzer ama özgüllüğü daha yavaş artar. Eşik seçimi klinik bir karardır ve bağımsız veriyle doğrulanmalıdır.

## Aşırı öğrenme engelleme ve altı yönlü doğrulama denetimi

49 görüntülük bir veri setinde yüksek çapraz doğrulama skorlarının boru hattı sızıntısından, eğitim katını ezberlemekten veya bölme tohumuna (`splits_v1`) aşırı uyumdan kaynaklanmadığını doğrulamak için altı bağımsız denetim yürütülmüştür (`scripts/anti_overfit_audit.py`):

1. **Genelleme açığı**: İlk temel kollar eğitimi ezberler (`H1` train 0,995, OOF 0,653, açık +0,342; `F1` +0,335). Düşük kapasiteli `F28`, `F17` ve `F29` açığı +0,10 düzeyine indirir.
2. **Etiket permütasyonu:** Etiketler artırma, ölçekleme, iç-CV ve eşik seçiminden önce karıştırıldığında `F17`, `F28`, `F29`, `F30`, `H14` için null AUC 0,471–0,501 çıkmıştır; boru hattında etiket sızıntısı belirtisi yoktur. Test, oturum gibi etiketle birlikte değişen kısayolları yakalayamaz ve `E4`, `E5` için ayrıca koşulmamıştır.
3. **Çift dışarıda bırakma (LPOCV):** Test çiftinin kopyalarıyla birlikte eğitimden çıkarılması `F17` için 0,910, `H13` 0,875, `F29` 0,813 sıralama başarısı vermiştir.
4. **Taze tohumlar ve seçim iyimserliği:** Hiç kullanılmamış üç bölme tohumunda `F17` 0,885 ± 0,042, `E5` 0,873 ± 0,031, `E4` 0,862 ± 0,044 AUC almıştır; aynı 49 görüntüden üretildikleri için bağımsız test yerine geçmez. Her dış katta en iyi adayı seçen iç içe seçici 0,788 ± 0,092 verir; `F17` ile farkı (+0,113) seçim iyimserliğinin büyüklüğüdür. `E4` ve `E5` üyeleri sonuçlar görüldükten sonra seçildiği için 0,89–0,91 iyimser okunmalıdır.
5. **Oturumlar arası genelleme:** `K1`, 09.03.2022 sağlamlarıyla eğitilip 03.01.2022 sağlamlarında sınandığında özgüllük 0/5'e düşer; çekim gününü sınıf yerine koymaktadır. Saat kollarında da zayıftır (`H13` iki yönde 0/5, `F17` 0/5 ve 2/5); `F28`, `F29`, `F30` görece dirençlidir ({{F:oturum}}). Yalnız 03.01.2022 oturumunda (44 görüntü) `F17` 0,872, `E4` 0,855, `E5` 0,833, `K1` 0,931 AUC verir.
6. **Yakın kopya taraması:** 1176 görüntü çiftinin tamamı `dHash` ve DenseNet121 kosinüs benzerliğiyle taranmış; en yüksek benzerlik 0,967 (`< 0,97`), kopya yoktur.

![{{F:oturum}}. Sol: Oturumlar arası sıfır-zaman-örtüşmeli sağlam özgüllüğü. Sağ: Değişmez splits_v1 bölmesi ile hiç görülmemiş 3 taze bölme tohumundaki ROC-AUC kararlılığı.](fig/fig_oturumlar_arasi_ve_taze_tohum.png)

## Kamera bozulması stres testi ve üretim modeli seçimi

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

## Performans ve yük testi

Mobil istemciden gelen bir isteğin sunucuda ne kadar sürdüğünü ve eşzamanlı isteklerde davranışı ölçmek için `scripts/load_test_api.py` yazılmıştır. Test, yerel FastAPI sunucusuna (`E5` modeli, 2 CPU iş parçacığı, GPU yok) sentetik bir sayfayı (78 KB JPEG) `/api/v1/analyze` ucuna göndererek yapılır; gerçek veri fotoğrafı kullanılmaz. Önce ısınma isteği atılır, ardından 30 ardışık istek ve 1, 2, 4, 8 eşzamanlı istemciyle istemci başına 8 istek gönderilir. Yanıt kırpılmış saat görüntüsünü de (`return_images`) içerir.

**{{T:yuk}}.** API yanıt süreleri ve eşzamanlı yük sonuçları (yerel geliştirme bilgisayarı, CPU).

| Senaryo | İstek | Medyan (p50) | p95 | Verim (istek/sn) | Hata |
|---|---|---|---|---|---|
| Ardışık, tek istemci | 30 | 878 ms | 955 ms | 1,1 | 0 |
| 1 eşzamanlı istemci | 8 | 788 ms | 796 ms | 1,27 | 0 |
| 2 eşzamanlı istemci | 16 | 1647 ms | 1911 ms | 1,15 | 0 |
| 4 eşzamanlı istemci | 32 | 3538 ms | 3815 ms | 1,13 | 0 |
| 8 eşzamanlı istemci | 64 | 6871 ms | 7174 ms | 1,17 | 0 |

Sonuçlar şöyle yorumlanır. (i) Tek istemcide yanıt süresi 787–1008 ms aralığındadır; mobil istemcinin hedefi olan 1,5 sn'nin altındadır. (ii) Sunucu bellek sınırı (1 GB) nedeniyle aynı anda yalnızca bir çıkarım yürüttüğü için verim istemci sayısından bağımsız yaklaşık 1,1–1,3 istek/sn'de sabit kalır ve gecikme istemci sayısıyla doğrusal artar (8 istemcide medyan 6,9 sn). Hiçbir istek hata vermemiş, kuyruğa alınmıştır. (iii) Bu mimari klinik veya sınıf içi tek tük kullanıma yeterlidir, ancak birkaç yüz eşzamanlı kullanıcı için uygun değildir; ölçeklemek için çok işçili sunucu ya da kuyruk gerekir. (iv) Ölçüm, başka işlemlerle paylaşılan bir geliştirme bilgisayarında alınmıştır: aynı test ilk koşuda başka işlemlerin yoğunluğunda medyanı 1412 ms ve en kötü isteği 12,4 sn çıkarmıştır. Bu, canlı sunucuda CPU paylaşımının gecikmeyi belirgin etkileyeceğini gösterir. Bölüm 3.2'teki 731,5 ms ve sunucuda ölçülen 0,95 sn değerleriyle tutarlı büyüklüktedir.

## Kullanım senaryosu ve hata durumu testleri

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

**Kullanıcı testi hakkında açıklama:** Bu çalışmada uzmanlarla (çocuk psikiyatristi, psikolog) arayüz kullanılabilirlik testi yapılmamıştır; ders kapsamında ve sınırlı sürede yalnızca geliştirici testi yürütülmüştür. Bu nedenle arayüzün kullanılabilirliğine dair bir iddia yoktur; uzman testi gelecek çalışma olarak Bölüm 9.2'deki sınırlılıklar tablosuna eklenmiştir.

## Ablasyon çalışmaları

**Saat bölgesi kaynağı.** Aynı kollar elle çizilmiş kör kutularla (`R0`) ve klasik otomatik bulucuyla (`R1`) eğitilip sınanmıştır. Üretimde `R1` kullanıldığı için bu karşılaştırma önemlidir. El yapımı öznitelikli kollarda (`H1`–`H5`, `H13`) otomatik kutu ROC-AUC'yi 0,01–0,09 düşürür; en iyi saat modellerinden `F25` ve `F26` için düşüş 0,11–0,12'dir. Donmuş CNN öznitelikli temel kollarda (`F1`, `F2`, `F3`) ise otomatik kutu AUC'yi 0,10–0,26 artırır. Bu artış beklenmedik olduğundan dikkatle okunmalıdır: otomatik kutu elle kutudan farklı miktarda sayfa zemini ve komşu mürekkep içerebilir, bu da kısayol sinyalini artırıyor olabilir. Bu bir hipotezdir; ayrıca sınanmamıştır. Pratik sonuç: canlı sunucudaki `R1` ile `R0` ile ölçülmüş CV skorları arasında kaçınılmaz bir uyumsuzluk vardır ve gerçek cihaz başarımı CV skorundan düşük olabilir.

**Oturum duyarlılığı.** Yalnızca 03.01.2022 oturumundaki 44 görüntüde (39 DEHB, 5 sağlam) skorlar tüm veriye göre düşer: `F1` 0,626 → 0,425, `F5` 0,793 → 0,682, `H4` 0,708 → 0,534, `K1` 0,945 → 0,913. Bu tablo 10 tekrarın ortalama AUC değeridir; Bölüm 4.5'te verilen toplu (OOF) tek-oturum değerleriyle küçük farklar gösterebilir. Saati görmeyen `K1`'in bile düşmesi, 09.03.2022 sağlamlarının varlığının skorları şişirdiğini gösterir; saat kollarında düşüş çoğunlukla `K1`'inkinden büyüktür (`F1` −0,20, `H4` −0,17, `F5` −0,11; yalnız `H1` −0,04).

## Hata analizi

Hangi görüntülerin yanlış sınıflandığı, çekim oturumuyla birlikte incelenmiştir ({{T:hata}}). Görüntü kimlikleri çocuğu tanıtmaz; çekim tarih ve saatinden oluşur.

**{{T:hata}}.** Kollara göre yanlış sınıflanan görüntü sayıları (49 görüntü, eşik 0,5).

| Kol | Yanlış (49) | Yanlış sağlam (FP) 03.01 / 09.03 | Yanlış DEHB (FN) |
|---|---|---|---|
| `F17` | 6 | 2 / 1 | 3 |
| `E4` | 5 | 3 / 0 | 2 |
| `E5` | 8 | 3 / 1 | 4 |
| `K1` | 2 | 1 / 0 | 1 |

F17, E4 ve E5'in üçü tarafından da yanlış sınıflanan görüntü sayısı: **3** (sağlam: 1, DEHB: 2).

Üç gözlem öne çıkar. (i) `E4`'ün üç yanlış alarmının üçü de DEHB'lerle aynı gün çekilen 03.01.2022 sağlamlarındandır; 09.03.2022 sağlamlarının hepsi doğru sınıflanmıştır. `E5`'te dört yanlış alarmdan üçü yine aynı günden gelir. Bu, modellerin saatten çok oturumu da kullanıyor olabileceği uyarısını destekler (Bölüm 4.5). (ii) `K1`'in yalnızca iki hatası vardır; bu, kısayolun gücünü gösterir. (iii) `F17`, `E4` ve `E5`'in üçünün birden yanlış sınıfladığı görüntü sayısı üçtür (1 sağlam, 2 DEHB); kalan hatalar kollar arasında değişir. Yanlış sınıflanan görüntülerin içeriği (çizimin ne gibi biçimsel özellikler taşıdığı) veri koruma kuralı gereği ajan tarafından görsel olarak incelenmemiştir; böyle bir inceleme klinik uzmanla birlikte yapılmalıdır.

# KARŞILAŞILAN PROBLEMLER VE ÇÖZÜMLERİ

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

# MÜHENDİSLİK STANDARTLARI VE ETİK YAKLAŞIM

Bu bölümde proje boyunca gözetilen mühendislik standartları, bunların projedeki karşılığı ve etik–yasal sınırlar anlatılmıştır. Hiçbir standart için resmî uygunluk değerlendirmesi veya belgelendirme yapılmamıştır; standartlar tasarım ilkeleri olarak gözetilmiştir.

**{{T:standart}}.** Gözetilen standartlar ve projedeki karşılıkları.

| Standart / düzenleme | Kapsam | Projedeki karşılığı |
|---|---|---|
| ISO/IEC/IEEE 12207 [16] | Yazılım yaşam döngüsü süreçleri | Gereksinim → karar belgesi → modüler uygulama → otomatik doğrulama → sürümleme; karar kaydı ve plan her görevde güncellenir |
| ISO/IEC 25010 [17] | Yazılım ürün kalitesi | İşlevsel uygunluk (otomatik testler), güvenilirlik (kalite reddi kapıları, "analiz edilemedi"), taşınabilirlik (CPU Docker + PWA), güvenlik (yükleme sınırı, erişim kodu) |
| ISO/IEC/IEEE 29119 [18] | Yazılım testi | 142 otomatik birim ve entegrasyon testi; sentetik saat ve sayfa üreticileri; kalite kapısı, yük ve senaryo testleri |
| IEC 62304 [19] | Tıbbi cihaz yazılımı yaşam döngüsü | Sistem onaylı tıbbi cihaz değildir; yalnızca yazılım yaşam döngüsü kayıtları (karar günlüğü, sürümleme, test) tutulur |
| ISO 14971 [20] | Tıbbi cihaz risk yönetimi | Risk tablosu (Bölüm 8): yanlış negatif/pozitif, kısayol, gizlilik; azaltım olarak uyarı metni, belirsiz bant ve "analiz edilemedi" |
| 6698 sayılı KVKK [21] ve GDPR | Kişisel verinin korunması | Ham veri yalnızca yerel ortamda işlenir, hiçbir bulut servisine gönderilmez; sunucu fotoğrafı diske yazmaz |
| TRIPOD+AI [15] | Tahmin modeli raporlama | Küçük örneklem doğrulaması, kalibrasyon (Brier, ECE), belirsizlik (%95 GA), kısayol ve sızıntı raporlaması |
| AB MDR 2017/745 [22] | Tıbbi cihaz düzenlemesi | Bu aşamada kapsam dışıdır; ticarileşme planında (Bölüm 8) sınıflandırma ve süreç olarak ele alınmıştır |

**Tıbbi yazılım sınırı.** Sistem tanı koymaz. Her API yanıtında ve mobil uygulamanın her ekranında "uzman değerlendirmesini destekleyen karar destek aracı" uyarısı sabit olarak gösterilir. Rapor ve arayüzlerde "klinik olarak başarılı" veya "tanı koyar" ifadeleri kullanılmaz. Geçersiz girdide (boş, çok koyu, çok küçük, çok bulanık sayfa veya saatin bulunamaması) skor yerine "analiz edilemedi" döndürülür.

**Veri etiği ve gizlilik.** Veri seti danışman tarafından sağlanmıştır ve çocuk çizimlerinden oluşur. Ham görüntüler harici bir API'ye veya barındırılan bir servise (Colab dahil) gönderilmemiştir. Raporlarda gerçek çocuk çizimi gösterilmemiş, yalnızca sentetik test sayfaları ve toplu istatistiksel grafikler kullanılmıştır. Bu proje kapsamında etik kurul başvurusu yapılmamıştır; sistemin bir klinik ortamda kullanılması veya yeni çocuk verisi toplanması için etik kurul onayı, veli aydınlatılmış onamı ve KVKK kapsamında özel nitelikli kişisel veri işleme koşulları gereklidir.

**Bilimsel dürüstlük.** Sonuçlar yalnızca kaydedilmiş tahmin dosyalarından üretilmiştir. Önceden belirlenen ana karşılaştırma kolları sonuçlara bakılarak değiştirilmemiştir. Başarısız veya zayıf sonuçlar (örneğin kısayol kontrolünü geçememe) olduğu gibi raporlanmıştır. Komşu alan (yetişkin demans, Parkinson) sonuçları DEHB beklentisi gibi sunulmamıştır.

**Emniyet ve güvenlik.** Yükleme boyutu 12 MB ve 40 megapiksel ile sınırlandırılmış, aynı anda tek çıkarım yürütülmüş, analiz uç noktası erişim koduyla korunmuş, sunucuda diğer hizmetlerden ayrı bir kapsayıcı ve ağ kullanılmıştır. Sunucuda gerçek çocuk çizimi ile test yapılması önerilmez.

# DEĞİŞİKLİK YÖNETİMİ

Bu bölümde proje boyunca kapsam, yöntem ve mimaride yapılan değişikliklerin nasıl yönetildiği, hangi kuralların izlendiği ve değişikliklerin kaydı verilmiştir.

## Değişiklik yönetimi kuralları

Projede tek bir karar kaydı (`yontem_kararlari.md`) tutulur. Bir karar değiştirilecekse sıra her zaman şudur: önce karar kaydı (en altta tarihli bir satırla), sonra deney yapılandırması (`configs/experiments.yaml`), en son uygulama planı. Böylece plan ile kod ve deney tanımları arasında tutarsızlık oluşmaz.

- **Geriye dönük değişiklik yasağı:** Sonuçlara bakılarak ana karşılaştırma kolları (`H1`, `F1`, `Y2`) veya topluluk üyeleri geriye dönük değiştirilmez. Yeni iyileştirmeler ayrı deney kimlikleriyle (`H13–H15`, `F17–F33`, `E4–E7`) eklenir.
- **Değişmez bölme:** Bölme manifestosu (`splits_v1.csv`) bir kez üretilmiş ve değiştirilmemiştir; tüm kollar aynısını kullanır. Kopya görüntü bulunsaydı yeni bir sürüm (`splits_v2`) açılacaktı; yakın kopya taraması kopya bulmamıştır.
- **Ham veri değişmez:** Veri seti klasörü değiştirilmez; çıktılar tarih, deney kimliği ve bölme kimliğiyle adlandırılmış ayrı klasörlere yazılır ve yapılandırma anlık görüntüsüyle saklanır.
- **Danışman onayı:** Yeni bilgi veya veri danışmandan gelirse (kişi kimliği, yaş, ek veri) ilgili açık soru kapatılır ve etkilenen görevler güncellenir. Ön eğitimli ağırlıkların serbest olması danışmandan teyit edilmiştir.
- **Sürümleme ve test:** Her değişiklik sürüm kontrolünde izlenir; kod değişiklikleri otomatik testlerle (142 test) doğrulanır. Rapor sayıları yalnızca tahmin dosyalarından üretilir.

## Değişiklik kaydı

**{{T:degisiklik}}.** Karar kaydındaki sürümler ve diğer önemli değişiklikler.

| Tarih | Sürüm | Değişiklik | Gerekçe |
|---|---|---|---|
| 29.10.2026 | Plan 1 | İlk uygulama planı yazıldı | Proje önerisi ve başlangıç kapsamı |
| 17.11.2026 | v1 | Üç literatür araştırma turu, danışman çalışması temel alınarak yöntem kararları yazıldı; eski plan geçersiz sayıldı, 16 görevli yeni plan yazıldı | Literatürden gelen kararlar ve tekrarlanabilir deney planı |
| 30.11.2026 | v2 | Açık kontur düzeltmesi ve 8 yeni klinik öznitelik, `A4/A5` artırmaları, gruplu sızıntısız iç doğrulama, iç doğrulamada Youden eşiği, yeni karşılaştırma ve ablasyon deneyleri, CPU sunucu ve FastAPI/mobil mimarisi | Çocukların kapanmamış çemberleri ve düşük özgüllük; GPU'suz sunum gereksinimi |
| 01.12.2026 | v3 | Eşik hesabındaki `inf` ve tavan hatası giderildi; `P4` ön işleme ve `A6` artırma; `R1` bulucuya masa kenarı temizliği; `H13`, `F25–F27`, `E5`; FastAPI ısınma ve elle kutu desteği | Zorlama testlerinde bulunan beş bulgu |
| 03.12.2026 | v4 | Düşük kapasiteli sınıflandırıcılar, `H14`, `F28–F30`, `E6`; altı yönlü aşırı öğrenme denetim protokolü | Aşırı öğrenme açığı (+0,342) |
| 03.12.2026 | v5 | Torbalı `bag_lr`, büzüştürülmüş `F1-makro` eşiği, `H15`, `F31–F33`, `E7` | F1 makro ve MCC'yi iyileştirme |
| 10.12.2026 | Dağıtım | PWA için PNG simgeler ve `id`, analiz uç noktasına erişim kodu, VPS'te HTTPS dağıtımı (`cdt.degel.dev`), Caddy'ye tek blok ekleme | Telefona kurulabilirlik ve her ağdan erişim |

## Kapsam değişikliğinin etkisi

Birinci rapordaki kapsam yalnızca görüntü işleme ile saat çizimi analizi idi. Dört rapor boyunca kapsam; makine öğrenmesi sınıflandırması, kısayol ve aşırı öğrenme denetimleri, CPU sunucusu ve mobil uygulamayı içerecek şekilde genişledi. Bu genişleme zamanlamayı etkilemedi çünkü her yeni kol ana akışa değil, ayrı deney kimliğine eklendi; ana karşılaştırmalar değişmedi. Projenin başlangıçtan sonuçlandırmaya kadar iş takvimi {{F:gantt}}'te gösterilmiştir.

![{{F:gantt}}. Projenin başlangıcından sonuçlandırma aşamasına kadar gerçekleşen çalışma takvimi.](fig/gantt_v2.png)

## Risk ve belirsizlik yönetimi

Değişikliklerin başlıca tetikleyicisi veri kısıtı olmuştur: veri seti küçüktür ve sınıf ile çekim oturumu karışıktır. Bu nedenle plan, sonuç beklentisi yerine denetim kapılarıyla yönetilmiştir: bir kol ancak `K1` ve `K2` kontrollerini geçerse "saatten ayırt ediyor" sayılır. Bu kapı geçilememiştir ve rapor bunu açıkça belirtmektedir. Danışmandan beklenen veri tanımı (kişi kimliği, yaş) ve yeni oturum verisi geldiğinde değişiklik, yukarıdaki sırayla karar kaydına işlenecektir.

# TİCARİLEŞME PLANI

Bu bölümde projenin bir ürüne ve işletmeye dönüştürülmesine ilişkin plan verilmiştir. Mevcut sistem 49 görüntülük bir veri setinde doğrulanmış bir araştırma prototipidir ve tanı koymaz. Bu nedenle plan, hemen satışa değil, doğrulama ve yasal uygunluk kapılarına bağlı aşamalı bir yol haritası olarak kurulmuştur. **Bu bölümdeki bütün sayısal değerler (fiyat, adet, maliyet, gelir) kaynaklı pazar verisi değil, planlama varsayımlarıdır;** her biri {{T:varsayim}}'de listelenmiştir, hesaplar bu varsayımlardan türetilmiştir ve gerçek görüşmelerle doğrulanana kadar kesin sayılmamalıdır. Tutarlar ABD doları ($) cinsindendir, çünkü yerel para birimindeki dalgalanma beş yıllık bir plana anlamlı bir taban vermez.

## Ürün tanımı ve değer önerisi

Ürün, çocuk psikiyatrisi, nöropsikoloji ve okul rehberlik birimlerinde saat çizimi testinin telefon fotoğrafından ön değerlendirmesini hızlandıran bir karar destek aracıdır. Değer önerisi üç noktaya dayanır: (i) uzman puanlamasına yardımcı, tekrarlanabilir bir ikinci görüş; (ii) özel donanım gerektirmeyen, telefondan çalışan kullanım; (iii) belirsiz veya geçersiz görüntüyü açıkça reddeden güvenlik odaklı davranış. Ürün tanı koymaz ve uzmanın yerini almaz.

## Hedef kullanıcılar ve pazar

- **Birincil müşteri:** Çocuk ruh sağlığı klinikleri, çocuk psikiyatrisi bölümleri, nöropsikoloji laboratuvarları ve özel muayenehaneler. Karar verici klinik sorumlusudur; kullanıcı klinisyen veya psikologtur.
- **İkincil müşteri:** Araştırma grupları ve okul rehberlik servisleri (araştırma lisansı). Rehberlik servislerinde sonuç yalnızca yönlendirme amaçlı kullanılabilir.
- **Pazar büyüklüğü yaklaşımı:** Kaynaklı bir pazar araştırması bu çalışmanın kapsamı dışındadır; bu yüzden alttan üste (bottom-up) bir yaklaşım izlenmiş ve ulaşılabilir müşteri sayısı varsayım olarak {{T:varsayim}}'de verilmiştir. İlk üç yılın hedefi, tüm pazarı değil, ilk beş ile yirmi arası referans merkezi kazanmaktır. Gerçek pazar boyutu, ilk klinik görüşmelerinde (talep, mevcut iş akışı, ödeme istekliliği) ölçülecektir.
- **Rakip ve alternatifler:** Elle puanlama, genel dikkat testleri ve komşu alanlarda (demans taraması) geliştirilen CDT analiz araçları [4], [10], [11]. DEHB için saat çizimi fotoğrafından çalışan, doğrulanmış bir ticari ürün bu çalışmada tespit edilmemiştir; bu bir fırsat olabileceği gibi talebin sınırlı olduğunun da işareti olabilir ve görüşmelerle sınanmalıdır.

## Gelir modeli ve fiyatlandırma

**{{T:model}}.** Gelir modeli seçenekleri.

| Seçenek | Açıklama | Avantaj | Risk |
|---|---|---|---|
| Araştırma lisansı | Üniversite ve araştırma gruplarına yıllık lisans, klinik karar için kullanılmaz | Düşük yasal yük; geri bildirim ve veri | Düşük gelir; sınırlı etki |
| Klinik karar destek aboneliği | Klinik başına yıllık abonelik, uzman arayüzü, destek | Sürdürülebilir, öngörülebilir gelir | Tıbbi cihaz sınıflandırması ve klinik doğrulama zorunlu |
| Entegrasyon (API) | Hasta kayıt veya test yazılımlarına kullanım başına ücret | Hızlı dağıtım | Ortak çalışma ve entegrasyon maliyeti |

Plan iki gelir kalemiyle yürür: erken dönemde araştırma lisansı, yasal uygunluk tamamlandıktan sonra klinik abonelik. API entegrasyonu üçüncü aşamada değerlendirilecek bir seçenek olarak bırakılmıştır. Fiyat varsayımı klinik başına ayda 150 $ (yılda 1.800 $) ve araştırma lisansı için yılda 600 $'dır. Bu düzey, tek bir uzman muayene saatinin değerine kıyasla düşük tutulmuştur; ancak gerçek ödeme istekliliği bilinmemektedir ve fiyat, pilot görüşmelerde sınanacak bir hipotezdir.

## Varsayımlar

**{{T:varsayim}}.** Mali plan varsayımları (planlama değerleri; doğrulanmamıştır).

| Varsayım | Değer | Not |
|---|---|---|
| Araştırma lisansı fiyatı | 600 $/yıl | Akademik kullanım, klinik karar dışı |
| Klinik abonelik fiyatı | 1.800 $/yıl (150 $/ay) | Yalnızca yasal uygunluk sonrası (3. yıldan itibaren) |
| Klinik başına değişken maliyet | 300 $/yıl | Destek, barındırma, eğitim |
| Barındırma (sabit) | 600 $/yıl (1.-2. yıl), 1.200 $/yıl (sonrası) | Mevcut VPS kapsayıcısı; CPU yanıtı yaklaşık 0,9 sn |
| 1. yıl gideri | 25.600 $ | Etik kurul ve veri toplama 15.000, uzman etiketleme 5.000, hukuk ve danışmanlık 5.000, altyapı 600 |
| 2. yıl gideri | 47.100 $ | Prospektif klinik çalışma 25.000, yasal sınıflandırma ve kalite sistemi 20.000, altyapı 600, sorumluluk sigortası 1.500 |
| 3. yıl ve sonrası sabit gider | 19.700 $/yıl + klinik başına 300 $ | Kalite sistemi bakımı 15.000, altyapı 1.200, sigorta 1.500, pazarlama 3.000 |
| Onay ve uygunluk değerlendirmesi | 30.000 $ (3. yıl, tek sefer) | Onaylı kuruluş ve belgelendirme; tutar tahminidir |
| Ekip emeği | Dahil değil | Kurucu emeği nakit dışı sayılmıştır; maaşlı ekip ek gider doğurur |
| Müşteri sayıları | {{T:senaryo}}'da | Üç senaryo: temkinli, orta, iyimser |

## Mali senaryolar

Gelirler yalnızca araştırma lisansı ve (3. yıldan itibaren) klinik abonelikten gelir. İlk iki yıl klinik gelir yoktur: önce doğrulama çalışması ve yasal uygunluk tamamlanmalıdır. Bu nedenle ilk yıllar kaçınılmaz olarak giderden oluşur.

**{{T:senaryo}}.** Beş yıllık gelir–gider senaryoları ($; varsayımlara dayalı).

| Senaryo | Yıl | Araştırma lisansı (adet) | Klinik abonelik (adet) | Gelir | Gider | Net | Kümülatif net |
|---|---|---|---|---|---|---|---|
| Temkinli | 1 | 2 | 0 | 1.200 | 25.600 | -24.400 | -24.400 |
| Temkinli | 2 | 3 | 0 | 1.800 | 47.100 | -45.300 | -69.700 |
| Temkinli | 3 | 4 | 3 | 7.800 | 51.600 | -43.800 | -113.500 |
| Temkinli | 4 | 5 | 8 | 17.400 | 23.100 | -5.700 | -119.200 |
| Temkinli | 5 | 6 | 15 | 30.600 | 25.200 | 5.400 | -113.800 |
| Orta | 1 | 3 | 0 | 1.800 | 25.600 | -23.800 | -23.800 |
| Orta | 2 | 5 | 0 | 3.000 | 47.100 | -44.100 | -67.900 |
| Orta | 3 | 8 | 8 | 19.200 | 53.100 | -33.900 | -101.800 |
| Orta | 4 | 10 | 25 | 51.000 | 28.200 | 22.800 | -79.000 |
| Orta | 5 | 12 | 50 | 97.200 | 35.700 | 61.500 | -17.500 |
| İyimser | 1 | 5 | 0 | 3.000 | 25.600 | -22.600 | -22.600 |
| İyimser | 2 | 8 | 0 | 4.800 | 47.100 | -42.300 | -64.900 |
| İyimser | 3 | 12 | 15 | 34.200 | 55.200 | -21.000 | -85.900 |
| İyimser | 4 | 16 | 50 | 99.600 | 35.700 | 63.900 | -22.000 |
| İyimser | 5 | 20 | 120 | 228.000 | 56.700 | 171.300 | 149.300 |

**{{T:ozet}}.** Senaryo özeti.

| Senaryo | En derin kümülatif açık | Başabaş yılı | 5. yıl sonu kümülatif net |
|---|---|---|---|
| Temkinli | 119.200 $ | Beş yıl içinde yok | -113.800 $ |
| Orta | 101.800 $ | Beş yıl içinde yok | -17.500 $ |
| İyimser | 85.900 $ | 5 | 149.300 $ |

Sonuçlar şunu gösterir: (i) Hiçbir senaryoda ilk iki yılda gelir giderin yerini tutmaz; bu dönemin ihtiyacı hibe, proje desteği veya kurucu yatırımıdır (en derin kümülatif açık 86.000–119.000 $). (ii) Temkinli senaryoda beş yıl içinde başabaşa ulaşılamaz ve orta senaryoda da beşinci yıl sonunda kümülatif net hâlâ eksidir (−17.500 $); ürün küçük bir niş olarak kalırsa ticari olarak sürdürülemez, hibe veya akademik destekli bir araç olarak kalır. (iii) Yalnızca iyimser senaryoda (beşinci yılda 120 klinik aboneliği) beşinci yılda kümülatif başabaşa ulaşılır. (iv) Yıllık işletme dengesi için gereken klinik sayısı yaklaşık 14'tür (yıllık sabit gider 19.700 $ ÷ klinik başına katkı payı 1.500 $); ilk yılların açığının geri kazanılması bunun çok üzerinde bir müşteri tabanı gerektirir. Bu nedenle plan, ticari getiriden önce bilimsel kanıt ve hibe destekli doğrulama üzerine kurulmuştur.

## Finansman ve ortaklıklar

Başlangıç gideri iç gelirle karşılanamayacağından dış kaynak gerekir. Seçenekler: üniversite teknoloji transfer ofisi (TTO) ve bölüm destekleri, TÜBİTAK ve KOSGEB gibi girişimcilik ve Ar-Ge destek programları, klinik ortaklı ortak projeler ve melek yatırım. Bu programların güncel koşulları ve uygunluğu başvuru öncesinde ayrıca doğrulanmalıdır. Klinik ortak (üniversite hastanesi veya çocuk psikiyatrisi kliniği) hem veri ve etik kurul sürecini hem de ilk referans kullanıcıyı sağlayacağı için planın en kritik ortağıdır. Danışman grubuyla ortak çalışmanın fikri mülkiyet ve yazarlık koşulları baştan yazılı belirlenmelidir.

## Yol haritası ve doğrulama kapıları

**{{T:yolharitasi}}.** Aşamalı yol haritası (öneri; süreler tahminidir).

| Aşama | İçerik | Kapı (sonraki aşamaya geçiş koşulu) |
|---|---|---|
| 1. Araştırma doğrulaması (0–12 ay) | Etik kurul onayı; kişi kimliği ve yaş bilgisi olan, çekim koşulları dengelenmiş çok daha büyük veri toplama; protokolün tekrarı; 3–5 klinikle talep görüşmesi | `K1` ve `K2` kontrollerini eşli bootstrap ile geçme; en az 3 klinikten yazılı ilgi |
| 2. Prospektif klinik çalışma (12–24 ay) | Birden çok merkezde, gerçek telefon kamerasıyla, uzman puanlamasıyla karşılaştırmalı çalışma; kullanılabilirlik testi; araştırma lisansı pilotları | Önceden belirlenmiş duyarlılık ve özgüllük hedefleri; uzman kabulü |
| 3. Yasal sınıflandırma ve kalite sistemi (12–30 ay, paralel) | Yazılımın tıbbi cihaz olarak sınıflandırılması, kalite yönetim sistemi, risk yönetim dosyası, klinik değerlendirme, onaylı kuruluş süreci | Yetkili kurumun (Türkiye'de TİTCK; AB'de onaylı kuruluş) gerektirdiği onay |
| 4. Pilot ve ticari sunum (30+ ay) | Seçili kliniklerde denetimli pilot; abonelik modeli; destek ve bakım; ilk ücretli müşteriler | Pilot kullanıcı geri bildirimi; güvenlik olayı olmaması |

## Pazara giriş stratejisi

Satış doğrudan klinik sorumlularına, akademik ağ ve tıbbi kongreler üzerinden yürütülür; ilk müşteriler referans merkezleridir. Kanıt (yayın, klinik çalışma sonucu) en güçlü pazarlama aracıdır; bu nedenle aşama 1–2 sonuçlarının hakemli yayına dönüştürülmesi planın parçasıdır. Fiyat, görüşmelerde ödeme istekliliği ölçüldükten sonra güncellenir. Kullanım koşullarında ürünün tanı koymadığı, uzman değerlendirmesinin yerini almadığı ve sorumluluğun klinisyende olduğu açıkça yazılır.

## Yasal ve düzenleyici çerçeve

Bir yazılım, amacı hastalıkla ilgili karar vermek için bilgi üretmekse tıbbi cihaz sayılır. AB tıbbi cihaz tüzüğü (MDR) [22] bu tür karar destek yazılımlarını genellikle en az orta risk sınıfına (IIa) yerleştirir ve onaylı kuruluş değerlendirmesi ister; Türkiye'de de benzer bir sınıflandırma ve TİTCK kaydı beklenir. Bu nedenle ürünün hedeflenen kullanımı, klinik kanıt düzeyi ve risk sınıfı yasal danışmanla netleştirilmelidir. Sağlık verisi KVKK'da özel nitelikli kişisel veridir [21]; açık rıza, saklama süresi, yetkili kullanıcı ve silme politikaları gerektirir. Mevcut prototipte görüntüler kaydedilmez, bu iyi bir başlangıçtır ancak klinik kullanım için yeterli değildir. Fikri mülkiyet açısından kod ve modeller öğrenciye ve üniversiteye ait olabilir; veri seti danışmandan alınmıştır ve ticari kullanım hakkı yazılı olarak netleştirilmelidir.

## Risk analizi

**{{T:risk}}.** Ticarileşme riskleri ve azaltımlar.

| Risk | Etki | Azaltım |
|---|---|---|
| Model çekim koşulunu öğrenmiş olabilir (kısayol) | Yanlış güven ve klinik zarar | Kısayol kontrolleri, büyük ve dengeli veri, prospektif çalışma; tanı koymayan arayüz dili |
| Yanlış negatif (DEHB çizimi düşük risk çıkması) | Gecikmiş değerlendirme | Belirsiz bant, uzman değerlendirmesinin önceliği, eşiğin klinik hedefe göre ayarlanması |
| Yanlış pozitif (özgüllük düşük) | Gereksiz yönlendirme ve damgalama | Özgüllük odaklı eşik kalibrasyonu, sonuçların "risk" diliyle sunulması |
| Yasal sınıflandırma ve onay gecikmesi | Satış yapılamaması, nakit tükenmesi | Erken yasal danışmanlık; araştırma lisansı ile başlama; hibe |
| Talep varsayımının yanlış çıkması | Gelir hedeflerinin tutmaması | 1. aşamada klinik görüşmeler; fiyat ve talep kapısı |
| Veri gizliliği ihlali | Hukuki ve itibar riski | Görüntüyü saklamama, şifreleme, erişim denetimi, KVKK uyumu |
| Telefon kamerası ve ortam çeşitliliği | Güvenilmez skor | Kalite kapıları, `A6` kamera artırması, kullanım kılavuzu |

## Başarı ölçütleri

**{{T:kpi}}.** Aşamalara göre izlenecek ölçütler.

| Ölçüt | Hedef | Aşama |
|---|---|---|
| Talep görüşmesi yapılan klinik | En az 5 | 1 |
| Yazılı ilgi bildiren klinik | En az 3 | 1 |
| `K1` ve `K2` kontrollerini geçme | Eşli bootstrap ile anlamlı | 1 |
| Prospektif çalışmada hasta sayısı | Etik kurul ve istatistik planına göre belirlenecek | 2 |
| Onay ve belgelendirme | Tamamlandı | 3 |
| Ücretli klinik aboneliği | Orta senaryoda 3. yıl sonunda 8 | 4 |
| Güvenlik olayı | 0 | Tümü |

## Sürdürülebilirlik ve güçlü/zayıf yönler

**Güçlü yönler:** sızıntıya karşı sıkı doğrulama kültürü, tekrarlanabilir boru hattı, hafif CPU dağıtımı, tanı koymayan güvenli tasarım. **Zayıf yönler:** çok küçük ve çekim koşuluna karışık veri, klinik doğrulama ve uzman kullanılabilirlik testinin yapılmamış olması, talebin ölçülmemiş olması. **Fırsatlar:** erişilebilir ve ucuz ön değerlendirme araçlarına ilgi, komşu alanlarda (demans) kanıtlanmış yöntemler. **Tehditler:** düzenleyici yük, rakip araçlar, veriye erişim ve etik kısıtlar, küçük pazar.

# SONUÇLAR VE ÖNERİLER

Bu çalışmada çocukların saat çizimi fotoğraflarından DEHB / sağlam ikili sınıflandırması yapan, tanı koymayan bir karar destek prototipi geliştirilmiştir. Yöntem olarak saat bölgesi bulma, aydınlatma düzeltmeli ön işleme, el yapımı ve derin öznitelikler, eşik kalibrasyonu ve topluluk modelleri aynı sızıntısız bölmelerde karşılaştırılmıştır. Öne çıkan sonuçlar şunlardır:

- Çapraz doğrulamada en yüksek skorlar `E4` (ROC-AUC 0,909; F1 DEHB 0,917; F1 makro 0,790) ve üretim modeli `E5` (ROC-AUC 0,890; F1 makro 0,779) topluluklarıdır.
- Saati hiç görmeyen kontrol modeli `K1` ROC-AUC 0,945 almıştır ve hiçbir saat modeli onu geçememiştir; bu nedenle sonuçların saat çiziminden ayırt etme gücü olarak yorumlanması mümkün değildir.
- `E4` topluluğunun yanlış alarmlarının tamamı DEHB çizimleriyle aynı gün çekilen sağlam çizimlerdendir.
- Sistem CPU'da yaklaşık 0,9 sn'de yanıt veren, telefona kurulabilen ve her ağdan erişilebilen bir uygulama olarak yayımlanmıştır.

Aşağıdaki bölümlerde hedeflere ulaşma durumu, sınırlılıklar ve gelecek çalışma önerileri verilmiştir.

## Hedeflerin gerçekleşme durumu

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

## Sınırlılıklar

**{{T:sinirlar}}.** Sonuçların geçerlilik sınırları.

| Sınırlılık | Etkisi | Giderilmesi için gereken |
|---|---|---|
| Yalnızca 10 sağlam çizim | Özgüllük aralıkları çok geniş (Wilson %95 GA yaklaşık 0,40–0,89); tek bir görüntü özgüllüğü 0,10 oynatır | Daha fazla sağlam örnek |
| Sınıf ve çekim oturumu iç içe | Saati görmeyen `K1` en yüksek skoru alır; kısayol dışlanamaz | Aynı koşulda, aynı günde çekilmiş iki sınıf |
| Model seçimi sonuçlar görüldükten sonra | `E4` ve `E5` skorları iyimser | Bağımsız, hiç görülmemiş test kümesi |
| Kişi kimliği ve yaş bilgisi yok | Aynı çocuğun birden fazla çizimi varsayımı doğrulanamaz | Danışmandan veri tanımı |
| Mobil test yalnızca yapay bozulmalarla | Gerçek telefon kameralarında başarım bilinmiyor | Gerçek cihaz ve katılımcı testi |
| Kullanıcı (uzman) testi yapılmadı | Arayüzün kullanılabilirliği uzmanlarla ölçülmedi | Klinisyenlerle kullanılabilirlik çalışması |

## Genel değerlendirme ve gelecek öneriler

 Bu çalışmada 49 telefon fotoğrafından oluşan küçük ve dengesiz bir veri setinde saat bulma (`R1`), ön işleme, veri artırma, düşük kapasiteli sınıflandırma ve eşik kalibrasyonu adımlarıyla çapraz doğrulama skorları belirgin biçimde yükseltilmiş (`AUC = 0,890–0,909`, `F1-Makro = 0,779–0,790`) ve çalışan bir sunucu-mobil prototipi kurulmuştur. Bununla birlikte saati görmeyen `K1` kontrolü hâlâ daha yüksek skor aldığı, oturumlar arası özgüllük zayıf kaldığı ve modeller sonuçlar görülerek seçildiği için bu skorlar DEHB'nin saat çiziminden ayırt edilebildiğini göstermez; model çıktıları tanı kanıtı olarak yorumlanamaz. Çalışmanın bir sonraki aşamasında:
1. Her iki sınıftan (DEHB ve sağlam) **aynı aydınlatma, aynı kağıt türü ve aynı oturum protokolüyle** en az `100+` bağımsız katılımcı çizimi toplanması ve katılımcı yaş/cinsiyet normlarının modele dahil edilmesi,
2. Sabit bir aydınlatma çerçevesi veya kamera kılavuz çemberi içeren kontrollü mobil çekim protokolüyle arka plan varyansının kaynağında sıfırlanması,
3. Statik kağıt fotoğrafına ek olarak dijital tablet/kalem üzerinden çizim hızı, duraksama süresi ve kalem basıncı gibi dinamik zaman serisi özniteliklerinin [1] sisteme entegre edilmesi önerilmektedir.

@@EKLER

@@EK A: Temsilci kolların başarım metrikleri

**{{T:ekA}}.** Temsilci kolların başarım metrikleri (49 görüntü, 10 tekrar ortalaması, eşik 0,5). TN/FP/FN/TP: sağlam doğru, sağlam yanlış alarm, DEHB kaçırılan, DEHB bulunan.

| Kol | AUC | AUC %95 GA | Dengeli doğr. | MCC | F1 DEHB | F1 makro | Duy. | Özg. | Brier | ECE | TN/FP/FN/TP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `K0` | 0.490 | 0.27–0.64 | 0.500 | 0.000 | 0.886 | 0.443 | 1.00 | 0.00 | 0.163 | 0.008 | 0/10/0/39 |
| `K1` | 0.945 | 0.92–1.00 | 0.879 | 0.772 | 0.954 | 0.885 | 0.96 | 0.80 | 0.097 | 0.151 | 9/1/1/38 |
| `K1s` | 0.950 | 0.92–1.00 | 0.877 | 0.792 | 0.960 | 0.894 | 0.97 | 0.78 | 0.105 | 0.186 | 8/2/1/38 |
| `K2` | 0.740 | 0.68–0.94 | 0.663 | 0.317 | 0.855 | 0.656 | 0.85 | 0.48 | 0.192 | 0.160 | 4/6/5/34 |
| `H1` | 0.643 | 0.32–0.81 | 0.590 | 0.222 | 0.868 | 0.600 | 0.91 | 0.27 | 0.184 | 0.170 | 2/8/2/37 |
| `H13` | 0.817 | 0.62–0.98 | 0.754 | 0.454 | 0.856 | 0.716 | 0.81 | 0.70 | 0.165 | 0.205 | 7/3/5/34 |
| `H14` | 0.801 | 0.62–0.97 | 0.743 | 0.460 | 0.877 | 0.727 | 0.86 | 0.63 | 0.173 | 0.223 | 6/4/3/36 |
| `F1` | 0.626 | 0.45–0.82 | 0.561 | 0.125 | 0.835 | 0.561 | 0.85 | 0.27 | 0.192 | 0.152 | 2/8/5/34 |
| `F5` | 0.793 | 0.69–0.95 | 0.669 | 0.355 | 0.875 | 0.674 | 0.89 | 0.45 | 0.136 | 0.091 | 5/5/2/37 |
| `F17` | 0.906 | 0.83–0.98 | 0.776 | 0.532 | 0.897 | 0.763 | 0.88 | 0.67 | 0.109 | 0.087 | 7/3/3/36 |
| `F18` | 0.866 | 0.78–0.98 | 0.767 | 0.509 | 0.891 | 0.752 | 0.87 | 0.66 | 0.115 | 0.084 | 5/5/2/37 |
| `F22` | 0.858 | 0.73–0.99 | 0.762 | 0.482 | 0.876 | 0.735 | 0.84 | 0.68 | 0.118 | 0.082 | 7/3/4/35 |
| `F24` | 0.797 | 0.73–0.96 | 0.729 | 0.427 | 0.866 | 0.707 | 0.84 | 0.62 | 0.189 | 0.191 | 7/3/7/32 |
| `F25` | 0.750 | 0.63–0.92 | 0.693 | 0.317 | 0.759 | 0.616 | 0.66 | 0.73 | 0.203 | 0.187 | 7/3/8/31 |
| `F26` | 0.815 | 0.71–0.94 | 0.695 | 0.341 | 0.823 | 0.657 | 0.77 | 0.62 | 0.155 | 0.154 | 6/4/7/32 |
| `F28` | 0.770 | 0.56–0.92 | 0.688 | 0.316 | 0.787 | 0.632 | 0.71 | 0.67 | 0.173 | 0.161 | 7/3/8/31 |
| `F29` | 0.797 | 0.63–0.93 | 0.708 | 0.340 | 0.763 | 0.627 | 0.66 | 0.76 | 0.171 | 0.163 | 7/3/10/29 |
| `Y1a` | 0.478 | 0.39–0.74 | 0.500 | 0.000 | 0.886 | 0.443 | 1.00 | 0.00 | 0.195 | 0.177 | 0/10/0/39 |
| `Y2` | 0.631 | 0.36–0.75 | 0.532 | 0.089 | 0.849 | 0.525 | 0.90 | 0.17 | 0.213 | 0.218 | 1/9/0/39 |
| `E1` | 0.660 | 0.47–0.85 | 0.575 | 0.284 | 0.895 | 0.582 | 0.98 | 0.17 | 0.156 | 0.103 | 1/9/1/38 |
| `E3` | 0.871 | 0.77–0.98 | 0.760 | 0.501 | 0.892 | 0.748 | 0.88 | 0.64 | 0.116 | 0.115 | 7/3/4/35 |
| `E4` | 0.909 | 0.85–0.99 | 0.790 | 0.587 | 0.917 | 0.790 | 0.92 | 0.66 | 0.102 | 0.077 | 7/3/2/37 |
| `E5` | 0.890 | 0.82–0.98 | 0.776 | 0.561 | 0.910 | 0.779 | 0.91 | 0.64 | 0.116 | 0.130 | 6/4/4/35 |
| `E6` | 0.795 | 0.64–0.93 | 0.678 | 0.300 | 0.791 | 0.628 | 0.72 | 0.64 | 0.170 | 0.188 | 7/3/10/29 |
| `E7` | 0.793 | 0.66–0.94 | 0.605 | 0.355 | 0.900 | 0.623 | 0.98 | 0.23 | 0.159 | 0.145 | 2/8/0/39 |

@@EK B: Eşli bootstrap ΔAUC

**{{T:ekB}}.** Seçili modellerin saati görmeyen kontrol (`K1`) ve saat maskeli sayfa (`K2`) kontrolüne göre AUC farkı ve %95 güven aralığı.

| Model | ΔAUC − K1 | %95 GA | ΔAUC − K2 | %95 GA |
|---|---|---|---|---|
| `H1` | -0.397 | -0.65 … -0.16 | -0.249 | -0.53 … +0.02 |
| `F1` | -0.328 | -0.53 … -0.14 | -0.179 | -0.41 … +0.04 |
| `Y2` | -0.410 | -0.61 … -0.22 | -0.262 | -0.46 … -0.08 |
| `H13` | -0.138 | -0.34 … +0.02 | +0.010 | -0.21 … +0.21 |
| `F24` | -0.108 | -0.25 … +0.01 | +0.041 | -0.15 … +0.24 |
| `F17` | -0.054 | -0.15 … +0.04 | +0.095 | -0.04 … +0.25 |
| `E5` | -0.056 | -0.16 … +0.04 | +0.092 | -0.04 … +0.24 |
| `E4` | -0.038 | -0.14 … +0.05 | +0.110 | -0.02 … +0.26 |

@@EK C: Ablasyon tabloları

**{{T:ekC1}}.** Saat bölgesi kaynağının etkisi (ROC-AUC): elle çizilmiş kutu (`R0`) ve klasik bulucu (`R1`).

| Kol | R0 (elle) | R1 (klasik) | Fark |
|---|---|---|---|
| `H1` | 0.643 | 0.567 | -0.076 |
| `H2` | 0.507 | 0.418 | -0.088 |
| `H3` | 0.425 | 0.413 | -0.013 |
| `H4` | 0.708 | 0.630 | -0.078 |
| `H5` | 0.635 | 0.603 | -0.032 |
| `H13` | 0.817 | 0.765 | -0.052 |
| `F1` | 0.626 | 0.776 | +0.150 |
| `F2` | 0.716 | 0.821 | +0.105 |
| `F3` | 0.494 | 0.749 | +0.255 |
| `F25` | 0.750 | 0.640 | -0.110 |
| `F26` | 0.815 | 0.690 | -0.124 |

**{{T:ekC2}}.** Oturum duyarlılığı (ROC-AUC): tüm veri ve yalnızca 03.01.2022 oturumu.

| Kol | Tüm veri | Yalnız 03.01.2022 | Fark |
|---|---|---|---|
| `K1` | 0.945 | 0.913 | -0.033 |
| `F1` | 0.626 | 0.425 | -0.202 |
| `F5` | 0.793 | 0.682 | -0.111 |
| `H1` | 0.643 | 0.602 | -0.041 |
| `H4` | 0.708 | 0.534 | -0.174 |

@@EK D: Örnek API çağrısı ve komut satırı

Aşağıdaki örnekler yalnızca sentetik veya kendi çekilmiş test görüntüsüyle kullanılmalıdır; sunucu kendi görüntüleri dışında çocuk çizimi ile denenmemelidir.

```
# Sağlık denetimi
curl https://cdt.degel.dev/api/v1/health

# Fotoğraf analizi (erişim kodu başlıkta)
curl -X POST https://cdt.degel.dev/api/v1/analyze \
     -H "X-Access-Token: <ERİŞİM_KODU>" \
     -F "file=@sayfa.jpg"

# Yerelde sunucuyu başlatma (CPU)
uv run cdt serve 0.0.0.0 8000 1
```

Yanıt; risk skoru, "düşük / belirsiz / yüksek" bandı, kırpılmış saatin görüntüsü ve uyarı metnini içerir. Görüntü geçersizse skor yerine `analiz_edilemedi` ve gerekçe döner (`bos`, `cok_koyu`, `cok_kucuk`, `cok_bulanik`, `saat_bulunamadi`).
