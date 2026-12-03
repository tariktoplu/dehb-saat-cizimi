---
baslik: Saat Çizimlerinden Görüntü İşleme Teknikleri ile DEHB Tespiti
alt_baslik: BSM 401 Bilgisayar Mühendisliği Tasarımı 3. Ara Rapor
ogrenci: Tarık Toplu
danisman: M. Fatih Adak
kurum: Sakarya Üniversitesi Bilgisayar ve Bilişim Bilimleri Fakültesi Bilgisayar Mühendisliği Bölümü
tarih: 19.11.2026
---

# 1. Giriş

Bu projede çocukların saat çizimi fotoğraflarından DEHB ve sağlam sınıflarını ayıran bir karar destek yönteminin yapılabilirliği incelenmektedir. Sistem tanı koymak için tasarlanmamıştır. Bu dönemde literatür taraması tamamlandı, yazılım geliştirildi ve ilk karşılaştırmalı deneyler yapıldı.

Veri setinde 39 DEHB ve 10 sağlam olmak üzere 49 telefon fotoğrafı var. Sayfalarda saat dışında yazılar ve hesaplamalar bulunduğundan önce saat bölgesi ayrıldı. İlk deneylerde bazı saat modelleri umut veren sonuçlar verdi. Ancak fotoğrafın genel özelliklerini kullanan kontrol modeli daha başarılı oldu. Bu nedenle mevcut sonuçlar, modellerin DEHB ile ilişkili saat çizimi özelliklerini öğrendiğini henüz göstermiyor.

# 2. Gerçekleştirilen çalışma

## 2.1 Veri ve yazılım

Görüntüler yerel bilgisayarda işlendi; ham veri harici servise gönderilmedi. Python 3.12 ile veri denetimi, saat bulma, ön işleme, model eğitimi, değerlendirme ve basit bir Streamlit arayüzü geliştirildi. Son kayıtlı test çalışmasında 103 otomatik test geçti. Deney ayarları yapılandırma dosyalarında, tahminler ve sonuçlar ayrı koşu klasörlerinde saklanıyor.

Fotoğraflar anonim sırada gösterilerek 49 saatin çevresine elle kutu çizildi. Bu kutular varsayılan saat bölgesi olarak kullanıldı. Ayrıca iki otomatik yöntem denendi: klasik görüntü işleme ve YOLO11s saat dedektörü. Elle kutulara göre ortalama örtüşme (IoU) sırasıyla 0,83 ve 0,79 oldu. Böylece saat dışındaki sayfa içeriğinin modele girmesi azaltıldı.

## 2.2 Ön işleme ve veri artırma

Saat kırpması kareye tamamlandı. Dört ön işleme seçeneği hazırlandı: P0 gri görüntü, P1 aydınlatma düzeltmesi ve yerel kontrast artırma (CLAHE), P2 çizgileri siyah zemini beyaz yapan Sauvola eşiklemesi, P3 ise gri görüntü, kontrast ve Canny kenar bilgisinden oluşan üç kanal. El yapımı özniteliklerde P2, derin modellerde çoğunlukla P1 kullanıldı. Bu seçenekler ışık ve çizgi bilgisinin sonuca etkisini karşılaştırmamızı sağladı.

Veri artırma yalnız eğitim görüntülerine uygulandı. Kullanılan seçenekler ve aynı modelin artırmasız sürümüne göre sonuçları şöyledir:

| Seçenek | Yapılan değişiklik | Koşulan karşılaştırma ve AUC |
|---|---|---|
| A0 | Artırma yok | H1 0,63; F1 0,63; Y2 0,63 |
| A1 | En çok 10 derece döndürme; %85–115 ölçek; %10 kaydırma; hafif eğme | H1 0,63 → H7 0,73 |
| A2 | A1'e ek parlaklık ve kontrast, bulanıklık, gürültü, perspektif | F1 0,63 → F9 0,59; Y2 0,63 → Y5 0,64 |
| TTA | Testte beş hafif döndürülmüş görünümün tahminlerini ortalama | F1 0,63 → F10 0,63 |

A2 ayrıca MobileNetV2 ve GoogLeNet ince ayar deneylerinde kullanıldı. A1'in H kolundaki artışı diğer model ailelerine genellenemez; A2 ve TTA bu karşılaştırmalarda belirgin bir AUC artışı sağlamadı. Az örnekli sağlam sınıfa daha çok eğitim kopyası üretildi; ayrıca H1 için öznitelik düzeyinde SMOTE denendi (AUC 0,63). Saatin yönünü bozacağı için yatay/dikey çevirme ve 90/180 derece döndürme normal deneylerde kullanılmadı. Danışman yönteminin birebir tekrarında (Y1a) yazılımın varsayılan yatay çevirme ayarı korundu; Y1b'de kapatıldı. Çizgi kalınlığı ve elastik bozulmayı içeren A3 tanımlandı, ancak bu raporda A3 sonuç koşusu yoktur.

## 2.3 Karşılaştırılan yöntemler

| Yöntem | Kısa açıklama |
|---|---|
| El yapımı öznitelikler | Saatin şekli, rakam yerleşimi, akrep ve yelkovan, çizgi ve doku ölçüleri; lojistik regresyon, SVM veya rastgele orman |
| Donmuş görüntü ağları | Önceden eğitilmiş ResNet50, MobileNetV2, DenseNet121, EfficientNet-B0, GoogLeNet ve ViT ile öznitelik çıkarma; ardından basit sınıflandırıcı |
| İnce ayar | MobileNetV2 veya GoogLeNet'in son katmanlarını bu veriyle eğitme |
| YOLO11 | Danışmanın nesne tespiti yaklaşımını tekrar etme ve kırpılmış saatte sınıflandırma denemeleri |
| Topluluk | Birkaç modelin olasılıklarını ortalama |
| Kontroller | Çoğunluk sınıfı, sayfa istatistikleri ve saati kapatılmış sayfa |

H kolunda görüntüden dairesellik, rakamların dağılımı, akrep ve yelkovan açısı gibi ölçüler çıkarıldı. F kolunda ön eğitimli görüntü ağı sabit tutulup çıkardığı öznitelikler ayrı bir sınıflandırıcıya verildi. T kolunda ise ağın son katmanları yeniden eğitildi. Y kolu nesne tespiti ile sınıflandırma görevlerini ayrı ayrı denedi. Böylece tek bir model yerine farklı öğrenme yaklaşımları aynı veri bölmelerinde karşılaştırıldı.

Değerlendirmede aynı bölmeler kullanıldı: tabakalı 5 kat, klasik modellerde 10, derin modellerde 3 tekrar. Her test katında iki sağlam görüntü bulunur. Model seçimi ve veri artırma yalnız eğitim kısmında yapılır; test görüntüleri değiştirilmez. Temel ölçüler ROC-AUC, dengeli doğruluk ve MCC'dir. Tek başına doğruluk yanıltıcıdır: her görüntüye DEHB diyen yöntem bile bu veri setinde %79,6 doğruluk alır.

# 3. Gerçekleştirilen çalışmanın görselleri

![Şekil 1. Sentetik örnekle arayüz. Gerçek çocuk çizimi kullanılmadı.](fig/arayuz_1.png)

# 4. Testler ve ilk sonuçlar

| Deney | Ne kullanıyor | ROC-AUC | Dengeli doğruluk |
|---|---|---:|---:|
| K0 | Herkese DEHB diyen referans | 0,49 | 0,50 |
| K1 | Tam sayfanın genel fotoğraf istatistikleri | 0,95 | 0,88 |
| K2 | Saat bölgesi kapatılmış sayfa | 0,74 | 0,66 |
| H1 | Geometri ve doku + lojistik regresyon | 0,63 | 0,59 |
| H4 | Aynı öznitelikler + rastgele orman | 0,73 | 0,54 |
| H7 | H1 + A1 artırma | 0,73 | 0,63 |
| F1 | ResNet50 öznitelikleri + lojistik regresyon | 0,63 | 0,56 |
| F5 | DenseNet121 öznitelikleri + lojistik regresyon | 0,79 | 0,66 |
| F6 | EfficientNet-B0 öznitelikleri + lojistik regresyon | 0,74 | 0,66 |
| T2 | MobileNetV2 son bloklarında ince ayar | 0,65 | 0,56 |
| Y1a | Danışman yönteminin tekrar denemesi | 0,48 | 0,50 |
| Y2 | Kırpılmış saatle YOLO11 sınıflandırması | 0,63 | 0,53 |
| Y3 | Tam sayfayla YOLO11 sınıflandırması | 0,78 | 0,62 |
| E1 | H1, F1 ve Y2 tahminlerinin ortalaması | 0,67 | 0,55 |

Değerler, tekrarların ortalamasıdır ve iki ondalığa yuvarlanmıştır. H1, F1 ve Y2 sonuçlar görülmeden önce ana karşılaştırmalar olarak belirlenmişti. H7, artırmanın H1'e göre etkisini; F5 ve F6, görüntü ağı seçiminin etkisini gösterir. F5 ek model karşılaştırmasında en yüksek saat AUC değerini aldı. Buna karşılık Y3'ün tam sayfada Y2'den yüksek çıkması, saat dışı ipuçlarının öğrenilmiş olabileceğiyle uyumludur. Topluluk modeli E1 de tek başına F5'i geçmedi. Y1a'nın düşük sonucu, danışmanın el yazısı çalışmasının sonucuyla doğrudan karşılaştırılamaz; burada görev ve veri farklıdır.

En önemli denetim K1'dir: saatin geometrisini çözümlemeden yalnızca sayfanın parlaklık, renk, keskinlik gibi genel özellikleriyle AUC 0,95'e ulaştı. Saatin tamamen kapatıldığı K2 de AUC 0,74 aldı. Yalnızca 03.01.2022 oturumundaki görüntülerle yapılan ek analizde K1 AUC 0,91 düzeyinde kaldı. Bu, farkın yalnız çekim gününden ibaret olmadığını; ışık, kâğıt veya sayfa düzeni gibi etkenlerin de rol oynayabileceğini gösteriyor. Mevcut karşılaştırmada hiçbir saat kolu kontrol modellerini geçme koşulunu karşılamadı.

# 5. Karşılaşılan sorunlar

En büyük sorun az ve dengesiz veri ile çekim koşullarının sınıflarla karışmasıdır. 39 DEHB fotoğrafının tamamı 03.01.2022'de, sağlamların beşi o gün, beşi 09.03.2022'de çekildi. Bu yüzden daha yüksek bir model skoru tek başına saatten öğrenme kanıtı değildir. Sabit bir küçük test kümesi yerine tekrarlı katlı doğrulama ve kontrol modelleri kullanıldı. Kişi kimliği bulunmadığından aynı çocuğa ait başka çizimler olup olmadığı danışmandan doğrulanmalıdır.

# 6. Mühendislik ve etik yaklaşım

Ham dosyalar değiştirilmedi; veri bütünlüğü dosya özetleriyle denetlendi. Test katının bilgisi eğitim adımlarına verilmedi. Sonuçlar kayıtlı tahmin dosyalarından üretildi. Geçersiz veya bulunamayan saat için arayüz skor yerine “analiz edilemedi” döndürür. Gerçek çocuk çizimleri raporda gösterilmedi. Bu prototip klinik doğrulamadan geçmemiştir ve uzman değerlendirmesini destekleme amacıyla ele alınmaktadır.

# 7. Değişiklik yönetimi

İlk proje tanımındaki görüntü işleme kapsamı, makine öğrenmesiyle sınıflandırma ve danışmanın YOLO11 yaklaşımını karşılaştıracak şekilde genişletildi. Yöntem kararları, deney listesi ve uygulama planı ayrı dosyalarda izleniyor. Ana modeller, sonuçlar görülmeden önce seçildi; sonraki denemeler bu seçimi geriye dönük değiştirmiyor.

# 8. Sonraki adımlar

Ön işleme ve saat bulma seçeneklerinin kalan karşılaştırmaları tamamlanacak. Modellerin gerçekten saatin içeriğine dayanıp dayanmadığı, açıklanabilirlik ve hata analiziyle incelenecek. Ardından uygun yöntem arayüze bağlanacak. En önemli veri ihtiyacı, iki sınıftan aynı çekim koşullarında toplanmış ek çizimlerdir. Danışmandan kişi kimliği, yaş bilgisi ve aynı çocuğun birden fazla çizimi olup olmadığı sorulacaktır.

# 9. Seçilmiş kaynaklar

1. Yıldız Budak Ö, Adak MF, Sarıgedik E. A Novel Approach to ADHD Detection Using Handwriting and Image Processing. ICHORA, 2025. doi:10.1109/ICHORA65333.2025.11017072.
2. Ghanizadeh A, Safavi S, Berk M. Clock face drawing test performance in children with ADHD. Basic and Clinical Neuroscience, 2013.
3. Kibby MY, Cohen MJ, Hynd GW. Clock face drawing in children with attention-deficit/hyperactivity disorder. Archives of Clinical Neuropsychology, 2002.
4. Amini S ve ark. An AI-assisted method for dementia detection using images from the clock drawing test. Journal of Alzheimer's Disease, 2021. doi:10.3233/JAD-210299.
5. Vabalas A ve ark. Machine learning algorithm validation with a limited sample size. PLoS ONE, 2019. doi:10.1371/journal.pone.0224365.
6. Geirhos R ve ark. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2020.
