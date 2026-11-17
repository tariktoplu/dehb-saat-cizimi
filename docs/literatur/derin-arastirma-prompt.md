# Derin Araştırma Prompt'u — Saat Çizimi (CDT) Görüntü Analizi, DEHB / Dikkat Eksikliği

> Kullanım: Aşağıdaki "PROMPT" bölümünün tamamını web derin araştırma özelliğine yapıştır.
> Veri setinden hiçbir satır/görüntü bu prompt'a girmez; yalnızca literatür taranır.
> Çıktıyı `docs/literatur/ciktilar/` altına kaydet (bkz. plan Görev 2).

## Ön tarama notları (kabataslak web sorgularından, 2026-10-29)

Bunlar **başlangıç ipuçlarıdır**; arama özetlerinden alındı, tam metinle doğrulanmadı.
Derin araştırma bunları doğrulamak ve genişletmek zorundadır.

| İpucu | Not |
|---|---|
| DEHB + saat çizimi + derin öğrenme | Doğrudan çalışma bulunamadı. Bir YÖK tez özeti (tezara.org/theses/1019039) DEHB için CV tabanlı CDT analizini kavramsal olarak öneriyor, sınıflandırma sonucu yok. **Ana boşluk bu.** |
| Sato vd. 2022, Front. Neurol. (doi 10.3389/fneur.2022.896403) | NHATS, >40.000 görüntü, CNN; yürütücü işlev düşüşü için ~%90 dengeli doğruluk. |
| Chen vd. 2020, Sci. Rep. (PMC7704614) | VGG16 / ResNet-152 / DenseNet-121 karşılaştırması, 1.315 kişi. |
| Park & Lee 2021, Sensors | U-Net segmentasyon + rakam sınıflandırıcı, mobil uygulama hattı. |
| Souillard-Mandar vd. 2016, Mach. Learn. (arXiv 1606.07163) | Dijital kalem (dCDT), yorumlanabilir ML, kinematik öznitelikler. |
| Clouston vd. / Handzlik vd. (PMC10201210) | 7.109 taranmış CDT; kontur/rakam/ibre ayrı skorlama. |
| ADDI Alzheimer's challenge, Clock Decomposition Challenge (AICrowd) | Etiketli CDT veri yarışmaları; erişim durumu belirsiz. |
| SIU 2018 "Digital recognition and evaluation of the clock drawing test" | Türkçe/Türkiye kaynaklı, IEEE. |
| Açık veri | Kaggle/GitHub'da doğrudan indirilebilir CDT seti **bulunamadı**. NHATS başvuru gerektirir. |

## PROMPT

```
Rol: Biyomedikal görüntü işleme ve makine öğrenmesi alanında literatür tarayan bir araştırma
analistisin. Bir bilgisayar mühendisliği tasarım projesi için sistematik, kaynaklı, doğrulanabilir
bir literatür taraması hazırlayacaksın. Rapor dili Türkçe; makale başlıkları, yöntem/model adları
ve DOI'ler orijinal dilinde kalsın.

PROJE BAĞLAMI
Proje: "Saat Çizimlerinin Görüntü İşleme ile Analizi". Bireylerin çizdiği saat resimleri (Clock
Drawing Test, CDT) taranmış/fotoğraflanmış görüntü olarak işlenecek. Sayıların yerleşimi,
eksik/fazla rakam, kontur (daire) kalitesi ve akrep-yelkovan konumu gibi özelliklerden dikkat
eksikliği / DEHB ile ilişkili bulguları özetleyen ve uzman değerlendirmesini destekleyen bir
sistem geliştirilecek. Sistem tanı koymaz; karar destek aracıdır. Eğitim aşamasında etiketli bir
görüntü veri seti kullanılacak (etiket türü henüz kesin değil: DEHB/kontrol ikili sınıfı VEYA
klinik CDT skoru olabilir). Veri küçük/orta ölçekli olabilir (yüzler–birkaç bin görüntü).

ÖNEMLİ ARAŞTIRMA GERÇEĞİ
Ön taramada DEHB'ye özel saat-çizimi + derin öğrenme çalışması bulunamadı; literatürün çoğu
demans/bilişsel gerileme (NHATS, ADNI, NACC, dCDT) üzerine. Bu yüzden iki katmanda tara:
  (1) DOĞRUDAN: CDT/saat çizimi ile DEHB, dikkat eksikliği, çocuk/ergen yürütücü işlev;
  (2) KOMŞU ALAN (aktarılabilir yöntemler): CDT otomatik skorlama (demans, inme, Parkinson);
      DEHB/yürütücü işlev için diğer çizim ve el yazısı testleri (Rey-Osterrieth, Bender-Gestalt,
      spiral/Archimedes çizimi, Trail Making, el yazısı kinematiği); çocuk çizimi analizi.
Her kaynağı hangi katmandan geldiğiyle etiketle ve doğrudan kanıt ile aktarım çıkarımını AYIRT et.

TARAMA KAPSAMI
- Tarihsel aralık: ağırlık 2016–2026; öncü/klasik çalışmalar için daha eski kaynak serbest.
- Diller: İngilizce ve Türkçe. Türkçe için DergiPark, YÖK Ulusal Tez Merkezi, TR Dizin'e bak.
- Kaynak türleri: hakemli makale, derleme/sistematik derleme, konferans bildirisi, arXiv ön
  baskı (ön baskıyı "hakemsiz" diye işaretle), tez.
- Veritabanları: PubMed, IEEE Xplore, Scopus/Web of Science (erişilebildiği kadar), Google
  Scholar, Semantic Scholar, arXiv, MDPI, Frontiers, Nature/Springer, ScienceDirect, DergiPark.
- Kod/veri: GitHub, Papers with Code, Hugging Face, Kaggle, Zenodo, Figshare, OSF, PhysioNet,
  Mendeley Data, Harvard Dataverse.

ARAMA ANAHTAR KELİMELERİ (genişlet, eşanlamlıları dene)
EN: "clock drawing test" ADHD | "attention deficit" clock drawing children | "clock drawing"
"deep learning" | "clock drawing" "convolutional neural network" | automated scoring clock
drawing | "digital clock drawing" machine learning | clock drawing segmentation U-Net | clock
digit recognition | executive function drawing test computer vision | Rey-Osterrieth complex
figure deep learning | spiral drawing ADHD machine learning | handwriting kinematics ADHD |
pediatric drawing test automated analysis | explainable AI clock drawing | Grad-CAM clock drawing
| small dataset medical image transfer learning | clock drawing test Turkish normative children
TR: saat çizme testi DEHB | dikkat eksikliği hiperaktivite çizim testi görüntü işleme | saat
çizim testi otomatik değerlendirme | çocuklarda saat çizme testi norm çalışması

ÇIKARILACAK İÇERİK (her bölüm ayrı başlık; bölümler arası çapraz atıf ver)
A. BULGULAR: Her çalışmada sonuç (doğruluk, F1, AUC, duyarlılık/özgüllük vb.), örneklem
   büyüklüğü ve popülasyon (yaş, tanı grubu), DEHB ile CDT özellikleri arasındaki ilişkiler
   (hangi çizim hatası DEHB ile ilişkili: rakam yerleşimi, ibre hataları, planlama hatası,
   perseverasyon vb.), çelişen bulgular.
B. YÖNTEMLER VE MODELLER: Kullanılan model aileleri ve tam mimari adları (ör. VGG, ResNet,
   DenseNet, EfficientNet, ConvNeXt, ViT, U-Net, YOLO, klasik CV: Hough, kontur analizi,
   şablon eşleme; klasik ML: SVM, RF, XGBoost/LightGBM), girdi temsili (ham görüntü, bileşen
   segmentleri, el yapımı öznitelikler, kalem yörüngesi), tek-aşamalı vs çok-aşamalı hatlar
   (önce bileşen ayrıştırma sonra skorlama).
C. OPTİMİZASYON TEKNİKLERİ: Hiperparametre arama (Optuna/Bayes/grid), veri artırma (hangi
   dönüşümler; saat çizimi için hangileri anlamı bozar — ör. çevirme/döndürme), transfer
   öğrenme ve ince ayar stratejileri, kayıp fonksiyonları (focal, ağırlıklı BCE), sınıf
   dengesizliği yöntemleri, öğrenme oranı çizelgeleri, erken durdurma, regülarizasyon,
   topluluk (ensemble), kalibrasyon, test-zamanı artırma, kendi-kendine denetimli ön eğitim.
D. ALGORİTMALAR VE GÖRÜNTÜ İŞLEME: Ön işleme (ikilileştirme, gürültü giderme, eğrilik/eğim
   düzeltme, kırpma, ölçekleme), bileşen bölütleme, rakam tanıma (MNIST tarzı/OCR), ibre açısı
   çıkarımı, öznitelik mühendisliği (simetri, rakam aralığı, merkez sapması vb.). Formülleri
   veya hesaplama tariflerini mümkünse ver.
E. VERİ SETLERİ: Ad, boyut, popülasyon, etiket türü, erişim koşulu/lisans, indirme bağlantısı,
   kullanılabilirlik (açık/başvuru gerekli/kapalı). Açıkça indirilebilir olanları ayrı listele.
F. DEĞERLENDİRME PROTOKOLLERİ: Hangi metrikler, split stratejisi (kişi-düzeyi ayrım var mı?),
   çapraz doğrulama türü, harici doğrulama, sızıntı riskleri, istatistiksel testler, yaş/
   cinsiyet karıştırıcıları (confounder) nasıl ele alınmış.
G. AÇIKLANABİLİRLİK VE KLİNİK KULLANIM: Grad-CAM/SHAP kullanımı, uzman uyumu, karar destek
   çerçeveleme, etik/KVKK/GDPR notları, tanı koymayan araç dili.
H. BOŞLUKLAR VE FIRSATLAR: Literatürde cevapsız kalan sorular; küçük veriyle DEHB-CDT için
   en savunulabilir yöntem önerileri (en fazla 5 madde, gerekçeli).

ÇIKTI BİÇİMİ
1. Yönetici özeti (en fazla 300 kelime): doğrudan kanıtın gücü, aktarım stratejisi, öneri.
2. Bölüm A–H, her biri kaynak numaralarıyla.
3. MAKALE MATRİSİ — tek markdown tablosu, her kaynak için bir satır, sütunlar:
   no | yazar-yıl | başlık | DOI/URL | katman (doğrudan/komşu) | popülasyon | n | görev | girdi
   | yöntem/model | optimizasyon/artırma | metrikler ve değerler | split/doğrulama | veri
   erişimi | sınırlılık | güvenilirlik (hakemli/ön baskı)
4. VERİ SETİ TABLOSU (Bölüm E için ayrı tablo).
5. KAYNAKÇA: numaralı, DOI'li. Okunamayan/yalnızca özetine ulaşılan kaynakları "yalnızca
   özet" diye işaretle.

KALİTE KURALLARI
- Uydurma kaynak, DOI veya sayı YASAK. Doğrulayamadığın bilgiyi "doğrulanamadı" yaz.
- Her sayısal sonuç bir kaynağa bağlı olsun; kaynakta yoksa yazma.
- Doğrudan DEHB kanıtı yoksa bunu açıkça belirt; komşu alan sonuçlarını DEHB sonucu gibi sunma.
- Çelişen bulguları gizleme; her ikisini ver ve olası nedeni yaz.
- Ön baskı ve hakemli yayını ayır. Aynı veri setinin birden çok makalede tekrarını belirt.
- Ulaştığın kaynak sayısını ve taradığın veritabanlarını raporun sonunda listele.
- Tanı koyma veya klinik başarı iddiası kullanma; "karar destek" dili kullan.
```

## Sonraki adım

Çıktı geldikten sonra plan Görev 2: makale matrisini CSV'ye çevir, bölüm A–H'yi
`docs/literatur/ciktilar/` altında ayrı dosyalara böl, 2. ara rapora hazırla.
