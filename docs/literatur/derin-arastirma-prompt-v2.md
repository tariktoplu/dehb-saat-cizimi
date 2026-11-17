# Derin Araştırma Prompt'u v2: Çocukların Sayfa Fotoğrafından Saat Çizimini Ayırıp DEHB/Kontrol Sınıflandırması

> Kullanım: "PROMPT" kod bloğunun tamamını derin araştırma aracına (Gemini / ChatGPT / Claude Deep Research) yapıştır.
> Çıktıyı `docs/literatur/ciktilar/ham_cikti_v2.md` olarak kaydet.
> v1 (`derin-arastirma-prompt.md`) tarihçe için duruyor; v2 onun yerine geçer.
> Prompt'ta veri setinden yalnızca toplu sayılar var (görüntü sayısı, sınıf oranı, çekim biçimi). Görüntü, dosya adı veya kimlik yok.

## v1'den farkı (neden yenilendi)

Veri seti 14.11.2026'da geldi; danışman 16.11.2026'da ek kısıtları bildirdi:

| Konu | v1 varsayımı | Gerçek durum |
|---|---|---|
| Veri boyutu | Yüzler–birkaç bin | **49 görüntü: 39 DEHB, 10 sağlam** (~4:1 dengesiz) |
| Görüntü türü | Taranmış, yalnız saat | **Telefon fotoğrafı** (3120×4160, tek cihaz), sayfada saat **dışında yazı ve hesaplamalar** da var |
| Etiket | Belirsiz | İkili: DEHB / sağlam (klasör adı) |
| Popülasyon | Belirsiz | **Çocuk grubu** (danışman). Bireysel yaş, cinsiyet, kimlik yok |
| Dış veri | Açık CDT setleri ön eğitim/harici doğrulama için düşünülüyordu | **Açık kaynak/dış veri kullanılmayacak.** Yalnızca elimizdeki 49 görüntü + veri çoğaltma |
| Danışman talimatı | – | "Sadece saati alıp sınıflandır, veri çoğaltma uygula" |
| Çekim koşulu | – | DEHB'lerin tamamı tek oturumda (03.01.2022 sabah); sağlamların yarısı aynı gün öğlen, yarısı başka gün (09.03.2022 öğleden sonra). Ortalama parlaklık farklı (DEHB ≈138, sağlam ≈131; SD ≈4–5). **Kısayol öğrenme riski** |

Bunun sonucunda literatür eksenleri: (1) çocuklarda DEHB ve saat çizimi, çocuk CDT gelişim normları; (2) sayfadan saat bölgesini bulma/kırpma ve ilgisiz içeriği maskeleme; (3) telefon fotoğrafı normalizasyonu; (4) dış veri olmadan çok küçük ve dengesiz veriyle öğrenme; (5) çizimler için güvenli veri çoğaltma (ana araç); (6) küçük örneklemde geçerli değerlendirme ve kısayol tespiti.

**Açık soru (danışmana teyit):** ImageNet gibi genel amaçlı ön eğitimli model ağırlıkları "dış veri" sayılıyor mu? Prompt her iki durumu da taratıyor.

## Ön tarama ipuçları (doğrulanmamış; araştırma bunları doğrulamalı)

| İpucu | Not |
|---|---|
| DEHB + saat çizimi + derin öğrenme | Doğrudan çalışma bulunamadı. YÖK tez özeti (tezara.org/theses/1019039) kavramsal öneri, sonuç yok. **Ana boşluk.** |
| Sato vd. 2022, Front. Neurol. (10.3389/fneur.2022.896403) | NHATS, >40.000 görüntü, CNN; yürütücü işlev (yöntem referansı; veri kullanılmayacak) |
| Chen vd. 2020, Sci. Rep. (PMC7704614) | VGG16 / ResNet-152 / DenseNet-121, 1.315 kişi |
| Park & Lee 2021, Sensors | U-Net bölütleme + rakam sınıflandırıcı |
| Souillard-Mandar vd. 2016, Mach. Learn. (arXiv 1606.07163) | Dijital kalem dCDT, yorumlanabilir ML |
| Handzlik vd. (PMC10201210) | 7.109 taranmış CDT; kontur/rakam/ibre ayrı skorlama |
| SIU 2018 "Digital recognition and evaluation of the clock drawing test" | Türkiye kaynaklı IEEE bildirisi |
| Geirhos vd. 2020, Nat. Mach. Intell., "Shortcut learning in deep neural networks" | Kısayol öğrenme çerçevesi (model bilgisinden, doğrulanmalı) |
| Varoquaux 2018, NeuroImage, "Cross-validation failure: Small sample sizes lead to large error bars" | Küçük örneklemde CV hata çubukları (model bilgisinden, doğrulanmalı) |

## PROMPT

```
ROL
Biyomedikal görüntü işleme, belge görüntü analizi ve makine öğrenmesi alanlarında sistematik
literatür taraması yapan bir araştırma analistisin. Bir bilgisayar mühendisliği lisans tasarım
projesi için kaynaklı, doğrulanabilir bir tarama ve okunacak makalelerin listesini hazırlayacaksın.
Rapor dili Türkçe; makale başlıkları, yöntem/model adları ve DOI'ler orijinal dilinde kalsın.

PROJE BAĞLAMI
Proje adı: "Saat Çizimlerinin Görüntü İşleme ile Analizi" (Clock Drawing Test, CDT; çocuklarda DEHB).
Amaç, uzman değerlendirmesini destekleyen bir karar destek prototipi. Sistem TANI KOYMAZ.

Elimdeki veri seti (danışmandan geldi):
- 49 renkli fotoğraf: 39'u DEHB tanılı çocuklardan, 10'u sağlıklı çocuklardan. Etiket ikili.
- Katılımcıların hepsi çocuk. Bireysel yaş, cinsiyet ve kişi kimliği bilgisi yok.
- Görüntüler tarayıcıyla değil, tek bir akıllı telefonla çekilmiş kağıt fotoğrafları (yaklaşık
  12 MP). Perspektif, gölge ve ışık farkı var.
- Her sayfada saat çizimi kağıdın yalnızca bir bölümünü kaplıyor. Aynı sayfada saatle ilgisiz
  el yazısı metinler, aritmetik hesaplamalar ve başka test maddeleri de var.
- İki sınıf farklı çekim oturumlarında fotoğraflanmış; sınıflar arasında ortalama parlaklık farkı
  ölçüldü. Model sınıfı çizimden değil çekim koşulundan öğrenebilir.

KESİN KISITLAR (danışman)
- Yalnızca sayfadaki saat çizimi kullanılacak; diğer yazı ve hesaplamalar modele girmeyecek.
- AÇIK KAYNAK VEYA DIŞ VERİ SETİ KULLANILMAYACAK. Eğitim, doğrulama ve test yalnızca bu 49
  görüntüyle yapılacak. Veri miktarı yalnızca veri çoğaltma (data augmentation) ile artırılabilir.
- Dış veriyle ön eğitim, alan uyarlama veya harici doğrulama gerektiren yöntemleri ÖNERME;
  literatürde geçiyorsa "bu projede uygulanamaz (dış veri gerekir)" diye işaretle.
- Genel amaçlı ön eğitimli model ağırlıklarının (ör. ImageNet) kullanımı henüz teyit edilmedi.
  Önerilerde iki senaryoyu ayrı ver: (A) ön eğitimli ağırlık kullanılabilir, (B) hiç dış
  bilgi yok, model sıfırdan veya yalnızca klasik yöntemlerle.

Planlanan hat:
 (1) Sayfa fotoğrafında saat bölgesini bulma ve kırpma; saat dışı içeriği maskeleme.
 (2) Normalizasyon: perspektif düzeltme, gölge/aydınlatma giderme, ikilileştirme, boyut eşitleme.
 (3) Sınıflandırma kolları: (a) el yapımı saat öznitelikleri + klasik ML (SVM, RF, LightGBM,
     lojistik regresyon); (b) kırpılmış saat görüntüsü + küçük CNN veya (senaryo A'da) transfer
     öğrenme; (c) iki aşamalı hat: kontur/rakam/ibre bölütleme → öznitelik → sınıflandırıcı;
     (d) topluluk.
 (4) Veri çoğaltma yalnızca eğitim katında, split'ten sonra; metrikler yalnızca orijinal
     görüntülerde hesaplanır.
 (5) Değerlendirme: tekrarlı tabakalı çapraz doğrulama; F1, MCC, PR-AUC, duyarlılık/özgüllük,
     güven aralığı.
 (6) Açıklanabilirlik (Grad-CAM, SHAP) ve "analiz edilemedi" çıktısı veren bir arayüz.

ARAŞTIRMA SORULARI (önem sırasıyla; her biri raporda ayrı başlık olsun)
S1. Çocuklarda DEHB ve saat çizimi: DEHB'li çocukların CDT performansı tipik gelişim gösteren
    çocuklardan farklı mı? Hangi çizim özellikleri farklılaşıyor (rakam yerleşimi ve aralığı,
    eksik/fazla rakam, ibre konumu ve uzunluğu, planlama, kontur boyutu, perseverasyon, merkez
    sapması)? Hangi puanlama sistemleri çocuklarda kullanılmış (Shulman, Rouleau, Sunderland,
    Cahn, Manos, Freedman, çocuklara uyarlanmış sistemler)? Etki büyüklükleri, DEHB alt tipleri,
    çelişen bulgular. Ayrıca DEHB'li çocuklarda diğer çizim/el yazısı testlerinin (Rey-
    Osterrieth, Bender-Gestalt, spiral, el yazısı) otomatik analizi.
S2. Çocuklarda CDT gelişim normları: Saat çizme becerisi yaşla nasıl değişiyor (hangi yaşta
    kontur, rakam sırası, rakam yerleşimi, ibreler oturuyor)? Türkiye'de veya başka ülkelerde
    çocuk norm çalışmaları. Bireysel yaş bilinmediğinde yaşın karıştırıcı etkisi nasıl
    tartışılmalı?
S3. Sayfadan saat bölgesini çıkarma: CDT otomasyon çalışmalarında saat nasıl kırpılmış (elle mi,
    otomatik mi)? Daire/elips tespiti (Hough Circle Transform, kontur + dairesellik, RANSAC elips
    uydurma), az etiketle veya etiketsiz çalışan yöntemler, belge düzeni analizi, el yazısı
    metin ile çizim/grafik ayrımı (text/graphics separation), metin bölgesi tespiti ile ilgisiz
    yazının maskelenmesi. Saat ile iç içe geçmiş yazılar nasıl ele alınıyor? 49 görüntüde elle
    kırpmanın bilimsel olarak kabul edilebilirliği.
S4. Telefon fotoğrafı ön işleme: sayfa kenarı tespiti ve homografi ile perspektif düzeltme,
    gölge ve düzensiz aydınlatma giderme, adaptif ikilileştirme (Otsu, Sauvola, Niblack),
    kalem izi çıkarma, iskeletleştirme, çözünürlük normalizasyonu. Sınıf başına çekim koşulu
    farkını (parlaklık, renk) ön işlemeyle giderme yöntemleri.
S5. Veri çoğaltma (projenin ana aracı):
    - Çizim, el yazısı ve sketch görüntülerinde kullanılan dönüşümler ve etkileri.
    - CDT'de anlamı bozanlar: yatay/dikey çevirme rakam sırasını ve ibre yönünü tersine çevirir;
      90/180 derece döndürme saati değiştirir. Güvenli parametre aralıkları.
    - Geometrik: küçük döndürme, ölçek, öteleme, perspektif, elastik deformasyon.
    - Kalem/kağıt: kalem kalınlığı (morfolojik genişletme/aşındırma), kontrast/parlaklık,
      bulanıklık, gürültü, JPEG sıkıştırma, kağıt dokusu.
    - Bileşen düzeyi çoğaltma (ör. kontur veya rakamları hafif bozma) ve etiketin korunup
      korunmadığı; programatik sentetik saat üretimi ve gerçek veriye katkısı.
    - GAN/difüzyon ile sentetik çizim: yalnızca 49 görüntüyle eğitilebilir mi, riskleri neler?
    - Mixup/cutmix ve RandAugment/AutoAugment/TrivialAugment'ın çizimlere uygunluğu.
    - Kaç kat çoğaltma yapılmalı; çevrimiçi (her epokta rastgele) ve çevrimdışı (önceden
      üretilmiş) çoğaltma karşılaştırması.
    - Azınlık sınıfı (10 sağlam) için sınıf dengeleyici çoğaltma ile sınıf ağırlıklandırma /
      focal loss karşılaştırması.
    - Çoğaltmanın split'ten önce yapılmasından doğan sızıntıyı (aynı görüntünün kopyaları hem
      eğitimde hem testte) gösteren kaynaklar.
S6. Dış veri olmadan çok küçük ve dengesiz veri (49 görüntü, ~4:1): bu ölçekte hangi yaklaşım
    savunulabilir? El yapımı öznitelik + klasik ML ile derin öğrenmeyi küçük veride karşılaştıran
    çalışmalar; düşük parametreli CNN'ler; senaryo A için katman dondurma ve ön eğitimli ağdan
    öznitelik çıkarıp klasik sınıflandırıcı; few-shot / metrik öğrenme (Siamese, prototypical);
    yalnızca kendi verisiyle kendi kendine denetimli öğrenmenin bu ölçekte anlamı var mı?
S7. Küçük örneklemde değerlendirme: n<100 için tekrarlı tabakalı k-fold, LOOCV, nested CV,
    bootstrap güven aralığı, permütasyon testi; küçük sabit test setinin varyansı. Kısayol
    öğrenme ve karıştırıcı tespiti: yalnızca arka plan veya parlaklıkla eğitilen "kör" model
    denemesi, maskeli/maskesiz karşılaştırma, Grad-CAM ile modelin saate bakıp bakmadığını
    doğrulama.
S8. CDT için kullanılan modeller ve optimizasyon: mimari adları, girdi çözünürlüğü, kayıp
    fonksiyonu (ağırlıklı BCE, focal), öğrenme oranı çizelgesi, erken durdurma, düzenlileştirme,
    hiperparametre arama, kalibrasyon, test zamanı çoğaltma. Küçük veride hangileri gerçekten
    fark yaratmış? (Büyük veri setinde eğitilmiş sonuçlar yöntem referansıdır; veri kullanılmaz.)
S9. Açıklanabilirlik ve karar destek: CDT'de Grad-CAM/SHAP, uzman uyumu, "tanı koymayan araç"
    çerçevelemesi, çocuk verisiyle çalışmada etik ve KVKK/GDPR notları.
S10. Kod: CDT skorlama, saat/daire tespiti, çizim sınıflandırma ve çizim çoğaltma için açık
    kaynak depolar (GitHub, Papers with Code); dil, lisans, son güncelleme, bu projeye uyumu.
    (Kod kullanılabilir, depodaki veri kullanılmaz.)

KANIT KATMANLARI
Ön taramada DEHB'ye özel "saat çizimi + derin öğrenme" çalışması bulunamadı; CDT otomasyon
literatürünün çoğu yetişkinlerde demans ve bilişsel gerileme üzerine. Her kaynağı şu etiketlerden
biriyle işaretle:
  [DOĞRUDAN]  CDT veya çizim testi + DEHB / dikkat eksikliği (özellikle çocuklarda).
  [ÇOCUK-CDT] Çocuklarda CDT gelişimi, normlar, diğer çocuk tanı grupları.
  [CDT-KOMŞU] CDT otomasyonu, yetişkin tanı grupları (demans, MCI, Parkinson, inme).
  [YÖNTEM]    CDT dışı ama bu hatta aktarılabilir yöntem (belge analizi, sketch sınıflandırma,
              küçük veri, çoğaltma, değerlendirme).
Komşu ve yöntem kaynaklarının sonuçlarını DEHB sonucu gibi sunma; aktarım çıkarımını ayrıca yaz.

TARAMA KAPSAMI
- Yıl: ağırlık 2016–2026; klasik/öncü çalışmalar ve çocuk norm çalışmaları için daha eski serbest.
- Dil: İngilizce ve Türkçe (DergiPark, YÖK Ulusal Tez Merkezi, TR Dizin).
- Kaynak türü: hakemli makale, sistematik derleme, konferans bildirisi, tez, arXiv ön baskısı
  (ön baskıyı "hakemsiz" diye işaretle).
- Veritabanları: PubMed, IEEE Xplore, Google Scholar, Semantic Scholar, arXiv, Scopus/WoS
  (erişilebildiği kadar), MDPI, Frontiers, Springer, ScienceDirect, ACM DL, DergiPark.
- Kod: GitHub, Papers with Code, Hugging Face.

ARAMA ANAHTAR KELİMELERİ (genişlet, eşanlamlıları dene)
EN: "clock drawing test" ADHD children | "clock drawing" "attention deficit" | "clock drawing"
executive function children | "clock drawing" developmental norms children | "clock drawing"
pediatric | "clock drawing" "deep learning" | "clock drawing" CNN | automated scoring clock
drawing | clock drawing segmentation | clock digit recognition | "clock drawing" photograph
smartphone | circle detection Hough handwritten | hand-drawn sketch detection document | text
graphics separation handwritten document | document image shadow removal | document binarization
Sauvola | perspective correction document photo | very small dataset image classification |
handcrafted features vs deep learning small dataset | sketch classification augmentation |
handwriting data augmentation elastic | synthetic data augmentation drawings | data augmentation
leakage cross-validation | class imbalance augmentation vs reweighting | shortcut learning medical
imaging confounder | small sample cross-validation error bars | Rey-Osterrieth deep learning |
handwriting ADHD children machine learning | Grad-CAM clock drawing
TR: saat çizme testi DEHB çocuk | saat çizim testi dikkat eksikliği | çocuklarda saat çizme testi
norm | saat çizme testi otomatik puanlama | çizim testi görüntü işleme DEHB

ÇIKTI BİÇİMİ
1. Yönetici özeti (en fazla 300 kelime): çocuklarda doğrudan DEHB kanıtının gücü; dış veri
   kullanmadan, 49 görüntülük, dengesiz, telefon fotoğrafı veriyle en savunulabilir hat; en
   büyük üç risk.
2. S1–S10 bölümleri; her iddia kaynak numarasıyla. Bir soru için kaynak bulunamazsa
   "kaynak bulunamadı" yaz, doldurmak için uydurma.
3. ÖNERİLEN HAT (en fazla 1 sayfa, senaryo A ve B ayrı): saat kırpma yöntemi, ön işleme
   adımları, çoğaltma tablosu (dönüşüm | parametre aralığı | dayanak kaynak | anlamı bozar mı |
   uygulama sırası), sınıflandırıcı kolları, değerlendirme protokolü. Her madde bir kaynağa
   bağlı olsun.
4. OKUMA LİSTESİ: Bu proje için ilk okunması gereken 15 kaynak, öncelik sırasıyla. Her biri için:
   künye, DOI/URL, açık erişim PDF bağlantısı (varsa), katman etiketi, hangi soruyu (S1–S10)
   yanıtladığı, 2 cümlelik "neden okumalıyım".
5. MAKALE MATRİSİ (tek markdown tablosu, her kaynak bir satır):
   no | yazar-yıl | başlık | DOI/URL | katman | soru(lar) | popülasyon (yaş aralığı) | n | görev
   | girdi (ham sayfa / kırpılmış saat / bileşen / kalem yörüngesi) | yöntem/model | çoğaltma |
   optimizasyon | metrik ve değerler | split/doğrulama (kişi düzeyi mi?) | dış veri gerekir mi |
   sınırlılık | hakemli/ön baskı | bu projeye uygulanabilirlik (yüksek/orta/düşük + neden) |
   bilgi kaynağı (tam metin / yalnızca özet) | tam metin erişimi (açık PDF bağlantısı / ücretli)
5b. YÖNTEM KARTLARI: Okuma listesindeki 15 kaynağın her biri için ayrı bir kart, tam metinden:
   - Ön işleme adımları (sırayla, parametreleriyle)
   - Saat/bileşen bölütleme veya kırpma yöntemi
   - Çıkarılan öznitelikler (liste; formül veya tarif varsa ver)
   - Model/mimari (tam adı, katman/dondurma, girdi boyutu, ön eğitim kaynağı)
   - Eğitim ayarları (kayıp, optimizer, öğrenme oranı, epok, batch, erken durdurma)
   - Veri çoğaltma (dönüşümler ve parametreleri)
   - Sınıf dengesizliği çözümü
   - Split ve doğrulama protokolü
   - Sonuçlar (metrik = değer, hangi tabloda/şekilde)
   - Kod/veri bağlantısı
   - Bu projede aynen uygulanabilir mi, neyi değiştirmek gerekir
   Tam metne erişemediysen kartın başına "YALNIZCA ÖZET" yaz ve özette olmayan alanlara
   "özette yok" yaz; tahmin etme.
6. VERİ SETİ BAĞLAMI (yalnızca karşılaştırma için, eğitimde kullanılmayacak): literatürdeki
   çocuk ve DEHB çizim çalışmalarının örneklem boyutları ve sınıf oranları; bizim 49 görüntünün
   bu aralıkta nereye düştüğü.
7. KOD TABLOSU: depo | ne yapıyor | dil/çerçeve | lisans | son güncelleme | bağlı makale
8. KAYNAKÇA: numaralı, DOI'li. Yalnızca özetine ulaşılan kaynakları "yalnızca özet" diye işaretle.
8b. İNDİRME LİSTESİ: Tüm kaynaklar için yasal tam metin bağlantıları (arXiv, PubMed Central,
   yayıncının açık erişim sayfası, yazar sayfası, kurumsal arşiv, YÖK Tez). Açık sürüm yoksa
   "ücretli, kütüphane erişimi gerekir" yaz. Ardından tüm kaynakların BibTeX kayıtlarını tek
   bir kod bloğunda ver (Zotero'ya aktarmak için).
9. Tarama dökümü: taranan veritabanları, kullanılan sorgular, bulunan ve elenen kaynak sayısı.

KALİTE KURALLARI
- Uydurma kaynak, yazar, DOI veya sayı yasak. Doğrulayamadığın bilgiye "doğrulanamadı" yaz.
- Her sayısal sonuç bir kaynağa bağlı olsun; kaynakta yoksa yazma.
- Doğrudan DEHB kanıtı yoksa bunu açıkça söyle. Yetişkin demans CDT sonuçlarını çocuk DEHB
  sonucu gibi sunma.
- Dış veri gerektiren her yöntemi "bu projede uygulanamaz" diye işaretle; önerilen hatta koyma.
- Çelişen bulguları gizleme; ikisini de ver ve olası nedeni yaz.
- Büyük veri setinde (binlerce görüntü) elde edilmiş performans sayılarının 49 görüntülük
  veriye taşınamayacağını hatırla; öneri yaparken veri ölçeğini dikkate al.
- En az 30 doğrulanmış kaynak hedefle; DOĞRUDAN katmanda az kaynak çıkması normaldir.
- Tanı koyma veya klinik başarı iddiası kullanma; "karar destek" dili kullan.
```

## Sonraki adım

Çıktı gelince: okuma listesindeki 15 kaynağın DOI'sini aç ve başlık/yıl/sonuç eşleşmesini kontrol et (plan Görev 1, Step 3). Eşleşme 15'te 13'ün altındaysa S1–S5 ve S6–S10'u iki ayrı koşuya böl. Matrisi `docs/literatur/makale_matrisi.csv`'ye çevir (plan Görev 2).
