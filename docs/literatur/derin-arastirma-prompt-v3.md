# Derin Araştırma Prompt'u v3: Görüntüden Sınıflandırma Odaklı

**v2'den farkı:** v2 konuyu geniş taradı. Gelen 54 kaynağın yaklaşık yarısı görüntü işleme yapmıyordu: elle klinik puanlama, tablet/kalem hız-basınç verisi ya da genel yöntem makaleleriydi. v3 yalnızca **statik çizim veya el yazısı görüntüsünden (tarama/fotoğraf) otomatik sınıflandırma yapan** çalışmaları istiyor ve her makaleden teknik ayrıntı çıkarılmasını zorunlu tutuyor.

**Kullanım:** Aşağıdaki PROMPT bloğunun tamamını kopyalayıp derin araştırma aracına (Gemini Deep Research, ChatGPT Deep Research vb.) ver. Çıktıyı `docs/ciktilar/` altına kaydet.

---

## PROMPT

### ROL
Tıbbi görüntü analizi ve el yazısı/çizim görüntüsü sınıflandırması konusunda uzman bir araştırmacısın. Görevin, aşağıda tanımlanan problemi doğrudan çözen veya ona en yakın yöntemi kullanan **hakemli makaleleri** bulmak ve her birinden teknik ayrıntıları çıkarmak. Genel bir literatür özeti istemiyorum; uygulanabilir yöntem kataloğu istiyorum.

### PROBLEM TANIMI (bizim verimiz)
- **Görev:** İkili sınıflandırma. DEHB (ADHD) tanılı çocuklar ile tipik gelişen (sağlıklı) çocuklar, **Saat Çizme Testi (Clock Drawing Test, CDT)** görüntüleri üzerinden ayırt edilecek.
- **Veri:** 49 görüntü (39 DEHB, 10 sağlam). Sınıf dengesizliği yaklaşık 4:1.
- **Katılımcılar:** Tümü çocuk. Yaş, cinsiyet ve kişi kimliği bilgisi yok.
- **Görüntü türü:** Kâğıda kalemle çizilmiş saatlerin **cep telefonuyla çekilmiş fotoğrafları**. Işık, gölge, perspektif ve çözünürlük değişken. Sayfada saatin yanında **alakasız yazılar ve hesaplamalar** da var; model yalnızca saate bakmalı.
- **Dijital kalem veya tablet verisi yok.** Zaman, basınç, hız veya vuruş sırası bilgisi yok; yalnızca statik görüntü var.
- **Kısıt:** Açık/harici veri setleri eğitimde kullanılamaz; yalnızca bu 49 görüntü ve bunların veri çoğaltmayla türetilmiş halleri kullanılabilir. (ImageNet ön eğitimli ağırlıkların kullanımı açık soru; bu nedenle hem ön eğitimli hem de ön eğitimsiz/el yapımı öznitelik yaklaşımlarını raporla.)
- **Amaç:** Bu koşullarda hangi ön işleme, veri çoğaltma, model mimarisi, eğitim ayarı ve doğrulama yönteminin kullanılacağına literatüre dayanarak karar vermek.

### DAHİL ETME ÖLÇÜTLERİ (hepsi sağlanmalı)
1. Girdi, **statik bir görüntü**: taranmış ya da fotoğraflanmış kâğıt çizim/el yazısı, veya tablet çiziminin piksel görüntüsü.
2. Çalışma **otomatik sınıflandırma, puanlama veya bölütleme** yapıyor (makine öğrenmesi, derin öğrenme ya da klasik görüntü işleme + sınıflandırıcı).
3. Yöntem bölümü, görüntü üzerinde hangi işlemlerin yapıldığını açıkça anlatıyor.

### HARİÇ TUTMA ÖLÇÜTLERİ
- Yalnızca dijital kalem/tablet **dinamik** verisi (hız, basınç, zaman, vuruş) kullanan çalışmalar. Hem görüntü hem dinamik veri kullanıyorsa dahil et ama görüntü kolunu ayrıca raporla.
- Yalnızca uzmanın elle puanladığı klinik çalışmalar (otomatik sınıflandırma yok).
- EEG, MRI, göz izleme, video, ses, anket gibi çizim dışı modaliteler.
- Görüntü işleme içermeyen genel makine öğrenmesi metodoloji makaleleri.
- Erişilemeyen, yalnızca özeti okunabilen kaynaklar: listeye alabilirsin ama "yalnızca özet" diye işaretle ve teknik alanları uydurma.

### ÖNCELİK KATMANLARI (bu sırayla ara, her katmanı ayrı raporla)
- **K1 (doğrudan):** DEHB + statik çizim/el yazısı görüntüsünden sınıflandırma. Saat çizimi, Rey-Osterrieth figürü, Bender-Gestalt, insan/ev/ağaç çizimi, el yazısı örnekleri, şekil kopyalama vb. Çocuk örneklemleri öncelikli.
- **K2 (yakın, çocuk):** Diğer çocukluk nörogelişimsel durumlarında çizim/el yazısı **görüntüsünden** sınıflandırma: disgrafi, disleksi, otizm (ASD), gelişimsel koordinasyon bozukluğu (DCD), öğrenme güçlüğü.
- **K3 (yakın, görev):** Saat çizimi görüntüsünden sınıflandırma veya puanlama (her yaş: demans, MCI, Parkinson). Diğer nöropsikolojik çizim testleri görüntüleri: Rey figürü, beşgen kopyalama, Bender, statik spiral/dalga çizimi (Parkinson).
- **K4 (veri koşulu):** Az sayıda (n < 200) çizim veya el yazısı görüntüsüyle sınıflandırma; telefon fotoğrafından çizim/belge bölgesi bulma ve kırpma; el çizimi için veri çoğaltma karşılaştırmaları.

### BİZDE ZATEN OLANLAR (tekrar listeleme, yalnızca yeni kaynak getir)
Amini 2021 (J Alzheimers Dis, MobileNetV2), Chen 2020 (Sci Rep, VGG16/ResNet/DenseNet), Sato 2022 (Front Neurol, miniVGG), Youn 2021 (Alz Res Ther), Park & Lee 2021 (Sensors, U-Net), Suermann 2024 (HEALTHINF), Zhang 2023 (arXiv 2305.00063), ASDL 2025 (iEECON), Bone 2025 (DADM, ViT + Crop-Net), Maruta 2022 (Sci Rep, beşgen), Moetesum 2015 (ICDAR, Bender), Andersen 2026 (Rey derlemesi), Mayne 2024 (LNCS), Harbi 2015 (Procedia), Shin 2023 (IEEE Access), Walha 2025 (ISNCC), Ghanizadeh 2013, Kibby 2002, Cohen 2000, Simard 2003, Shorten 2019.

### ARAMA ANAHTAR KELİMELERİ (birleştirerek kullan)
- ADHD / attention deficit hyperactivity disorder / DEHB
- children / pediatric / child
- clock drawing test image / CDT image classification
- handwriting image / offline handwriting / scanned handwriting / handwriting photograph
- drawing image / freehand drawing / figure copying / Rey-Osterrieth complex figure / Bender-Gestalt / human figure drawing / house-tree-person
- dysgraphia / dyslexia / autism / developmental coordination disorder
- convolutional neural network / CNN / transfer learning / vision transformer / deep learning / machine learning / feature extraction / SVM / random forest
- data augmentation / small dataset / few-shot / class imbalance
- smartphone photo / camera-captured / document region detection / cropping / shadow removal / binarization
- Türkçe: DEHB saat çizimi görüntü işleme, el yazısı görüntüsü derin öğrenme, çocuk çizim sınıflandırma

Kaynaklar: PubMed, IEEE Xplore, ScienceDirect, SpringerLink, ACM DL, arXiv, medRxiv, Google Scholar, DergiPark, YÖK Tez Merkezi. Yıl aralığı: 2010–2026, K1 için sınır yok.

### HER MAKALE İÇİN ZORUNLU YÖNTEM KARTI
Her alanı makalenin **tam metninden** doldur. Makalede yoksa "belirtilmemiş" yaz, tahmin etme.

1. **Künye:** yazarlar, yıl, başlık, dergi/konferans, DOI, açık erişim PDF bağlantısı (varsa).
2. **Katman:** K1 / K2 / K3 / K4.
3. **Görev:** sınıflar (ör. DEHB vs kontrol), ikili mi çok sınıflı mı, puanlama mı.
4. **Veri:** görüntü sayısı, kişi sayısı, sınıf dağılımı, yaş aralığı, çizim türü, **yakalama yöntemi** (tarayıcı / telefon kamerası / tablet ekranı), çözünürlük, veri seti açık mı.
5. **Ön işleme:** kırpma veya ilgi bölgesi (ROI) bulma yöntemi, gri tonlama, eşikleme (Otsu/Sauvola vb.), gürültü/gölge giderme, eğiklik düzeltme, yeniden boyutlandırma (giriş boyutu), normalizasyon.
6. **Veri çoğaltma:** her teknik ve **parametre aralığı** (döndürme derecesi, zoom oranı, kaydırma, shear, çevirme kullanıldı mı, elastik, gürültü, parlaklık, mixup/GAN vb.). Çoğaltma bölmeden önce mi sonra mı yapılmış?
7. **Öznitelikler (klasik yöntemse):** hangi el yapımı öznitelikler (geometrik, doku, HOG, LBP, bileşen sayısı vb.).
8. **Model mimarisi:** model adı ve sürümü, katman yapısı, eklenen/çıkarılan katmanlar (GAP, dropout oranı, FC boyutları), aktivasyon.
9. **Transfer öğrenme:** ön eğitim veri seti (ImageNet vb.), dondurulan katmanlar, ince ayar stratejisi.
10. **Eğitim ayarları:** optimizer, öğrenme oranı ve planı, batch, epoch, erken durdurma, kayıp fonksiyonu, düzenlileştirme (weight decay vb.).
11. **Sınıf dengesizliği çözümü:** ağırlıklı kayıp, focal loss, aşırı/az örnekleme, azınlık sınıfını fazla çoğaltma.
12. **Doğrulama:** ayırım türü (sabit test / k-fold / LOOCV / iç içe CV), kişi bazında ayırım yapılmış mı, veri sızıntısı riski var mı.
13. **Sonuçlar:** doğruluk, duyarlılık, özgüllük, F1, AUC, MCC; güven aralığı veya standart sapma varsa ekle.
14. **Açıklanabilirlik:** Grad-CAM, saliency vb.
15. **Kod / veri erişimi:** GitHub bağlantısı.
16. **Bizim veriye uygunluğu (1–5) ve gerekçe:** 49 telefon fotoğrafı, çocuk, alakasız yazılı sayfa koşulunda bu yöntem ne kadar uygulanabilir?
17. **Zayıflıklar:** küçük örneklem, sızıntı, aşırı iyimser sonuç, harici doğrulama yokluğu.

### ÇIKTI BİÇİMİ
1. **Yönetici özeti** (en fazla 1 sayfa): K1'de kaç çalışma bulundu? DEHB + statik çizim görüntüsü literatürü var mı, yoksa açıkça "yok" de.
2. **Arama günlüğü:** hangi veri tabanında hangi sorgu, kaç sonuç, kaç tanesi dahil edildi.
3. **Özet tablo:** her makale bir satır. Sütunlar: katman, yıl, görev, n, yakalama yöntemi, ön işleme, veri çoğaltma, model, optimizer/lr, doğrulama, en iyi sonuç, uygunluk puanı.
4. **Yöntem kartları:** yukarıdaki 17 alan, makale başına bir kart. K1 ve K2 önce gelir.
5. **Sentez tabloları:**
   a. Veri çoğaltma teknikleri × makale (parametre aralıklarıyla).
   b. Model/mimari × makale × sonuç.
   c. Optimizer, öğrenme oranı, batch ve epoch dağılımı.
   d. Küçük veri (n < 200) çalışmalarında doğrulama yöntemleri.
   e. Telefon fotoğrafı veya belge görüntüsünden ROI bulma/kırpma yöntemleri.
6. **Bizim proje için önerilen deney listesi:** her öneri en az bir makaleye bağlansın (kaynak no). En az: bir el yapımı öznitelik + klasik sınıflandırıcı kolu, bir transfer öğrenme kolu, bir veri çoğaltma kombinasyonu ve bir doğrulama protokolü.
7. **İndirme listesi:** her makale için DOI, açık erişim PDF bağlantısı (Unpaywall, PMC, arXiv, yazar sayfası), erişim durumu (açık / ücretli / yalnızca özet).
8. **BibTeX.**

### KALİTE KURALLARI
- Bir makalenin görüntü kullandığını **tam metinden doğrulamadan** dahil etme. Tablet dinamik verisi kullanan çalışmayı görüntü çalışması gibi sunma.
- DOI'yi Crossref veya yayıncı sayfasından doğrula. Uydurma DOI, başlık veya sayı yazma; doğrulayamadıysan "doğrulanamadı" yaz.
- Yetişkin/demans sonuçlarını DEHB sonucu gibi sunma; her zaman katman etiketini (K1–K4) koru.
- Aşırı iyimser sonuçları (ör. ayrımı belirsiz %99 doğruluk) işaretle.
- Bulamadığın şeyi açıkça "bulunamadı" diye yaz; boşluğu komşu alan sonuçlarıyla doldurma.
- Yanıtı Türkçe yaz; teknik terimlerin İngilizcesini parantez içinde ver.
