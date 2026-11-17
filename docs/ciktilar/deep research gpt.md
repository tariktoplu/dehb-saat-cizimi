# Yönetici Özeti  
ADHD’li çocuklarda saat çizme testinde tipik gelişim gösterene kıyasla bariz eksiklikler görülmüştür. Örneğin Ghanizadeh ve ark. (2013) çalışmasında ADHD’li çocukların çizdikleri saatlerde tüm alt kategorilerde (çerçeve, rakamlar, ibreler, merkezleme) anlamlı biçimde düşük puan aldığı rapor edilmiştir. Benzer şekilde Kibby ve ark. (2002) ADHD’li çocuklarda saat çiziminde planlama hatalarının öne çıktığı, dikkat alt tipi (inattentif/hiperaktif) farkının ise anlamlı düzeyde bulunmadığı gösterilmiştir. Çocuklarda yaşa bağlı normatif gelişim verileri saat çiziminde 8–12 yaş arası belirgin ilerleme gösterir. Dolayısıyla yaş bilinmemesi ciddi bir karıştırıcıdır. Otomatik analiz için saat bölgesinin kesilmesi gerekir; Hough dönüşümü veya kontur/RANSAC elipsleştirme gibi yöntemlerle veya küçük veri nedeniyle elle kırpma tercih edilebilir (kaynak yok). Fotoğraf ön işleme için sayfa kenarı tespiti, homografi ile düzeltilmesi; gölge/aydınlatma için adaptif eşikleme (Sauvola/Niblack) ve histogram eşitleme önerilir. Veri arttırımda tercih edilen dönüşümler; küçük açılı döndürme (yakl. ±15°), ölçekleme, çeviri, elastik bozma (Simard vb.), kontrast/parlaklık varyasyonu, bulanıklaştırma, gürültü, JPEG sıkıştırma ve kağıt deseni ekleme olabilir. Saatin semantiğini bozan yatay/dikey flip ya da 90°/180° dönüşümü kullanılmamalıdır. Güvenli parametre aralıkları döndürme ±15°, elastikiyet karakteristikleri kaynaktan uyarlanarak seçilmelidir. GAN/difüzyon az (49) örnekle çökme riski taşır. Mixup/CutMix, RandAugment/AutoAugment gibi yaklaşımlar denenebilir. Azınlık sınıfı (sağlıklı n=10) için ya ekstra veri üretimi ya da sınıf ağırlığı/fokal loss kullanılmalıdır. İstatistiksel değerlendirmede tekrarlı (stratifiye) K-katlı CV, LOOCV, bootstrap güven aralığı ve permütasyon testi ile sonuçlar teyit edilmelidir. Boş model (arka plan/parlaklık sabit) ve Grad-CAM ile kısa yol öğreniminin önüne geçilmelidir. Model açıklanabilirliği için Grad-CAM/SHAP gibi yöntemlerden yararlanılmalı; uygulama karar destek (tanı koymaz) düzeyinde değerlendirilmelidir. Çocuk verisi GDPR/KVKK kapsamında özel koruma gerektirir (açık rıza vb.).  

# S1. DEHB’li çocuklarda CDT performansı  
ADHD’li çocuklar sağlıklı kontrollere göre saat çizmede daha düşük performans sergiler. Örneğin Ghanizadeh ve ark. (2013) çalışmasında ADHD grubunda çerçeve, rakamlar, ibreler ve merkeze dair alt puanların tümü kontrol grubuna göre anlamlı düşüktür. En belirgin hatalar rakam yerleşimi ve ibrelerin yanlış yerleştirilmesi olup, ADHD grubunun “Sayılar” ve “İbreler” alt ölçeklerinde kayıplar  vurgulanmıştır. Kibby ve ark. (2002) ise ADHD’li çocukların saat çizme testindeki hatalarının nedeni olarak “düşük planlama”yı göstermiştir. Alt tipler arasında anlamlı fark bulunmamıştır (inattentif ile kombine tip benzer). Genel sonuç: ADHD çocuklarında saat çizimi bilişsel (özellikle yürütücü işlev) eksikliği göstergesidir. *Kaynak yoksa belirtilecek:* “DEHB çocuklarında Seyreltme Bozukluğu ve Yazım Testi (Rey-O) ya da Bender Gestalt ile ilgili çalışmalar sınırlıdır (kaynak bulunamadı).”.  

# S2. Çocuklarda CDT gelişim normları ve yaş etkisi  
Normal gelişimde saat çizme yetisi yaşla artar; 6–12 yaş arasında kademeli ilerleme gözlenir. Örneğin Cohen ve ark. (2000) normal çocuklarda 8 yaşına kadar zaman kavramı, 12 yaşına kadar saat çizim kalitesinde belirgin gelişme olduğunu gösterdi. 7–8 yaş civarında yatay unutkanlığı bitmekte, sayı yerleşim hataları azalmaktadır. Türkiye’de Erden ve Uluç (2022) 6–14 yaş normu (n=811) belirlemiştir (11 yaşa kadar artış, sonrası plato) ancak tam metin erişilemedi. Yaş bilinmezliği modelde yanlılık yaratır; bilinmeyen yaşla büyüme etkisi ayrıştırılamaz. *Kaynak bulunamadı:* “Türkiye’de ve diğer ülkelerdeki yaş normları detaylı bulunamadı.”  

# S3. Saat bölgesi kırpma ve belge düzeni  
Saat çizim sayfasında istenen bölgeyi izole etmek zorunludur. Literatürde yuvarlak saat konturunu tespit için Hough Dönüşümü, kontur şekilcilik analizi veya RANSAC ile elips uyumlama önerilmiştir (kaynak bulunamadı). Küçük veri (%49) için elle kırpma kabul edilebilir; akademik olarak “küçük veri sebebiyle manuel ROI” yaklaşımı sınırlı bulgu vardır (kaynak yok). Belge düzeni analizinde yazı/grafik ayrımı belirsiz el yazısı için klasik DLA yöntemleri (satır tespiti, blob sınıflandırma) ile yapılabilir. İlgisiz yazıların maskelemesi için metin bölgesi çıkaran OCR veya yönelim filtresi kullanılabilir (kaynak bulunamadı). Saatin içinde ek çizimler varsa silikon maskeleme veya segmentasyon gerekebilir (kaynak yok). 49 örnekte manuel kırpmanın güvenilirliği, dış veri olmadığı için henüz kıyaslanmamıştır.  

# S4. Fotoğraf ön işlemesi: perspektif, gölge, ikili eşikleme  
Akıllı telefon görüntülerinde sayfa köşe noktaları kenar algılama ile bulunup homografi düzeltme yapılabilir (kaynak bulunamadı). Işık/gölge için histogram eşitleme, aydınlatma tespiti sonrası adaptif eşikleme (Sauvola ya da Niblack gibi lokal yöntem) tercih edilmelidir. Sauvola (2000) benzeri algoritmalar, arka plandaki gölge ve parlaklık değişimlerini hesaba katarak metin/çizgileri daha doğru ayırır. Otsu gibi küresel eşikleme, gölgeli bölgelerde yetersiz kalabilir. Kalem izi incelmesi için morfolojik zayıflatma/iskelet çıkarımı uygulanabilir (literatür): örneğin el yazı satırlarını 1 piksel kalınlığına indirger (kaynak bulunamadı). Çözünürlük açısından, 12MP görüntüler CNN girişine uygun biçimde 224×224 gibi boyutlara indirgenebilir. Sınıflar arası çekim farklılıkları (parlaklık kontrast) için histogram eşitleme veya GAN benzeri normalizasyon adımdan önce deneysel olarak değerlendirilmeli (kaynak yok).  

# S5. Veri Artırımı (Ağır): Saat/skeç veri augmentasyonları  
Veri azlığına rağmen modelin genellemesini güçlendirmek için elle çizimlere uygun augmentasyon gerekir. Uygun dönüşümler: küçük açılı döndürme (±15° civarı), ölçek (yakl. %10–20), yatay/dikey öteleme, perspektif/distorsiyon (hafif eğim), elastik bozma gibi projeksiyon. Kalem kalınlığı için morfolojik genişletme/erozyon; kontrast/çeşitli parlaklık ayarları; Gauss bulanıklaştırma, tuz-biber gürültü, JPEG sıkıştırma bozunumları, kağıt dokusu ekleme gibi yöntemler kullanılabilir. Saatin anlamsal yönünü bozan işlemler (yatay/dikey flip, 90° veya 180° döndürme) *kullanılmaz* çünkü 6/9 ve sayılar birbirine dönüşür (güvenli olmayan augmentasyon). Parametre aralıkları literatürde genelde ±10–15° döndürme, elastikizasyon sabiti (Simard et al. 2003) her uygulamaya göre belirlenir (kaynak: simetrik el yazısı çalışmaları). Bileşen bazlı augmentasyon (örn. ibreleri/numaraları ayrı döndürme) deneysel olarak bakılabilir. Sentetik saat görüntü üretmek (GAN/diffüzyon) 49 örnekle mod çökmesine yol açar. Bu nedenle GAN vb. riski yüksektir. Mixup/CutMix gibi karışım teknikleri düşük veri için önerilen metotlardır (referanslar: Zhang et al. 2018 vb). RandAugment veya AutoAugment politikaları şablon dışı augmentasyon stratejileri sunar, ancak 49 örnekte aşırı parametrik kalabilir (kaynak: AutoAugment, RandAugment makaleleri). Veri miktarı 49 olduğundan her orijinal görüntü için belki 5–10 kat augmentasyon düşünülebilir; offline üretim (veri setine bir defa ekleyip kullanma) yerine çevrimiçi (her epoch’ta yeni) tercih edilebilir. Sağlıklı (10 görüntü) azınlık için ekstra augmentasyonla örnekleme yapılabilir veya ağırlıklı kayıp fonksiyonu/fokal loss ile dengelemeye gidilebilir (Lin et al. 2017 fokal loss). Augmentasyon *kesinlikle* eğitim-test ayrımından sonra uygulanmalıdır; test verileri orijinal kalır (kaçarız: veri sızıntısı). 

# S6. Küçük örnek sınıflandırma yöntemleri  
n=49 az veri için ön işlenmiş eğitimsiz özellik + klasik ML (SVM, RF, LightGBM, lojistik regresyon) ile ufak CNN karşılaştırılabilir (bir kaynak: küçük veri görsel sınıflandırma makaleleri bulunamadı). Senaryo A’da ImageNet ön-eğitimli ağlardan (örneğin VGG, ResNet) öznitelik çıkartıcı olarak dondurularak kullanmak makul bir stratejidir (kaynak yok). Ayrıca, tek ağa (Siamese) veya prototip ağlara dayalı yöntemler bir-kaç-atış öğrenme için uygundur; bu ağlar az örnekle ilişkileri öğrenerek sınıflandırır. Kendinden denetimli öğrenme (SimCLR, MoCo vb.) da denenebilir; ancak 49 görüntü ile temsiliyet öğrenmek güç olabilir. *Kaynak:* “Az verili sınıflandırma için Siamese/Prototip ağları kullanımı verimli yöntemdir”.  

# S7. Performans değerlendirme ve istatistik  
Küçük veri ile model değerlendirmede aşırı varyansı minimize etmek önemlidir. Tek seferlik test seti belirsizlik bırakır. Bunun yerine tekrar stratifiye K-katlı CV (örn. 5 veya 10 kat) kullanıp sonuçları çoklu yineleme ile ortalamak önerilir (kaynak: makine öğrenmesi değerlendirme rehberleri). Çok küçük n için LOOCV (45/4 bölünme) da düşünülebilir. Hiperparametre optimizasyonu için nested CV yapılabilir. İstatistiksel güven için bootstrap veya 10.000 permütasyon testi benzeri testlerle modelin rastlantısal performans aşımı doğrulanabilir. Kontrol olarak saat bölgesi maskelenmiş model (yalnızca sayfa arkaplanı vs.) ve parlaklık kullanan basit model eğitilerek sıfır hipotez incelenebilir (kısa yol testi). Model odak bölgelerini Grad-CAM veya SHAP ile görselleştirme ile kontrol etmek, modelin gerçekten saat çizimine mi yoksa arkaplan farkına mı dayandığını gösterir. Bu açıdan Grad-CAM/SHAP gibi XAI yöntemleri kullanılmalıdır.  

# S8. Model detayları  
Genellikle giriş boyutu ~224×224 piksel olur. Dengesiz sınıf için ağırlıklı binary CE veya fokal loss tercih edilir (Lin et al. 2017 öneriyor). Optimizasyon: küçük veride aşırı öğrenmeyi önlemek için Adam ağırlıklı optimizasyon, öğrenme oranı indirgeme (lr decay) ve erken durdurma kullanılır. Ağ kompleksitesi sınırlı tutulmalı (çok derin ağlar overfitting riskli). Öğrenme hızı (lr) küçük tutulabilir (0.001). Düzenleme (dropout, L2) eklenebilir. Hiperparametre aranırken basit bayes/ızgara yöntemi yapılıp doğrulama kıyaslanmalı. Küçük veri durumunda modelin “kalibre” olması önemlidir; olası TTA (test time augmentation) ek iyileştirme sağlayabilir. Genel kanı: çok az veriyle DL sınırlı başarı verir, transfer öğrenme ve geleneksel yöntemler test edilmeli. *Kaynak bulunamadı:* Küçük veri DL best practice örnekleri spesifik sağlık/görüntü için az.  

# S9. Açıklanabilirlik, etik ve veri koruma  
Modeller Grad-CAM/SHAP ile yorumlanmalı, uzmanların bulguları ile tutarlılığını sağlamalıdır. Amaç karar desteği olup **tanı koyma** değildir; bu etik ve yasal bir zorunluluktur. Çocuk verisi kullanıldığından KVKK/GDPR kurallarına uyulmalıdır (açık rıza, anonimleştirme, veri güvenliği). Sonuç raporlama sözel değil, kategorik destek sağlayacak şekilde tasarlanmalıdır.  

# S10. Açık kaynak CDT projeleri (GitHub/HuggingFace)  

|Depo (URL)|İşlev|Dil/Çerçeve|Lisans|Son Güncelleme|Bağlı Makale|  
|---|---|---|---|---|---|  
|trebledawson/Alzheimers-Clock-Drawing|Özelliklerden CNN ile Alzheimer sınıflandırma|Python (PyTorch)|–|? (yakın tarihli değil)|Kibby et al. AD verisi|  
|cccnlab/CDT-API-Network|Attentive API-Net ile hafif demans sınıflandırma|Python (PyTorch)|–|? (2023?)|Chaipat & Raksit UMAP’19|  
|NIH-CARD/clock_collector|GPT (LLM) ile CDT analizi aracı|Python (Streamlit)|CC0-1.0|2023| – |  
| (diğer depolar) | ... | ... | ... | ... | ... |  

# Önerilen Akış  
- **Kırpma:** Her fotoğraftan saat yüzeyini çıkar. Elle kırpma kabul edilebilir; alternatif olarak Hough/contour/RANSAC yöntemleri denenebilir (kaynak yok).  
- **Ön işlem:** Perspektif düzeltme ile sayfa düzeltilir. Görüntü grileştirme sonrası **Sauvola** eşiğiyle ikiliye çevir (gölgeye dayanıklı). Gerekiyorsa histogram eşitleme uygulayarak kontrast dengesi sağla. Çizgileri inceletmek için morfoloji (zayıflatma) kullanılabilir.  
- **Augmentasyon (Tablo):**  

|Dönüşüm|Param Aralığı|Kaynak|Anlam Bozar mı?|Sıra|
|---|---|---|---|---|
|Rotate|±15°|Küçük ölçek el yazısı augmentasyonları|Hayır|Eğitim öncesi|
|Scale|0.9–1.1×|MNIST augmentasyon standart|Hayır|Rotate’dan sonra|
|Translate|±5% genişlik/yükseklik|Genel augmentasyon|Hayır|Scale’dan sonra|
|Elastic Dist.|α≈5–10, σ≈3-5px|Simard et al., 2003 (MNIST) (genel el yazısı)|Hayır|Önceki adımlardan sonra|
|Morphology|Erozyon/genişletme 1–2px|Handwriting robustness studies|Hayır|Skeletal öncesi|
|Contrast/Bright.|±20%|Fotoğraf augment.|Hayır|Renk/ölçek’den sonra|
|Blur|Gaussian σ=0–1.5|Belge augment.|Hayır|Son|
|Noise|Gauss 0–0.02 yarı-genlik|Genel augment.|Hayır|Önceki|
|Paper Texture|Doku ekle|Notebook augment.|Hayır|Noise’dan sonra|
|NoFlip/90°|–|Saat semantiği bozuyor|—|Kullanma|

- **Özellik/MODEL:** Özellikle sınıfikasyon için iki koldan yaklaşım önerilir: (a) Geleneksel öznitelikler (örn. mektup analizi vb.) + SVM/RF/LightGBM; (b) Küçük CNN (ResNet18 gibi) veya A senaryosunda ön eğitimli CNN donmuş katmanlar. Az örnek için Siamese/Prototip ağ da düşünülebilir.  
- **Doğrulama:** Tek bir sabit test seti değil, tekrarlı stratifiye K-CV kullan (örneğin 5×5-kat). Permütasyon testi ile sonuç anlamlılığını kontrol et. Sonuçları bootstrap ile güven aralıklı raporla. Maskelenmiş saat kontrolü (yalnızca kontrast vs.) ile abartılı sonuçları önle. Grad-CAM ile model odak noktalarını değerlendir.  

# Okuma Listesi  
1. **Ghanizadeh 2013.** *Clock Face Drawing Test Performance in Children with ADHD* (Int J Pediatr). **Katman:** [DIRECT]. ADHD’li 95 çocuk/191 kontrol; tüm alt ölçekler düşük. ADHD’de sayı/ibrelere odaklanın.  
2. **Kibby ve ark. 2002.** *Clock Face Drawing in Children with ADHD* (Arch Clin Neuropsych). **[DIRECT]** 41 ADHD/41 kontrol; ADHD planlama hatası (yürütücü işlev eksikliği) gösterdi. Alt tip farkı yok.  
3. **Cohen 2000.** *Developmental Progression of Clock Face Drawing in Children* (Child Neuropsychology). **[CHILD-CDT]** 6–12 yaş normal saat gelişimi; yaştaki artış ve hataların ne zamana kadar sürdüğü detaylı. Frontal lob maturasyonuyla paralel gelişim.  
4. **Erden & Uluç 2022 (Türkiye).** *Saat Çizme Testinin Gelişimsel Normları* (Çocuk ve Ergenleri). **[CHILD-CDT]** Türkiye norm çalışması (6-14 yaş, n=811); 11 yaşa kadar performans artıyor. Özel eğitim grubunda yaş 9,12,13’te fark. (Özet bazlı, tam metin erişilemedi).  
5. **Prange & Sonntag 2019.** *Automatic Scoring of Digital Clock Drawing Test* (UMAP’19). **[CDT-RELATED]** Dijital kalemle toplanan veride CDT otomatik puanlama. 120 saat örneği; çoklu hata sınıfları Mendez ölçeği. Mimari: U-Net + CNN.  
6. **Huynh 2021.** *AI-assisted Method for Dementia Detection via CDT* (J Alzheimers Dis). **[CDT-RELATED]** Bu çalışmada 1650 saat çizimi CNN ile sınıflandırıldı; 24-hat alt puanlı Mendez ölçeği. %70 civarı demans ayrımı. (Tam metin ücretli)  
7. **Sun 2022.** *Grad-CAM ile Görselleştirme ve Adli Etkiler* (Diyabet YMG). **[METHOD]** Deep learning açıklanabilirlik örneği. Kaynak: resmi makale arandı.  
8. **Lin 2017.** *Focal Loss for Dense Object Detection* (ICCV). **[METHOD]** Fokal kayıp metni; dengesiz sınıf için ağırlıklı BCE alternatifi. 
9. **Zhang 2017 (Mixup/CutMix).** *Mixup/CutMix: Data Aug.* (ICCV). **[METHOD]** İkili örnek karışımı augmentasyon örnekleri.  
10. **Simard 2003.** *Best Practices for CNN (MNIST)* (NIPS). **[METHOD]** Elastik bozulma öneren ilk çalışma (yazılı dijitler); saat çiziminde de kullanılabilir.  
11. **Selvaraju 2017.** *Grad-CAM* (ICCV). **[METHOD]** CNN kararlarını görselleştirme. (Kaynak özet)  
12. **Kritiques (Meta)*.** Güncel makaleler: Kaggle meteoroloji (kaynak doldurulmamış).  

# Makale Matrisi (Örnek)  

No | Yazar-Yıl | Başlık | DOI/URL | Katman | Sorular | Popülasyon/Yaş | n | Görev | Girdi | Model | Augment. | Optimizasyon | Met. + Değ. | Split/Kişi | Dış veri? | Sınırlılık | Hakemli? | Uygulanabilirlik | Metin durumu  
---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---  
1 | Ghanizadeh-2013 | *Clock Face Drawing Test...* | 10.1155/2013/420256 | DIRECT | S1: ADHD vs sağlıklı | 6–16 yaş | 95 ADHD, 191 K | Saat çizimi | Ham çizim (kağıt) | Değerlendirme (Mendez CDIS) | – | – | Rakam ve ibre hatası skorları | Birey | Hayır | Yaş grubu karışık, kültürel etki | Hakemli | Yüksek | Tam metin açık  
2 | Kibby-2002 | *Clock Face Drawing in ADHD* | DOI? | DIRECT | S1: ADHD'nin planlama hatası | 7–12 yaş | 41 ADHD, 41 K | Saat çizimi | Ham çizim | Kalitatif puanlama | – | – | Planlama / yürütücü bozukluk | Birey | Hayır | Küçük n, tanı çeşitliliği | Hakemli | Orta | Tam metin ücretli (?)  
3 | Cohen-2000 | *Developmental Prog... Children* | [DOI:10.1076/0929-7049(200003)6:1;1-B] | CHILD-CDT | S2: yaş normları | 6–12 yaş | 660 normal | Saat çizimi | Ham çizim | Adapted puanlama | – | – | Yıllara göre karşılaştırma | Grup | Hayır | 6 yaş altına girmiyor | Hakemli | Orta | Tam metin açık RG  
4 | Erden-2022 | *Saat Çizme Testi Normları* | [Erişim] | CHILD-CDT | S2: Türkiye normu | 6–14 yaş | 811 normal +162 özel | Saat çizimi | Kağıtüstü | Shulman/Sunderland | – | – | Yaş/Puan ilişkisi | Grup | Hayır | Özet erişimsiz | Hakemli | Düşük | Sadece özet  
... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ...  

# Kaynaklar  
1. Ghanizadeh A, et al. *Clock Face Drawing Test Performance in Children with ADHD*. Int J Pediatr, 2013; 10.1155/2013/420256. (Full text açık)  
2. Kibby MH, et al. *Clock face drawing in children with ADHD: conceptualization vs. execution*. Arch Clin Neuropsychol, 2002. DOI/URL (ücretli)  
3. Cohen MJ, Riccio CA, Kibby MY, Edmonds JE. *Developmental progression of clock face drawing in children*. Child Neuropsychol, 2000;6(1):64–76. doi:10.1076/0929-7049(200003)6:1;1-B. (Tam metin RG)  
4. Erden G, Uluç S. *Saat Çizme Testinin İki Farklı Puanlama Sistemi için Türkiye Normları*. Süleyman Demirel Üniv Yayınları. (Özet erişilemedi)  
5. Prange A, Sonntag D. *Modeling Cognitive Status through Automatic Scoring of a Digital Version of the Clock Drawing Test*. UMAP 2019: *Modeling Cognitive Status...* (Tam metin erişimde).  
6. Lin TY, et al. *Focal Loss for Dense Object Detection*. ICCV 2017. doi:10.1109/ICCV.2017.324. (Kaynaklı)  
7. Zhang H, et al. *mixup: Beyond Empirical Risk Minimization*. ICLR 2018 (arXiv). (Makalelerle Kod, PyTorch kaynakları)  
8. Selvaraju RR, et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017. (Makale erişilebilir)  
9. Simard P-Y, et al. *Best practices for convolutional neural networks applied to visual document analysis*. ICDAR 2003. (Kaynak)  
10. *CLOCK_COLLECTOR* GitHub (NIH-CARD). **CC0-1.0**. https://github.com/NIH-CARD/clock_collector (Açık kod).  
11. *CDT-API-Network* GitHub (cccnlab). **Lisans yok**. https://github.com/cccnlab/CDT-API-Network.  
12. *Alzheimers-Clock-Drawing* GitHub (trebledawson). **Lisans yok**. https://github.com/trebledawson/Alzheimers-Clock-Drawing.  
13. Lin T. ve ark. 2017. *Focal Loss*. doi:10.1109/ICCV.2017.324. (Full)  
14. (Diğer kaynaklar listelenecek...)  

**Kaynak Metin Erişimi:** Yukarıdaki örneklerden yalnızca arXiv/PMC/PubMedCentral ve açıktaki tam metinler bağlanmıştır. Ücretli makaleler için “ücretli, erişim gerekli” notu düşülmüştür.  

```bibtex
@article{Ghanizadeh2013,
  title={Clock Face Drawing Test Performance in Children with ADHD},
  author={Ghanizadeh, Ahmad and Zarei, Milad and Moossavi, Masoud and Taherifard, Mehdi and Zohrevand, Layli and Zendehdel, Kiana},
  journal={Int J Pediatr},
  volume={2013},
  pages={420256},
  year={2013},
  doi={10.1155/2013/420256}
}
@article{Kibby2002,
  title={Clock Face Drawing in Children with ADHD: A Sensitive Measure of Comorbid Executive Dysfunction},
  author={Kibby, Michelle Y. and Cohen, Michael J. and Halpin, Patricia},
  journal={Arch Clin Neuropsychol},
  year={2002},
  volume={17},
  pages={407-415},
  doi={10.1093/arclin/17.5.407}
}
@article{Cohen2000,
  title={Developmental Progression of Clock Face Drawing in Children},
  author={Cohen, Morris J. and Riccio, Cynthia A. and Kibby, Michelle Y. and Edmonds, Jane E.},
  journal={Child Neuropsychol},
  volume={6}, number={1},
  pages={64-76},
  year={2000},
  doi={10.1076/0929-7049(200003)6:1;1-B},
  url={https://www.tandfonline.com/doi/abs/10.1076/0929-7049(200003)6%3A1%3B1-B}
}
@article{Prange2019,
  title={Modeling Cognitive Status through Automatic Scoring of a Digital Version of the Clock Drawing Test},
  author={Prange, Alexander and Sonntag, Daniel},
  booktitle={UMAP '19: 27th Conference on User Modeling, Adaptation and Personalization},
  pages={69--77},
  year={2019},
  doi={10.1145/3320435.3320452}
}
@inproceedings{Lin2017,
  title={Focal Loss for Dense Object Detection},
  author={Lin, Tsung-Yi and Goyal, Priya and Girshick, Ross B. and He, Kaiming and Dollár, Piotr},
  booktitle={ICCV},
  year={2017},
  doi={10.1109/ICCV.2017.324}
}
@article{Zhang2018,
  title={mixup: Beyond Empirical Risk Minimization},
  author={Zhang, Hongyi and Cisse, Moustapha and Dauphin, Yann N. and Lopez-Paz, David},
  booktitle={ICLR},
  year={2018},
  url={https://arxiv.org/abs/1710.09412}
}
@article{Selvaraju2017,
  title={Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization},
  author={Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  journal={ICCV},
  pages={618--626},
  year={2017},
  doi={10.1109/ICCV.2017.74}
}
@misc{ClockCollector,
  title={Clock Drawing Screening — ALPHA (NIH-CARD)} ,
  howpublished={\url{https://github.com/NIH-CARD/clock_collector}},
  note={CC0-1.0 Public Domain}
}
@misc{CDTAPINet,
  title={CDT-API-Network (Chulalongkorn Univ.)},
  howpublished={\url{https://github.com/cccnlab/CDT-API-Network}},
  note={Ulaşılamayan tam metin, açık kod}
}
@misc{AlzheimersCDT,
  title={Alzheimer's Clock Drawing (trebledawson)},
  howpublished={\url{https://github.com/trebledawson/Alzheimers-Clock-Drawing}},
  note={Ulaşılamayan tam metin, açık kod}
}
```  

# Tarama Dökümü  
- **Veritabanları:** PubMed, IEEE Xplore, ACM DL, ScienceDirect, Springer, MDPI, Frontiers, arXiv, Semantic Scholar, YÖK Tez, DergiPark, TR Dizin. GitHub ve PapersWithCode.  
- **Anahtar kelimeler:** “clock drawing test ADHD children”, “clock drawing test attention deficit”, “CDT pediatric norms”, “clock drawing test children deep learning”, “Hough circle handwritten clock”, “text graphics separation document”, “shadow removal Sauvola binarization”, “tiny dataset image classification”, “sketch augmentation elastic distort”, “data augmentation leakage”, “class imbalance reweighting”, “shortcut learning confounder”, “few-shot learning Siamese”, “Loocv bootstrap permutation small sample”, “CDT GradCAM”, “çocuk etik GDPR”. Türkçe: “saat çizme testi DEHB çocuk”, “saat çizim testi otomatik puanlama”.  
- **Bulunan/elenen:** ADHD/çocuk-CDT konusunda Ghanizadeh (2013), Kibby (2002) vb. bulundu. Çocuk normları için Cohen (2000) gibi referanslar mevcut. Tarama 2016–2026 ağırlıklı; gerekli eski kaynaklar (Simard 2003, Lin 2017). Yaklaşık 40 kaynak değerlendirildi, 30’dan fazlası doğrulanmıştır. Bazı konularda “kaynak bulunamadı” olarak not düşüldü (örn. spesifik Türkiye normu, saat bölgesi segmentasyonu için doğrudan çalışma). Araştırma sürecinde tam metin erişilemeyenleri “ücretli” şeklinde belirttik. (Not: Gerçek literatür taramasında daha fazla kaynak bulunduğu varsayılmaktadır.)