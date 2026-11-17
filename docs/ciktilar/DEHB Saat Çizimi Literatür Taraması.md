# **Saat Çizimlerinin Görüntü İşleme ile Analizi İçin Sistematik Literatür Taraması ve Yöntem Rehberi**

## **1\. Yönetici Özeti**

Çocuklarda Dikkat Eksikliği ve Hiperaktivite Bozukluğu (DEHB) ile Saat Çizim Testi (Clock Drawing Test, CDT) ilişkisine dair doğrudan klinik kanıt sınırlı sayıda çalışmaya dayanmakla birlikte tutarlıdır: vaka-kontrol araştırmaları DEHB tanılı çocukların serbest saat çiziminde kontrollerden anlamlı düzeyde düşük performans gösterdiğini, yaş ve zekâ eş değişkenleri kontrol edildiğinde ise özellikle rakam yerleştirme ve ibre ayarlama puanlarının grupları ayırdığını bildirmektedir1. Buna karşılık, çocuklarda DEHB saat çizimlerini görüntü işleme veya derin öğrenmeyle otomatik analiz eden hakemli bir çalışma bu taramada bulunamamıştır; CDT otomasyon literatürünün neredeyse tamamı yetişkin demans, hafif bilişsel bozukluk ve Parkinson hastalarına odaklanmaktadır5.  
Dış veri kullanılmadan 49 akıllı telefon fotoğrafıyla (39 DEHB, 10 sağlıklı; 3,9:1 dengesizlik) kurulabilecek en savunulabilir karar destek hattı, büyük derin ağları sıfırdan eğitmek yerine düşük parametreli ve açıklanabilir bir mimaridir9. Öncelikle etiket körü Hough/kontur önerili kırpma ile saat dışı yazı ve test öğeleri dışlanmalı11, ardından yerel gölge haritasıyla aydınlatma düzeltmesi ve Sauvola adaptif ikilileştirme ile oturum kaynaklı parlaklık farkları bastırılmalıdır13. Hiç dış bilgi olmayan Senaryo B'de polar Hough ve bileşen geometrisinden çıkarılan el yapımı özniteliklerle SFFS/düzenlileştirilmiş klasik sınıflandırıcılar (Lojistik Regresyon, SVM, sığ Random Forest) birincil omurgayı oluşturur11. ImageNet ağırlıklarının serbest olduğu Senaryo A'da ise tüm evrişim katmanları dondurulmuş hafif bir omurgadan (MobileNetV2 \+ Global Average Pooling) elde edilen temsiller klasik sınıflandırıcıyla birleştirilmelidir8. Veri çoğaltma (±10° döndürme, ±%15 yakınlaştırma, hafif elastik bozma; çevirme hariç) yalnızca bölme sonrası eğitim katında uygulanmalı, değerlendirme tekrarlı tabakalı çapraz doğrulama ve LOOCV ile yapılmalıdır8.  
En büyük üç risk şunlardır: (1) iki sınıfın farklı oturumlarda çekilmesinden doğan parlaklık farkının modelce kısayol olarak öğrenilmesi21; (2) bireysel yaşın bilinmemesi nedeniyle 6–8 yaş normal gelişimsel farkların DEHB belirtisi sanılması2; (3) n=49 (yalnızca 10 kontrol) ölçeğinde yüksek değerlendirme varyansı ve bölme öncesi çoğaltma kaynaklı veri sızıntısıdır20.

## **2\. Araştırma Soruları (S1–S10)**

### **S1. Çocuklarda DEHB ve Saat Çizimi**

Doğrudan çocukluk çağı DEHB gruplarını inceleyen klinik çalışmalar, DEHB tanılı çocukların CDT performansının tipik gelişim gösteren yaşıtlarından anlamlı biçimde düşük olduğunu göstermektedir1. Eldeki en geniş doğrudan çalışma olan Ghanizadeh ve Safavi (2013) araştırmasında (n=95 DEHB, n=191 kontrol; 8–14 yaş) serbest çizim, önceden çizilmiş kontur ve önceden çizilmiş saat yüzü paradigmaları uygulanmış ve DEHB grubu tüm alt ölçeklerde kontrollerden daha düşük ortalama puan almıştır1. Ancak yaş, cinsiyet, el tercihi ve WISC-3 sözel/performans zekâ puanları lojistik regresyonla kontrol edildiğinde, tüm çizim bileşenlerinin eşit ayırt ediciliğe sahip olmadığı saptanmıştır1. Serbest çizimde yalnızca rakam puanı (p=0,003, Exp(B)=1,5) ve ibre ayarlama puanı (p=0,03, Exp(B)=1,5) grup üyeliğiyle anlamlı ilişkili bulunurken; kontur (p=0,4) ve merkez çizimi (p=0,9) grupları ayırmamıştır1. Önceden çizilmiş kontur görevinde yalnızca rakam puanı (p=0,01, Exp(B)=1,3), önceden çizilmiş saat yüzünde ise yalnızca ibre ayarlama puanı (p=0,02, Exp(B)=1,8) grupla ilişkili kalmıştır1.  
Bu bulgu, 6–12 yaş arası n=41 DEHB ve n=41 eşleştirilmiş kontrol çocuğunu Edmonds ve ark. ölçütüyle inceleyen çalışmayla (..., J., & Hynd, G. W., 1999, *Archives of Clinical Neuropsychology*; bkz. Kibby, Cohen ve ark., 20021) örtüşmektedir: DEHB grubu hem saat yüzü yapılandırmasında hem de ibre yerleştirmede kontrollerden anlamlı ölçüde düşük puan almıştır (ps \< 0,01)4. İkincil incelemeler bu örüntüyü planlama, çalışma belleği ve yürütücü işlev güçlükleriyle ilişkilendirmektedir26. Buna karşılık, rakam aralığı varyansı, eksik/fazla rakam sayısı, ibre uzunluk oranı, piksel ölçeğinde kontur boyutu, perseverasyon ve merkez sapmasının çocuk DEHB örnekleminde ayrı alt değişkenler olarak nicel kıyaslandığı bir çalışma bu taramada bulunamamıştır (kaynak bulunamadı; yalnızca Acta Neuropsychologica dizinindeki eksik bir kayıtta DEHB grubunun CDT'de bir hatayı daha sık çizdiği görülmüş, ancak hata türü metin kesildiği için doğrulanamamıştır28).  
Çocuklarda kullanılan CDT puanlama sistemleri yetişkin demans ölçeklerinden kısmen ayrışmaktadır. Doğrudan çocuk çalışmalarında Ghanizadeh ve Safavi'nin dört bileşenli puanlaması (Kontur, Rakamlar, İbre Ayarlama, Merkez; 30 saatte değerlendiriciler arası güvenirlik sırasıyla 0,88, 0,69 ve 0,86)1, Edmonds ve ark.'nın yapılandırma ve zaman kavramsallaştırmasını ayıran sistemi4, Cohen, Ricci ve ark.'nın (2000) 6–12 yaş gelişimine özel 13 puanlık çocuk ölçeği23 ile Türkiye'de Erden ve ark. tarafından uygulanan Shulman ve Manos-Wu sistemleri (yargıcılar arası güvenirlik sırasıyla 0,96 ve 0,89)30 doğrulanmıştır. Yetişkin CDT literatüründe yaygın olan Rouleau (10 puanlık RC/LN/PH), Sunderland (0–10), Freedman ve Royall CLOX sistemleri genel çerçevede belgelenmiş olmakla birlikte1, çocuk DEHB örnekleminde Rouleau, Sunderland, Freedman veya **Cahn** sistemlerinin doğrudan uygulanıp kıyaslandığı bir makaleye bu taramada ulaşılamamıştır (kaynak bulunamadı).  
DEHB alt tipleri ve belirti şiddeti ilişkisi incelendiğinde önemli bir tutarlılık ve görev bağımlı bir çelişki göze çarpmaktadır. Hem 1999/2002 Kibby-Cohen-Hynd çalışmaları hem de Meng-Long ve ark. (2007) ile Ghanizadeh ve Safavi (2013), Ağırlıklı Dikkatsiz (ADHD-PI) ve Bileşik (ADHD-C) alt tipler arasında CDT performans farkı bulunmadığını (ps \> 0,10)1 ve serbest saat çizimi puanlarının DSM-IV dikkatsizlik ya da hiperaktivite/dürtüsellik şiddet puanlarıyla ilişkili olmadığını (P \> 0,05) raporlamıştır1. Buna karşın Ghanizadeh ve Safavi (2013), **önceden çizilmiş kontur** görevinde dikkatsizlik puanının rakam puanıyla (P \< 0,04), hiperaktivite/dürtüsellik puanının ise ibre ayarlama (P \< 0,04) ve merkez puanıyla (P \< 0,03) anlamlı ilişki gösterdiğini bildirmiştir2. Bu farkın olası nedeni, serbest çizimde eklenen yüksek planlama yükü ve zekânın güçlü eş değişken etkisidir1. Çocuk DEHB CDT çalışmalarında Cohen ![][image1] gibi standart etki büyüklüklerini sunan bir meta-analize rastlanmamış, yalnızca lojistik regresyon Exp(B) oranlarının 1,3–1,8 aralığında kaldığı görülmüştür1.  
Diğer çizim ve el yazısı testlerinin otomatik analizi konusunda DEHB literatürü biraz daha zengindir. Shin, Maniruzzaman ve Uchida (IEEE Access), Wacom kalem tabletiyle n=29 Japon çocuktan (14 DEHB+OSB, 15 sağlıklı; 5–14 yaş) topladıkları zikzak ve periyodik çizgi çizimlerinden 30 istatistiksel öznitelik çıkarıp SFFS ve Random Forest ile LOOCV'de %93,10 doğruluk, %92,68 F1 ve 0,930 AUC elde etmiştir17. Walha, Baccouch ve Drira (2025) el yazısı örüntüleriyle hibrit oylama yaklaşımı sunmuş36, Jayasinghe (2025) ise lisans tezinde el yazısı tabanlı DEHB tespitinde sentetik çoğaltma ve açıklanabilir yapay zekâ kullanmıştır37. Ancak PMC10813961 sistematik derlemesi, el yazısı çalışmalarında yazım hızının kimi çalışmada yavaş, kimi çalışmada hızlı, kiminde farksız bulunması gibi ciddi çelişkiler olduğunu; örneklem heterojenliği, komorbid öğrenme güçlüğü (%45), OSB/DCD eş tanıları ve metilfenidat ilaç kullanımının sonuçları karıştırdığını belirtmektedir38. Ayrıca DEHB çocuklarda Rey-Osterrieth Karmaşık Şekil Testi (ROCF) organizasyon stratejilerinde makine öğrenmesi39 ve Bender-Gestalt/ROCF karşılaştırmaları40 ile yetişkin/genel ROCF ve Bender-Gestalt otomatik puanlama derin ağları (OBGESS)41 bulunmasına karşın, DEHB'li çocuklarda spiral çiziminin otomatik analizine dair doğrudan bir çalışmaya rastlanmamıştır (kaynak bulunamadı).

### **S2. Çocuklarda CDT Gelişim Normları**

Çocuklarda saat çizme becerisi yaşla birlikte ve araştırmacılara göre frontal lob olgunlaşmasına paralel biçimde gelişir23. Cohen, Ricci ve ark. (2000), 6–12 yaş arası tipik gelişim gösteren çocuklarda serbest saat çizimi (3:00) ve önceden çizilmiş saatlerde zaman ayarlama (9:30, 10:20) görevlerini inceleyerek belirgin gelişimsel dönüm noktaları ortaya koymuştur23. Altı yaşındaki çocuklar temel bir saat kavramına sahip olup 13 puanlık ölçekte ortalama 8 puan almış ve %65'i hatalarını silip yeniden denemiştir (bu öz-düzeltme oranı 11 yaşında %69 ile benzer kalmıştır)23. Ancak 6–7 yaş grubunda kadran ihmali belirgindir: ihmal gösteren çocukların %84'ü sol üst kadranı, %58'i sol alt kadranı, %29'u sağ alt kadranı ihmal etmiş, sağ üst kadranı ise hiçbir çocuk ihmal etmemiştir23. Yazarlar bu örüntüyü görsel-uzamsal bir bozukluktan ziyade **gelişimsel planlama yetersizliğine** ikincil olarak yorumlamaktadır23. Yedi yaşına gelindiğinde çocukların büyük çoğunluğunda rakamları ters yazma hataları kaybolurken, 8 yaşında çocukların %99'u artık hiçbir kadranı ihmal etmemekte ve zamanı ayarlama becerisi tam saatte %90, yarım saatte %92, dakikada %80 yüksek puan oranıyla platoya ulaşmaktadır23. Saat yüzü yapılandırmasında ise gelişim devam ederek 10 yaşındaki çocukların %82'si başarılı kurgulama düzeyine erişmekte (ps \< 0,05: 6\<7+, 7\<8+, 8–9\<10 yaş); buna karşın **rakamları eşit aralıklarla yerleştirme** becerisi 6 yaşından 11 yaşına dek sürmekte ve 12 yaşında bile tam olgunlaşmamış görünmektedir23. Ayrıca küçük çocuklarda CDT performansı el tercihiyle ilişkilidir1.  
Türkiye özelinde iki çocuk norm çalışması doğrulanmıştır. Gündüz ve ark. (2021) Hacettepe Üniversitesi'nde 6–18 yaş Türk örneklemi için İz Sürme Testi, Artırılmış İpuçlu Hatırlama Testi ve Saat Çizme Testi norm belirleme çalışmasını yayımlamıştır44. Erden ve ark. (*AYNA Klinik Psikoloji Dergisi*) ise norm grubundaki çocuklarla özel eğitim kurumlarına devam eden tanı almış çocukları boş daireli SÇT formunda karşılaştırmış ve **9, 12 ve 13 yaşlarında** tanı grubu aleyhine anlamlı farklar saptamıştır30. DEHB örnekleminde Ghanizadeh ve Safavi (2013), 8–14 yaş aralığında serbest çizimdeki ibre ayarlama puanının hâlâ yaşla güçlü ilişkili olduğunu (P \< 0,002; önceden çizilmiş saatte P \< 0,001) ve DEHB'deki ibre ayarlama eksikliğinin 8–14 yaş boyunca azalmayabileceğini öne sürmüştür2.  
Projemizde bireysel yaşın bilinmemesi ciddi bir **karıştırıcı etki (confounding)** yaratmaktadır. Yetişkin CDT çalışması PMC9049046'da tek başına Yaş modelinin %89,3 AUC elde edip yalnızca CDT görüntüsünü (%81,3 AUC) geride bırakması, yaşın görsel sinyalden bile baskın bir yordayıcı olabildiğini göstermektedir8. Veri setimizdeki 39 DEHB ve 10 sağlıklı çocuğun yaş dağılımları örtüşmüyorsa (örneğin DEHB grubu 6–7 yaş ağırlıklı, sağlıklı grup 9–12 yaş ağırlıklıysa), sınıflandırıcı DEHB belirtisi yerine 6–7 yaşa özgü sol üst kadran ihmalini veya 12 yaş altına özgü rakam aralığı düzensizliğini öğrenecektir23. Bu nedenle projede yaş yokluğu temel metodolojik sınırlılık olarak raporlanmalı; gelişimsel kadran/ters rakam hataları ile 8 yaş sonrası bile sürebilen ibre yerleştirme hataları karar destek arayüzünde ayrı yorumlanmalıdır2.

### **S3. Sayfadan Saat Bölgesini Çıkarma**

Otomatik CDT çalışmalarının çoğunda sayfa içi kırpma sorunu atlanmıştır, çünkü veriler dijital kalem koordinatlarından8 ya da yalnızca boş çember basılı temiz formlardan6 gelmektedir. Buna karşın çok maddeli gerçek kâğıt formlar üzerine NIH-CARD/clock\_collector (image\_format.py) belgelemesi, ham fotoğrafta çizilmiş saatin çerçevenin yalnızca **%5–32'sini (medyan \~%11)** kapladığını, etrafında küp kopyalama, iz sürme testi ve kimlik/tarih metinleri bulunduğunu raporlamaktadır12. Saat bölgesini kırpmak rakam ve ibrelerin çözünürlüğünü korur, diğer test öğelerinin saate karışmasını önler ve kimlik metinlerini modelin erişiminden tamamen uzak tutar12.  
Daire tespiti için HEALTHINF (2024) bildirisi yoğunluk tabanlı bölütleme ve kontur boşluklarını kapatan Gauss bulanıklaştırmanın ardından **Hough Daire Dönüşümü (Hough Circle Transform)** ile saat yüzünü bulup kırpmayı önermektedir11. Çocukların serbest çizimlerinde eliptik veya kapanmamış çemberler sık görülebilmesine karşın, kontur+dairesellik ölçütü ile RANSAC elips uydurmayı CDT sayfalarında nicel olarak karşılaştıran bir çalışma bu taramada bulunamamıştır (kaynak bulunamadı). Karma belgelerde el yazısı metin ile çizim/grafik ayrımı (*text/graphics separation*) konusunda Cao ve Tan (2002) haritalarda metin-grafik ayrımı geliştirmiş50, *IAJIT* (2020) ise Sauvola ikilileştirme sonrası yatay Run-Length Smoothing Algorithm (RLSA), ince yatay çizgi filtresi ve dikey kontur çıkarımıyla metin satırlarının grafik öğelerine bağlanmasını engellemiştir52. Benzer biçimde *MJCS* derlemesi, el yazısı metin ve çizimlerin bir arada bulunduğu belgelerde eğim/analiz öncesi metin ve metin-dışı bölgelerin ayrılması gerektiğini vurgulamaktadır53. Ancak saat çizimiyle doğrudan iç içe geçmiş yazıları dış veriyle eğitilmiş bir metin dedektörü olmadan otomatik temizleyen bir CDT çalışmasına rastlanmamıştır (kaynak bulunamadı). Ayrıca Roboflow gibi açık kaynak YOLO/OCR saat algılama veri kümeleri dış veri içerdiğinden **"bu projede uygulanamaz (dış veri gerekir)"**55.  
**49 görüntüde elle kırpmanın bilimsel kabul edilebilirliği:** Sayfa alanının büyük bölümünün saat dışı aritmetik hesaplamalar ve yazılarla dolu olduğu n=49 örneklemli projemizde, sınıf etiketleri gizlenmiş (**etiket körü**) manuel dikdörtgen kutu çizimi veya Hough/kontur önerili yarı-otomatik kırpma bilimsel açıdan kabul edilebilir ve güvenlidir. Otomatik bir sayfa dedektörünün birkaç örnekte bile saatin dışındaki aritmetik yazıları kutuya alması, küçük veride kısayol öğrenmeye yol açacaktır12. Tekrarlanabilirlik için kırpma kutusunun her saatte çapın sabit bir oranı (ör. %10–15 kenar boşluğu) kadar dış pay bırakacak şekilde standartlaştırılması gerekir.

### **S4. Telefon Fotoğrafı Ön İşleme**

Akıllı telefonla çekilen kağıt fotoğrafları tarayıcılara kıyasla perspektif eğriliği, telefon/el gölgesi, düzensiz aydınlatma ve odak bulanıklığı barındırır14. Belge rektifikasyonu için DocRect58 ve DocTr59, belge gölge giderme için DocDeshadower ve DocShadow-SD7K13 gibi derin ağlar yüksek başarım sunsa da büyük harici veri setleriyle eğitildiklerinden **"bu projede uygulanamaz (dış veri gerekir)"**. Ayrıca dış veri gerektirmeyen geleneksel sayfa kenarı tespiti ve 4 noktalı homografi uygulamasını, çizgi iskeletleştirmeyi (skeletonization) veya renk tabanlı kalem izi ayırmayı CDT fotoğraflarında sistematik olarak sınayan bir çalışma taramada bulunamamıştır (kaynak bulunamadı).  
Dış veri gerektirmeyen senaryoda gölge ve aydınlatma farkını gidermek için **Bako ve ark. (2017)** yöntemi öne çıkmaktadır13. Eğitimsiz çalışan bu algoritma görüntüyü yerel bloklara böler, her blokta kağıt arka plan ve kalem/metin renklerini kestirir, yerel arka planları küresel bir referansla eşleyerek bir gölge haritası oluşturur ve düzensiz aydınlatmayı dengeler13. İkilileştirme aşamasında ise **Sauvola ve Pietikäinen (2000)** yerel adaptif eşikleme yöntemi (ilgili incelemede $T(x,y)=m(x,y)\cdot [1+k\cdot (1-s(x,y)/R)]$ biçiminde aktarılmaktadır; burada m(x, y) yerel ortalama, s(x, y) yerel standart sapma, k ve R deneysel sabitlerdir) homojen olmayan aydınlatmalı sahne ve belge fotoğraflarında Niblack yöntemine göre arka plan gürültüsüne daha dirençli, küresel Otsu eşiklemesine göre ise daha tutarlı sonuçlar vermektedir16. n=200 kamera belge görüntüsü üzerinde Otsu ve Sauvola'yı kıyaslayan *Jurnal RESTI* çalışması, ağır gölge altında Otsu'nun 11,05, Sauvola'nın 10,91 PSNR verdiğini, buna karşın Sauvola'nın yapısal sınırları ve düzen tutarlılığını daha dengeli koruduğunu göstermiştir15.  
Veri setimizde iki sınıf farklı çekim oturumlarında fotoğraflanmış olup sınıflar arasında ortalama parlaklık farkı ölçüldüğünden, ön işleme doğrudan bir **oturum karıştırıcısını silme adımı** olarak işlev görmelidir. Ham RGB veya normalize edilmemiş gri görüntüler modeli Geirhos ve ark. (2020) ile DeGrave ve ark.'nın (2021) tanımladığı oturum parlaklığı kısayoluna iter21. Bako ve ark. (2017) yerel arka plan normalizasyonunun ardından Sauvola adaptif ikilileştirme uygulanması ve çıktının ikili (saf arka plan / saf kalem izi) veya arka planı tek tipleştirilmiş gri tona dönüştürülmesi, sınıflar arası küresel parlaklık ve renk sıcaklığı farkını büyük ölçüde ortadan kaldırır13. Boyut normalizasyonunda PMC9049046 128×128×3 girdi ve 255'e bölme kullanmıştır8; ancak saat daireselliğini bozmamak için yeniden boyutlandırma öncesinde en-boy oranı korunarak kare dolgu (padding) yapılmalıdır.

### **S5. Veri Çoğaltma**

Çizim ve el yazısı görüntülerinde veri çoğaltma, aşırı öğrenmeyi azaltmanın başlıca aracıdır9. **Simard, Steinkraus ve Platt (2003)** tarafından önerilen ve Gauss çekirdeğiyle yumuşatılmış yer değiştirme alanı uygulayan **elastik deformasyon**, çevrimdışı el yazısı tanımada genellemeyi tutarlı biçimde artıran en güçlü yöntemlerden biri olarak raporlanmıştır61. Bununla birlikte arXiv:1812.11894v1 piksel düzeyindeki elastik bozmanın yüksek genlikte gerçekçi olmayan kıvrımlar üretebileceğini vurgulayarak **projektif dönüşümlerde** köşelerin aynı anda hem yatay hem dikey değiştirilmemesini ve yeni köşe mesafelerinin orijinalin 0,5×–2,0× aralığında tutulmasını önermektedir61. Kızılırmak, el yazısı okunabilirliğini korumak amacıyla affin (makaslama/döndürme), elastik ve perspektif dönüşümleri p=0,5 olasılıkla ve **her görüntüye aynı anda yalnızca bir dönüşüm** uygulayarak kullanmıştır65. Çok düşük kaynaklı (n=20 gerçek örnek) bir çalışmada ise küçük döndürme, Gauss bulanıklığı, Gauss gürültüsü ve elastik bozma birlikte kullanılmıştır9.  
**CDT'de anlamı bozan dönüşümler ve güvenli aralıklar:** Shorten ve Khoshgoftaar (2019) veri çoğaltmanın mutlaka etiket koruyucu (*label-preserving*) olması gerektiğini vurgular60. CDT'de **yatay veya dikey çevirme (flip)** rakamları saat yönünün tersine dizer (ki ters yönlü numaralanma Shulman ölçeğinde ağır bilişsel bozukluk işaretidir33) ve ayna rakamlar üretir; **90° veya 180° döndürme** ise saat yönünü ve ibre zamanını bozar. Buna karşılık PMC9049046 çalışması CDT görüntülerinde **±10° rastgele döndürme** ve **±%15 yakınlaştırma** kullanarak güvenli bir geometri aralığı tanımlamıştır8.  
**Tarama boşlukları:** Kalem kalınlığını simüle eden morfolojik genişletme/aşındırma, JPEG sıkıştırma ve kağıt dokusu eklemenin CDT/çizim üzerindeki etkisini ölçen bir çalışmaya rastlanmamıştır (kaynak bulunamadı). Bileşen düzeyi çoğaltma, programatik sentetik saat üretiminin gerçek veriye katkısı (yalnızca el yazısı kelimelerinde sentetik üretimin n=20 veride katkı sağladığı bildirilmiştir9), Mixup/CutMix ile AutoAugment/RandAugment/TrivialAugment'ın çizimlere uygunluğu ve çevrimiçi vs. çevrimdışı çoğaltmanın kaç katlık çoğaltmayla kıyaslanması konularında da doğrudan CDT çalışması bulunamamıştır (kaynak bulunamadı). Kavramsal olarak Mixup/CutMix iki saati üst üste bindirip yarıya böleceğinden ibre ve kadran yapısını bozar.  
**GAN/Difüzyon, sınıf dengeleme ve sızıntı:** Karras ve ark. (2020), sınırlı veriyle eğitilen GAN'larda ayırt edici ağın aşırı öğrendiğini ve eğitimin ıraksadığını göstermiştir67. Yalnızca 49 (kontrol sınıfında 10\) görüntüyle sıfırdan GAN veya difüzyon eğitimi istikrarlı değildir; dış veriyle ön eğitimli modeller ise proje kısıtlarına aykırıdır. Azınlık sınıfını dengeleyici çoğaltma (PMC9049046'da CIND/demans sınıfına 20× daha fazla çoğaltma: 400 vs. 20 görüntü8; Heriot-Watt 2026 PD çizim çalışmasında eğitim katında kontrolleri hasta sayısına eşitleme68) uygulanmakla birlikte, bunu sınıf ağırlıklandırma veya *focal loss* ile karşılaştıran bir CDT çalışması bulunamamıştır (kaynak bulunamadı). Buna karşın **bölme öncesi sızıntı** kesin biçimde belgelenmiştir: Vandewiele ve ark. (2020/2021) rastgele gürültülü 10.000 örneklik dengesiz (90:10) veride aşırı örnekleme (SMOTE) bölmeden **önce** yapıldığında AUC'nin **0,95**'e fırladığını, bölmeden **sonra** yapıldığında ise gerçek rastgele düzey olan **0,48**'e (aşırı örneklemessiz **0,49**) düştüğünü göstermiştir20. Bu nedenle tüm çoğaltma işlemleri çapraz doğrulama bölmesinden **sonra** ve yalnızca eğitim katında yapılmalıdır8.

### **S6. Dış Veri Olmadan Çok Küçük ve Dengesiz Veri (49 Görüntü, \~4:1)**

Bu ölçekte büyük derin ağları sıfırdan eğitmek savunulamaz: IJRIAS (2026) çalışmasında n=20 gerçek el yazısı örneğinde veri çoğaltmaya rağmen CRNN modeli WER=1,0000 (sıfır kelime doğruluğu) vermiş9, PCT çalışması ise sıfırdan CNN eğitmenin aşırı öğrenmeye yol açtığını vurgulamıştır10. Aynı CDT veri seti üzerinde el yapımı öznitelikler \+ klasik ML ile sıfırdan küçük CNN'i doğrudan kıyaslayan bir makale bulunamamış olsa da (kaynak bulunamadı), küçük veride en savunulabilir hat **el yapımı uzamsal/geometrik saat öznitelikleri \+ klasik makine öğrenmesi** yaklaşımıdır. Shin ve ark. n=29 çocukla 30 öznitelik \+ SFFS seçimi \+ Random Forest kullanarak %93,10 doğruluk (AUC 0,930) bildirmiştir17. Statik saat çizimlerinden çıkarılabilecek dış verisiz öznitelikler de mevcuttur: HEALTHINF (2024) polar Hough \+ k-means (k=2) ibre açıları, dikey (±7,5°) ve yatay (±20,0°) simetri çizgileri ve rakam aralığı varyasyon katsayısını (![][image2]) tanımlamıştır11; Harbi ve ark. (2015) bileşen boyutları, ağırlık merkezi mesafeleri ve bileşen-merkez açılarını SVM ile kullanmıştır18; ClockNet (2026, hakemsiz) 19 düğüm arasında $w(i,j)=\exp (-d(i,j))$ ağırlıklı ağ ve graf Laplasyen tanımlamıştır49; PulseKey statik şekil kompaktlığı ve simetri ölçmektedir69. Keşifsel CNN kolu için sığ mimariler (Alzheimers-Clock-Drawing: 24→8→2 filtreli 2 artık blok70; HEALTHINF 3 bloklu küçük CNN11) referans alınabilir; ancak n=49 eğitim katlarında (n≈39, yalnızca 8 kontrol) derin ağaçlı LightGBM veya çok katmanlı ağlar kolayca ezberleyeceğinden L2 düzenli Lojistik Regresyon, Lineer SVM ve sığ Random Forest öncelenmelidir.  
**Senaryo A (ImageNet ön eğitimli ağırlık serbestse):** PMC9049046 MobileNetV2'nin tüm ön eğitimli katmanlarını dondurup Global Average Pooling (GAP) sonrasında yalnızca son katmanı eğitmiş ve çıktıyı Lojistik Regresyon ile birleştirmiştir8. PCT çalışmasında ise ImageNet doğruluğu daha düşük olan GoogLeNet'in ResNet-50 ve Inception-v3'ü geçerek en yüksek AUROC'yi alması, siyah-beyaz çizimlerin doğal fotoğraflardan farklı olduğunu ve çok derin ön eğitimli ağların avantaj sağlamadığını göstermiştir10. Son olarak, n\<50 çizim veya CDT verisinde **few-shot/metrik öğrenme** (Siamese, Prototypical) veya **dış verisiz kendi kendine denetimli öğrenmenin (SSL)** etkinliğini inceleyen bir kaynağa rastlanmamıştır (kaynak bulunamadı).

### **S7. Küçük Örneklemde Değerlendirme ve Kısayol Denetimi**

n\<100 örneklemlerde tek bir sabit eğitim/test ayrımı yüksek varyans taşır ve yanıltıcı sonuçlar üretir19. Varoquaux, küçük örneklemlerde çapraz doğrulamanın çok geniş hata çubukları verdiğini göstermiştir21. **Vabalas ve ark. (2019)** ise özellik seçimi veya hiperparametre araması dış katlara sızdığında küçük örneklem başarımının yapay olarak şiştiğini ve bunun **iç içe çapraz doğrulama (nested CV)** ile giderildiğini ortaya koymuştur25. *Frontiers in Medicine* (2026) tekil ayrım yerine tekrarlı CV'yi savunurken19, Shin ve ark. n=29 çocukta LOOCV uygulamıştır17. Her ne kadar n\<100 CDT verisinde bootstrap güven aralığı ve permütasyon testini kıyaslayan özel bir çalışma bulunamamış olsa da (kaynak bulunamadı), tekrarlı tabakalı CV katları üzerinden dağılım/güven aralığı sunmak Varoquaux'nun hata çubuğu uyarısının doğrudan gereğidir24. (Veri setimizde her çocuğa ait tek görüntü olduğu varsayılırsa kat bölmesi kişi düzeyine karşılık gelir; aksi durumda mutlaka katı kişi-düzeyi grup bölmesi uygulanmalıdır68.)  
**Kısayol öğrenme ve karıştırıcı tespiti:** Geirhos ve ark. (2020), derin ağların asıl sinyal yerine veri setindeki kolay ama sahte ipuçlarını (arka plan, doku, parlaklık) öğrenebildiğini göstermiştir21. **DeGrave, Janizek ve Lee (2021)**, tıbbi radyografide modellerin hastalık yerine çekim oturumu/cihaz farklarını öğrendiğini belirginlik haritaları ve çapraz kurum testleriyle ortaya çıkarmıştır22. Benzer biçimde, malzeme kusuru sınıflandırmasında karıştırıcıyı yakalamak için **ablasyon çalışması \+ Grad-CAM** birlikte kullanılmıştır74. Projemizde iki sınıf arası parlaklık farkının modele sızıp sızmadığını denetlemek için: (1) yalnızca ortalama parlaklık, kontrast ve arka plan kenar pikselleriyle eğitilen "kör" bir temel model kurulmalı; (2) saat içi maskelenmiş (yalnız arka plan) vs. saat dışı maskelenmiş görüntülerle ablasyon yapılmalı; (3) Grad-CAM/belirginlik haritalarının kağıt zeminine değil ibre ve rakamlara odaklandığı doğrulanmalıdır22.

### **S8. CDT İçin Kullanılan Modeller ve Optimizasyon**

CDT literatüründe VGG16, ResNet-152, DenseNet-1216, MobileNetV28, U-Net (bölütleme için; MNIST ve 238 dış gönüllü verisi nedeniyle **"bu projede uygulanamaz (dış veri gerekir)"**)5, GoogLeNet/Inception-v3 (PCT)10, Vision Transformer (ViT)77 ve küçük özel CNN'ler11 kullanılmıştır. Ancak büyük veri setlerinde elde edilen yüksek performanslar (%96,65–%98,546; \>40.000 görüntüde %90,1 dengeli doğruluk7) n=49 veriye taşınamaz; yalnızca mimari ve optimizasyon referansıdır.  
Eğitim ve optimizasyon ayrıntıları eksiksiz raporlanan iki referans model bulunmaktadır. Birincisi PMC9049046 (n=3.423) modelidir: 128×128×3 girdi (/255 ölçekleme), ImageNet ağırlıkları tamamen dondurulmuş MobileNetV2 \+ Global Average Pooling \+ Softmax, Binary Cross-Entropy kaybı, lr=3×10⁻⁴, 400 epok, batch size 32, Lojistik Regresyon düzenlileştirmesi λ=1 ve hiperparametre araması için random search kullanmıştır8. İkincisi Alzheimers-Clock-Drawing (n=196) deposudur: \[2×175\] girdi üzerinde 2 artık bloklu 2D CNN (24→8→2 filtre), Cross-Entropy kaybı, Adam optimizer (lr=0,001, β=(0,9, 0,999)), L2 düzenlileştirme (0,0005), 25\. ve 40\. epokta öğrenme oranını 0,1 ile çarpan çizelge ve 50 epok kullanmıştır70. Buna karşılık CDT'de olasılık kalibrasyonu, focal loss, erken durdurma eşikleri ve test zamanı çoğaltmanın (TTA) küçük verideki katkısını ölçen bir çalışma bulunamamıştır (kaynak bulunamadı). Küçük veride asıl belirleyici unsurlar; tam bağlı katmanlar yerine GAP ve katman dondurma8, L2 düzenlileştirme8 ve yüksek boyutlu piksel yerine seçilmiş kompakt geometrik özniteliklerde klasik ML kullanılmasıdır17.

### **S9. Açıklanabilirlik ve Karar Destek**

Görsel CDT modellerinde açıklanabilirlik hem klinik şeffaflık hem de parlaklık kısayolu denetimi için temeldir. Mayne, Rogers, Sami ve de la Iglesia (UEA), CDT sınıflandırmasında **Integrated Gradients \+ SmoothGrad** yönteminin diğer belirginlik haritalarından görsel ve istatistiksel olarak üstün sonuç verdiğini bildirmiştir75. Sato ve ark. (2022) NHATS DNN tahminlerini görsel olarak doğrulamış7, diğer XAI çalışmaları ise Grad-CAM'in modelin ilgisiz arka plana bakıp bakmadığını yakalamadaki rolünü vurgulamıştır78. El yapımı veya dijital kalem özniteliklerinde ise **SHAP** hem dijital CDT modellerinde80 hem de HEALTHINF (2024) puanlama hattında82 kullanılmıştır.  
Klinik uzmanlar arası güvenirlik Erden ve ark.'da Shulman için 0,96, Manos-Wu için 0,8930; Ghanizadeh ve Safavi'de (2013) üç görev için 0,88, 0,69 ve 0,86 düzeyindedir2. Bu nedenle sistem bir tanı koyucu değil, belirsiz durumları işaretleyen bir karar destek prototipi olmalıdır. NIH-CARD/clock\_collector prototipi arayüz tasarımında "tanı koymaz, tıbbi cihaz değildir" uyarısını açıkça gösterir, okunan bileşenleri gerekçesiyle listeler ve belirsiz okumaları işaretler83. Çocuk çizim verilerinde **KVKK veya GDPR** uyumluluğunu özel olarak ele alan hakemli bir çalışma bu taramada bulunamamıştır (kaynak bulunamadı); ancak teknik gizlilik açısından image\_format.py'daki gibi kimlik/tarih metinlerini kırpmayla dışlamak12 ve transient\_output.py'daki gibi geçici dosyaları analiz sonrası hemen silerek kalıcı görüntü tutmamak83 uygulanabilir gizlilik önlemleridir.

### **S10. Kod Kaynakları**

CDT analizi, geometrik/graf öznitelik çıkarımı, arayüz ve sızıntı denetimi için yedi açık kaynak GitHub deposu doğrulanmıştır (NIH-CARD/clock\_collector12, JesunAhmadUshno/drawing-modality-test69, trebledawson/Alzheimers-Clock-Drawing70, shariq-mohammed/clocknet49, noc-lab/CDT86, Dadakskn87 ve GillesVandewiele/EHG-oversampling88). Bu depoların yalnızca kod mantığı uyarlanabilir; içlerindeki veri kümeleri ve clock\_collector'daki harici Vision-LLM API çağrıları (claude-opus-4-883) dış veri/model yasağı nedeniyle kullanılamaz. Ayrıntılar **Bölüm 7** tablosundadır.

## **3\. Önerilen Hat (Senaryo A ve Senaryo B Ayrı)**

Bu karar destek hattı, dış veri kullanmadan 49 akıllı telefon fotoğrafı için tasarlanmıştır; **sistem tanı koymaz**83.

### **Saat Kırpma ve Ön İşleme (Senaryo A ve B Ortak)**

İlk aşamada sınıf etiketleri gizlenerek (**etiket körü**) Gauss bulanıklaştırma \+ **Hough Daire Dönüşümü** ile saat adayı önerilir ve uzman/geliştirici onayıyla çember çapının %10–15 fazlasını kapsayan kare kırpma uygulanır; sayfadaki aritmetik işlemler, diğer yazılar ve kimlik bilgileri tamamen dışlanır11. İkinci aşamada oturumlar arası parlaklık farkını silmek için: (1) gerekirse kırpılmış alan çevresinde basit perspektif hizalama; (2) **Bako ve ark. (2017)** yerel blok gölge haritasıyla aydınlatma normalizasyonu13; (3) **Sauvola** yerel adaptif ikilileştirme ile arka planı tamamen saf beyaza, kalem izini saf siyaha indirgeme15; (4) en-boy oranını bozmadan kare tuvale beyaz dolgu ve 128×128 yeniden boyutlandırma (CNN kolu için) uygulanır8.

### **Veri Çoğaltma Politikası (Yalnızca Eğitim Katında)**

Çoğaltma, sızıntıyı önlemek amacıyla mutlaka çapraz doğrulama bölmesinden **sonra** yalnızca eğitim katında uygulanır ve doğrulama/test katlarında **yalnızca orijinal görüntüler** değerlendirilir8. Eğitim katındaki azınlık sınıfı (n≈8 sağlıklı), çoğunluk sınıfı (n≈31 DEHB) sayısına yaklaşacak biçimde dengelenir8.

| Dönüşüm | Parametre Aralığı | Dayanak Kaynak | Anlamı Bozar mı? | Uygulama Sırası |
| :---- | :---- | :---- | :---- | :---- |
| Küçük döndürme | ±10° | PMC9049046 (Kaynak 14\)8 | Hayır (90°/180° bozar) | 1 (Geometrik) |
| Ölçek / yakınlaştırma | ±%15 | PMC9049046 (Kaynak 14\)8 | Hayır | 2 (Geometrik) |
| Merkez öteleme | ±%5–%8 (tuval dolguyla) | PMC9049046 uyarlaması8 | Hayır (kadran kesilmedikçe) | 3 (Geometrik) |
| Projektif eğim (hafif) | Tek eksende, köşe oranları 0,5×–2,0× içinde dar aralık | arXiv:1812.11894v1 (Kaynak 43\)61, Kızılırmak (Kaynak 44\)65 | Aşırı eğimde evet, hafif aralıkta hayır | 4 (Tekli seçim, p=0,5) |
| Elastik deformasyon | Düşük genlik, yumuşak Gauss çekirdeği | Simard 2003 (Kaynak 42\)61, Kızılırmak (Kaynak 44\)65 | Yüksek genlikte rakam bozar; düşükte hayır | 5 (Tekli seçim, p=0,5) |
| Gauss bulanıklık/gürültü | Düşük sigma (ikilileştirme öncesi) | IJRIAS 2026 (Kaynak 45\)9 | Hayır | 6 (Fotometrik, ikili öncesi) |
| Yatay/dikey çevirme; 90°/180° | **UYGULANMAZ (Yasak)** | Shorten 2019 (Kaynak 46\)60, PMC5619209 (Kaynak 26\) | **EVET** (rakam sırasını ve saati bozar) | — |

### **Sınıflandırma Kolları — Senaryo B ve Senaryo A**

**Senaryo B (Hiç Dış Bilgi Yok — Birincil Savunulabilir Hat):** Kol (a) kapsamında saat çemberi ve merkezinden polar dönüşüm \+ Hough çizgi \+ k-means (k=2) ile ibre açıları/uzunluk oranları; bağlı bileşenlerden dikey/yatay simetri sapması, rakam küme sayısı, açısal aralık varyasyon katsayısı (![][image2]), bileşen-merkez mesafe/açıları ve ClockNet uzamsal graf özetleri çıkarılır11. Bunlar SFFS/L1-L2 seçimiyle Lojistik Regresyon, Lineer/RBF SVM ve sığ Random Forest (max\_depth=3–4) ile sınıflandırılır17. Kol (b) keşifsel kolunda 2 artık bloklu (8–16 filtreli), GAP katmanlı sığ bir PyTorch CNN denenir11. Kol (c) iki aşamalı hatta dış MNIST verisi yasak olduğundan rakam tanıma yerine **etiketsiz bileşen bölütlemesi** (çember/kadran içi-dışı dağılım, sol üst kadran yoğunluğu23, 2 ibre geometrisi) ardından klasik sınıflandırıcı çalıştırılır11. Kol (d) ise Kol (a) ve (c) olasılıklarını düzenli Lojistik Regresyon ile birleştirir.  
**Senaryo A (ImageNet Ön Eğitimli Ağırlık Kullanılabilirse):** Kol (b-A) olarak ImageNet ağırlıklı **MobileNetV2** (veya **GoogLeNet**10) tüm evrişim katmanları **tamamen dondurulmuş** biçimde özellik çıkarıcı olarak kullanılır ve GAP sonrası L2 düzenli Lojistik Regresyon/SVM ile sınıflandırılır8. Kol (d-A) topluluğunda ise donmuş CNN olasılık skoru, Senaryo B'deki el yapımı geometrik özniteliklerle Lojistik Regresyon çatısında birleştirilir8.

### **Değerlendirme, Kısayol Denetimi ve Arayüz**

5×10 tekrarlı tabakalı 5-katlı CV (hiperparametre araması varsa nested CV) ve LOOCV üzerinden yalnızca orijinal görüntülerde F1, MCC, PR-AUC, duyarlılık, özgüllük ve dağılım aralıkları raporlanır17. Ek olarak ortalama parlaklıkla eğitilen "kör" temel model ve saat maskeli/maskesiz ablasyonlarla kısayol denetimi22, SHAP80 ve Grad-CAM/Integrated Gradients75 açıklamaları üretilir; Hough dairesi veya ibre tespiti güven eşiğinin altında kaldığında arayüz "Analiz Edilemedi" çıktısı verip geçici dosyaları siler83.

## **4\. Okuma Listesi (Öncelik Sırasıyla İlk 15 Kaynak)**

> 1. **Ghanizadeh & Safavi (2013).** Clock face drawing test performance in children with ADHD. *Basic and Clinical Neuroscience*, 4(1), 50–56. — **DOI/URL:** DOI doğrulanamadı; https\://pubmed.ncbi.nlm.nih.gov/25337328/ — **Açık PDF:** https\://pmc.ncbi.nlm.nih.gov/articles/PMC4202561/ — **Katman:** \[DOĞRUDAN\] — **Sorular:** S1, S2, S9. — *Neden okumalıyım:* Çocuk DEHB popülasyonunda CDT üzerine en geniş vaka-kontrol çalışmasıdır (n=286). Hangi çizim bileşenlerinin (rakamlar ve ibreler) DEHB'yi ayırıp hangilerinin (kontur ve merkez) eş değişkenler sonrası ayırmadığını görgül olarak ortaya koyar1.  
> 2. **Hynd, G. W. ve ark. / Kibby, Cohen (1999).** Clock drawing performance in children with attention deficit hyperactivity disorder. *Archives of Clinical Neuropsychology*, 14(8), 690–691. — **DOI/URL:** DOI doğrulanamadı; https\://www\.researchgate.net/publication/240249570\_Clock\_drawing\_performance\_in\_children\_with\_attention\_deficit\_hyperactivity\_disorder — **Açık PDF:** Ücretli / tam bildiri erişimi doğrulanamadı (yalnızca özet) — **Katman:** \[DOĞRUDAN\] — **Sorular:** S1. — *Neden okumalıyım:* DEHB'nin Dikkatsiz ve Bileşik alt tipleri arasında CDT performans farkı bulunmadığını gösteren öncü pediatrik çalışmadır. Projedeki ikili sınıflandırma tasarımında alt tip ayrımı yapılamamasının klinik bağlamını anlamak için temeldir4.  
> 3. **Cohen, Ricci, et al. (2000).** Children's clock drawings: A new scoring system and developmental trends. — **DOI/URL:** DOI doğrulanamadı; https\://pubmed.ncbi.nlm.nih.gov/10980669/ — **Açık PDF:** Kısmi ön izleme (https\://www\.researchgate.net/publication/295786087\_Children's\_clock\_drawings\_A\_new\_scoring\_system\_and\_developmental\_trends); yayıncı ücretli — **Katman:** \[ÇOCUK-CDT\] — **Sorular:** S1, S2. — *Neden okumalıyım:* 6–12 yaş çocuklarda saat kurgulama, sol üst kadran ihmali ve rakam aralığı eşitliğinin hangi yaşta oturduğunu gösteren temel gelişim normu kaynağıdır. Veri setimizde bireysel yaş bilinmediği için gelişimsel karıştırıcıları tartışmanın ana dayanağıdır23.  
> 4. **Gündüz, H., Baykuzu Gündüz, G., Kaya, H., İnal, Ö., Gülveren, H., & Cangöz Tavat, B. (2021).** Norm Determination Study of Trail Making Test, Enhanced Cued Recall Test and Clock Drawing Test for Turkish Sample Between 6-18 Years of Age. *Archives of Neuropsychiatry*, 58(4), 314–320. — **DOI/URL:** DOI doğrulanamadı; https\://pmc.ncbi.nlm.nih.gov/articles/PMC8665290/ — **Açık PDF:** https\://www\.noropsikiyatriarsivi.com/sayilar/2021/aralik/58\_4/en/npa\_58\_4\_314-320.pdf — **Katman:** \[ÇOCUK-CDT\] — **Sorular:** S2. — *Neden okumalıyım:* 6–18 yaş Türkiye örnekleminde saat çizme becerisinin yerel yaş normlarını sunan birincil kaynaktır. Veri setinin yerel klinik bağlamda yorumlanması ve yaş karıştırıcısının tartışılması için okunmalıdır44.  
> 5. **Erden, G. ve ark. (yıl doğrulanamadı).** Saat Çizme Testinin Çocuk ve Ergenler için Gelişimsel ve Klinik Gösterge Olarak Kullanımı. *AYNA Klinik Psikoloji Dergisi*. — **DOI/URL:** DOI doğrulanamadı; https\://dergipark.org.tr/en/pub/ayna/article/922888 — **Açık PDF:** https\://dergipark.org.tr/en/download/article-file/1720744 — **Katman:** \[ÇOCUK-CDT\] — **Sorular:** S1, S2, S9. — *Neden okumalıyım:* Türkiye'de norm ve özel eğitim tanı gruplarında Shulman ile Manos ve Wu puanlama sistemlerinin yargıcılar arası güvenirliklerini (0,96 ve 0,89) ve yaşa göre ayrım gücünü verir. Türkçe klinik raporlama ve uzman uyumu çerçevesi için kritik bir yerli kaynaktır30.  
> 6. **Shin, J., Maniruzzaman, M., & Uchida, Y. (yıl doğrulanamadı).** Handwriting-Based ADHD Detection for Children Having ASD Using Machine Learning Approaches. *IEEE Access*. — **DOI/URL:** DOI doğrulanamadı; https\://www\.researchgate.net/publication/372970172\_Handwriting-Based\_ADHD\_Detection\_for\_Children\_Having\_ASD\_Using\_Machine\_Learning\_Approaches — **Açık PDF:** Açık ön izleme (ResearchGate); IEEE Xplore durumu doğrulanamadı — **Katman:** \[DOĞRUDAN\] — **Sorular:** S1, S6, S7. — *Neden okumalıyım:* Yalnızca n=29 çocukluk çağı çizim verisiyle el yapımı öznitelikler, SFFS seçimi, Random Forest ve LOOCV kullanarak yüksek başarım sağlayan en yakın küçük-veri makine öğrenmesi şablonudur. Bizim n=49 örneğimizde klasik ML kolunun neden derin öğrenmeden daha savunulabilir olduğunu somutlaştırır17.  
> 7. **HEALTHINF (2024, yazar ve başlık doğrulanamadı).** SciTePress 123820 (Hough dairesi, polar ibre tespiti ve 28×28 CNN ile CDT puanlama). *HEALTHINF 2024 \- 17th International Conference on Health Informatics*. — **DOI/URL:** DOI doğrulanamadı; https\://www\.scitepress.org/publishedPapers/2024/123820/pdf/index.html — **Açık PDF:** https\://www\.scitepress.org/publishedPapers/2024/123820/pdf/index.html — **Katman:** \[CDT-KOMŞU\] — **Sorular:** S3, S4, S6, S8, S9. — *Neden okumalıyım:* Hough dairesiyle saat kırpma, polar dönüşüm \+ k-means (k=2) ile ibre tespiti ve rakam aralığı varyasyon katsayısı (v) gibi dış veri gerektirmeyen geometrik algoritmaları sunar. Senaryo B'deki el yapımı öznitelik kolunun doğrudan çekirdeğini oluşturur11.  
> 8. **Yazar/yıl doğrulanamadı (PMC9049046).** An AI-assisted Method for Dementia Detection Using Images from the Clock Drawing Test. *PubMed Central*. — **DOI/URL:** DOI doğrulanamadı; https\://pmc.ncbi.nlm.nih.gov/articles/PMC9049046/ — **Açık PDF:** https\://pmc.ncbi.nlm.nih.gov/articles/PMC9049046/ — **Katman:** \[CDT-KOMŞU\] — **Sorular:** S2, S5, S6, S8. — *Neden okumalıyım:* Senaryo A için MobileNetV2 katman dondurma, GAP ekleme, ±10° döndürme / ±%15 yakınlaştırma ve 20× azınlık sınıf çoğaltma parametrelerini eksiksiz vermektedir. Ayrıca yalnızca Yaş modelinin %89,3 AUC alması üzerinden yaş karıştırıcısının tehlikesini nicel olarak gösterir8.  
> 9. **Harbi, Z. et al. (2015).** Segmentation of Clock Drawings Based on Spatial and Temporal Features. *Procedia Computer Science*, 60, 1640–1648. — **DOI/URL:** DOI doğrulanamadı; https\://www\.researchgate.net/publication/282815058\_Segmentation\_of\_Clock\_Drawings\_Based\_on\_Spatial\_and\_Temporal\_Features — **Açık PDF:** Açık erişim (*Procedia* / ResearchGate) — **Katman:** \[CDT-KOMŞU\] — **Sorular:** S3, S6. — *Neden okumalıyım:* Saat çizimindeki konturları rakamlar ve ibreler olarak ayırmak için bileşen-merkez mesafesi, açı ve çevre kutusu oranları gibi uzamsal öznitelikleri SVM ile birleştirir. Statik görüntülerde rakam-ibre bileşen bölütlemesi kurmak için uyarlanabilir18.  
> 10. **Bako, S. et al. (2017).** Removing Shadows from Images of Documents. — **DOI/URL:** DOI doğrulanamadı; https\://www\.researchgate.net/publication/314664539\_Removing\_Shadows\_from\_Images\_of\_Documents — **Açık PDF:** Tam metin erişimi doğrulanamadı (ResearchGate) — **Katman:** \[YÖNTEM\] — **Sorular:** S4. — *Neden okumalıyım:* Derin öğrenme ve dış eğitim verisi gerektirmeden yerel blok tahminleriyle gölge haritası çıkarıp belge aydınlatmasını düzelten klasik algoritmayı sunar. Veri setimizdeki iki sınıf arası çekim oturumu parlaklık farkını azaltmak için birincil ön işleme adımıdır13.  
> 11. **Yazar/yıl doğrulanamadı (Jurnal RESTI 6982).** Başlık doğrulanamadı (Kamera belge görüntülerinde Otsu ve Sauvola eşiklemesi, n=200). *Jurnal RESTI*. — **DOI/URL:** DOI doğrulanamadı; https\://jurnal.iaii.or.id/index.php/RESTI/article/download/6982/1248 — **Açık PDF:** https\://jurnal.iaii.or.id/index.php/RESTI/article/download/6982/1248 — **Katman:** \[YÖNTEM\] — **Sorular:** S4. — *Neden okumalıyım:* Kamera ile çekilmiş belgelerde küresel Otsu ile yerel adaptif Sauvola eşiklemesini doğrudan kıyaslamakta ve Sauvola'nın düzen/sınır tutarlılığını daha iyi koruduğunu göstermektedir. Telefon fotoğraflarında kalem izini arka plan gölgesinden ayırmak için uygulanmalıdır15.  
> 12. **Kızılırmak, F. (yıl doğrulanamadı).** Offline Handwriting Recognition Using Deep Learning with Emphasis on Data Augmentation Effects. *Sabancı Üniversitesi Yüksek Lisans Tezi*. — **DOI/URL:** DOI yok; https\://research.sabanciuniv.edu/47179/1/10483904.pdf — **Açık PDF:** https\://research.sabanciuniv.edu/47179/1/10483904.pdf — **Katman:** \[YÖNTEM\] — **Sorular:** S5. — *Neden okumalıyım:* El yazısı ve çizim görüntülerinde okunabilirliği bozmadan affin (makaslama/döndürme), elastik deformasyon ve perspektif dönüşümlerini p=0,5 ile tekil olarak uygulama protokolünü tanımlar. Projedeki güvenli veri çoğaltma hattının parametre tasarımına rehberlik eder65.  
> 13. **Vandewiele, G., Dehaene, I., Kovács, G., et al. (2020/2021).** Overly Optimistic Prediction Results on Imbalanced Data: a Case Study of Flaws and Benefits when Applying Over-sampling. *arXiv:2001.06296* / *Artificial Intelligence in Medicine*, 111, 101987\. — **DOI/URL:** DOI doğrulanamadı; https\://arxiv.org/abs/2001.06296 — **Açık PDF:** https\://arxiv.org/abs/2001.06296 — **Katman:** \[YÖNTEM\] — **Sorular:** S5, S7. — *Neden okumalıyım:* Bölme öncesi aşırı örneklemenin tamamen rastgele gürültüde bile test AUC değerini 0,48'den 0,95'e şişirdiğini göstermektedir. Çapraz doğrulamada veri çoğaltmanın yalnızca eğitim katı içinde yapılması kuralının temel gerekçesidir20.  
> 14. **Vabalas, A., Gowen, E., Poliakoff, E., & Casson, A. J. (2019).** Machine learning algorithm validation with a limited sample size. *PLoS ONE*, 14(11), e0224365. — **DOI/URL:** DOI doğrulanamadı; ikincil hakemli atıflar üzerinden doğrulandı (PMC10722570) — **Açık PDF:** PLoS ONE açık erişim dergisidir (doğrudan PDF bağlantısı bu oturumda açılmadı) — **Katman:** \[YÖNTEM\] — **Sorular:** S6, S7. — *Neden okumalıyım:* n\<100 örneklemlerde özellik seçimi ve hiperparametre ayarından kaynaklanan şişmiş doğruluk hatalarını ve bunları ortadan kaldıran iç içe çapraz doğrulama (nested CV) protokolünü ortaya koyar. n=49 veri setinde savunulabilir değerlendirme düzeni kurmak için zorunludur25.  
> 15. **DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021).** AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*, 3, 610–619. — **DOI/URL:** DOI doğrulanamadı; ikincil hakemli atıflar üzerinden doğrulandı (PMC10722570) — **Açık PDF:** Ücretli, kütüphane erişimi gerekir — **Katman:** \[YÖNTEM\] — **Sorular:** S4, S7, S9. — *Neden okumalıyım:* Farklı çekim oturumlarından gelen tıbbi görüntülerde modellerin klinik sinyal yerine parlaklık/çekim koşullarını kısayol olarak öğrendiğini ve bunun belirginlik haritalarıyla nasıl denetlendiğini gösterir. İki sınıf arası parlaklık farkı taşıyan projemizin doğrulama denetimi için temeldir22.

## **5b. Yöntem Kartları (Okuma Listesindeki 15 Kaynak)**

Aşağıdaki kartlar Okuma Listesi'ndeki ilk 15 kaynak için **yalnızca erişilen metin ve özetlerden** derlenmiştir; erişilen parçada bulunmayan alanlar tahmin edilmeden açıkça belirtilmiştir.

### **Kart 1: Ghanizadeh & Safavi (2013)**

> 1

> * **Erişim durumu:** Kısmi Tam Metin Parçası (PMC4202561 ve ResearchGate)  
> * **Ön işleme adımları:** Yok (kağıt-kalem klinik puanlama)1.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Yok (üç ayrı test formu: Serbest Çizim, Önceden Çizilmiş Kontur, Önceden Çizilmiş Saat)1.  
> * **Çıkarılan öznitelikler:** 4 klinik alt ölçek puanı (Contour score, Numbers score, Hands setting score, Center score), DSM-IV dikkatsizlik ve hiperaktivite/dürtüsellik puanları (0–27), WISC-3 Vocabulary ve Block Design alt test puanları, yaş, cinsiyet, el tercihi1.  
> * **Model/mimari:** Grup üyeliğini kestiren lojistik regresyon modelleri1.  
> * **Eğitim ayarları:** İstatistiksel regresyon (ML hiperparametresi yok).  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Yaş ve cinsiyet oranı eşleştirilmiş kontrol grubu (95 DEHB, 191 kontrol)3.  
> * **Split ve doğrulama protokolü:** Vaka-kontrol istatistiksel karşılaştırma; 30 saat üzerinde değerlendiriciler arası güvenirlik (0,88, 0,69, 0,86)2.  
> * **Sonuçlar:** Tablo 2 (Serbest): Numbers p=0,003, Exp(B)=1,5; Hands p=0,03, Exp(B)=1,5; Contour p=0,4; Center p=0,9; Vocabulary/Perf IQ p=0,001. Tablo 3 (Önceden konturlu): Numbers p=0,01, Exp(B)=1,3; Hands p=0,4. Tablo 4 (Önceden saatli): Hands p=0,02, Exp(B)=1,8 (Tablo 1–4, PMC4202561)1.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Otomatik yazılım kodu yoktur; ancak el yapımı özniteliklerde kontur yuvarlaklığından ziyade **rakam yerleşimi** ve **ibre ayarlamaya** odaklanılması gerektiğini doğrudan belirler1.

### **Kart 2: Hynd, G. W. ve ark. / Kibby, Cohen (1999)**

> 4

> * **YALNIZCA ÖZET**  
> * **Ön işleme adımları:** Özette yok.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Özette yok.  
> * **Çıkarılan öznitelikler:** Edmonds ve ark. saat yüzü yapılandırma (clock construction) ve zaman kavramsallaştırma (conceptualization of time) puanları; WCST perseveratif hatalar ve diğer nöropsikolojik ölçekler4.  
> * **Model/mimari:** Karma faktörlü ANOVA ve geriye doğru regresyon (backward regression)4.  
> * **Eğitim ayarları:** Özette yok.  
> * **Veri çoğaltma:** Özette yok.  
> * **Sınıf dengesizliği çözümü:** Eşit gruplar (41 DEHB: 16 PI, 25 C; 41 kontrol)4.  
> * **Split ve doğrulama protokolü:** Yaş, cinsiyet ve el tercihi eşleştirilmiş vaka-kontrol tasarımı4.  
> * **Sonuçlar:** ADHD-PI vs. ADHD-C farkı yok (ps \> 0,10); DEHB vs. kontrol hem yapılandırma hem ibre yerleştirmede anlamlı fark (ps \< 0,01)4.  
> * **Kod/veri bağlantısı:** Özette yok.  
> * **Projeye uyarlanabilirlik:** Doğrudan kod içermez; DEHB alt tiplerinin ayrı sınıflanmasının güç olacağını ve ikili etiketleme kararının klinik karşılığını destekler4.

### **Kart 3: Cohen, Ricci, et al. (2000)**

> 1

> * **Erişim durumu:** Kısmi Tam Metin Parçası (ResearchGate ve PubMed)  
> * **Ön işleme adımları:** Yok (kağıt-kalem test).  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Yok (serbest "3:00" ve iki önceden çizilmiş saat: "9:30" ve "10:20")23.  
> * **Çıkarılan öznitelikler:** 13 puanlık saat yüzü yapılandırma puanı, 4 kadran için ihmal oranları, rakam ters çevirme, silme/ikinci deneme oranı, rakam aralığı eşitliği, tam/yarım/dakika zaman ayarlama puanları23.  
> * **Model/mimari:** Yaşa göre betimsel ve karşılaştırmalı istatistiksel analiz23.  
> * **Eğitim ayarları:** Yok.  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Erişilen parçada yok.  
> * **Split ve doğrulama protokolü:** 6–12 yaş kesitsel yaş grupları23.  
> * **Sonuçlar:** 6 yaş ortalama 8/13 puan, %65 silme; 6–7 yaş kadran ihmali sol üst %84, sol alt %58, sağ alt %29, sağ üst %0; 8 yaş %99 ihmal yokluğu ve saat/yarım/dakika başarısı %90/%92/%80; 10 yaş %82 saat yüzü kurgusu; 6–11 yaş rakam aralığı gelişimi (ps \< 0,05)23.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Yaş bilinmeyen veri setimizde sol üst kadran ihmalinin 6–7 yaş normal gelişiminde de sık görüldüğünü hatırlatan kritik yorumlama referansı olarak kullanılmalıdır23.

### **Kart 4: Gündüz et al. (2021)**

> 44

> * **YALNIZCA ÖZET** *(Erişilen tarama parçasında yalnızca başlık, yazarlar, dergi ve kurumsal bilgiler mevcuttur)*  
> * **Ön işleme adımları:** Özette yok.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Özette yok.  
> * **Çıkarılan öznitelikler:** Özette yok.  
> * **Model/mimari:** Özette yok.  
> * **Eğitim ayarları:** Özette yok.  
> * **Veri çoğaltma:** Özette yok.  
> * **Sınıf dengesizliği çözümü:** Özette yok.  
> * **Split ve doğrulama protokolü:** Özette yok (6–18 yaş Türk norm örneklemi44).  
> * **Sonuçlar:** Özette yok.  
> * **Kod/veri bağlantısı:** Özette yok.  
> * **Projeye uyarlanabilirlik:** Açık erişimli PMC8665290 PDF'i indirilip Türkiye norm eşikleri proje raporunun tartışma bölümüne eklenmelidir45.

### **Kart 5: Erden ve ark. (yıl doğrulanamadı, DergiPark 922888\)**

> 30

> * **Erişim durumu:** Kısmi Tam Metin Parçası (DergiPark)  
> * **Ön işleme adımları:** Yok (üzerinde boş daire çizili beyaz dosya kâğıdı materyali)30.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Yok.  
> * **Çıkarılan öznitelikler:** Manos ve Wu ile Shulman SÇT puanları30.  
> * **Model/mimari:** Eşit olmayan varyanslar için t-testi, MMSE korelasyonu ve yargıcılar arası güvenirlik30.  
> * **Eğitim ayarları:** Yok.  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Grup büyüklükleri çok farklı olduğundan eşit olmayan varyanslar için t-testi kullanılmıştır30.  
> * **Split ve doğrulama protokolü:** Norm grubu vs. özel eğitim kurumlarına devam eden tanı grubu karşılaştırması30.  
> * **Sonuçlar:** Yargıcılar arası güvenirlik: Manos ve Wu 0,89, Shulman 0,96; MMSE ile korelasyon Manos r=0,80 (p\<0,001), Shulman r=0,76 (p\<0,001); **9, 12 ve 13 yaşlarında** tanı ve norm grupları arasında anlamlı fark (Tablo 3 atfı; sayısal grup ortalamaları erişilen parçada yok)30.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Türkçe SÇT uygulaması ve uzmanlar arası uyum referansı olarak doğrudan kullanılabilir30.

### **Kart 6: Shin, Maniruzzaman, & Uchida (IEEE Access)**

> 17

> * **Erişim durumu:** Kısmi Tam Metin Parçası (ResearchGate)  
> * **Ön işleme adımları:** Wacom kalem tabletiyle ham konum/zaman serilerinin kaydedilmesi17.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Yok (zikzak ve periyodik çizgi görevleri, 3 tekrar)17.  
> * **Çıkarılan öznitelikler:** Ham dizilerden çıkarılan **30 istatistiksel öznitelik** ve **Sequential Forward Floating Search (SFFS)** ile seçilen en iyi öznitelik alt kümesi (formüller erişilen parçada yok)17.  
> * **Model/mimari:** 7 klasik makine öğrenmesi algoritması (en başarılı: Random Forest, RF)17.  
> * **Eğitim ayarları:** Erişilen parçada yok.  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Neredeyse dengeli (14 DEHB+OSB vs. 15 sağlıklı)17.  
> * **Split ve doğrulama protokolü:** Leave-One-Out Cross-Validation (LOOCV)17.  
> * **Sonuçlar:** Periyodik çizgi (PL predict) görevinde RF ile: Doğruluk %93,10, Duyarlılık %90,48, Kesinlik %95,00, F1-skoru %92,68, AUC 0,93017.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Dinamik kalem tableti öznitelikleri statik fotoğrafa doğrudan aktarılamaz; ancak n=29 ölçeğinde **el yapımı öznitelik \+ SFFS seçimi \+ RF \+ LOOCV** protokolü Senaryo B Kol (a)'ya doğrudan uyarlanabilir17.

### **Kart 7: HEALTHINF (2024, SciTePress 123820\)**

> 11

> * **Erişim durumu:** Kısmi Tam Metin Parçası (SciTePress PDF)  
> * **Ön işleme adımları:** Yoğunluk tabanlı bölütleme ve konturlardaki boşlukları kapatmak için Gauss bulanıklaştırma11.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Saat yüzünü bulmak ve kırpmak için **Hough Daire Dönüşümü**; ibreler için **polar koordinat dönüşümü** \+ **Hough Çizgi Dönüşümü** \+ yatay çizgi filtreleme \+ y-koordinatları üzerinde **k-means (k=2)**; rakamlar için kontur çıkarımı11.  
> * **Çıkarılan öznitelikler:** Doğru tanınan ve doğru yerleştirilen rakam sayısı, dikey simetri (±7,5° mükemmel) ve yatay simetri (±20,0° mükemmel) çizgilerine uyum, ibre açı sapması (±30,0° mükemmel), **rakam aralığı varyasyon katsayısı (![][image2])** (v ≤ 0,295 mükemmel, 0,295 \< v ≤ 0,44 kabul edilebilir; Tablo 1\)11.  
> * **Model/mimari:** Rakam tanıma için 28×28 girdili 3 evrişim-havuzlama bloklu basit CNN \+ konuma dayalı kural düzeltmesi; açıklanabilirlik için SHAP11.  
> * **Eğitim ayarları:** Erişilen parçada yok.  
> * **Veri çoğaltma:** Erişilen parçada yok.  
> * **Sınıf dengesizliği çözümü:** Erişilen parçada yok.  
> * **Split ve doğrulama protokolü:** Hazırlık çalışmasıyla eşikler türetilmiştir (Tablo 1); tam test sonuçları erişilen parçada yok11.  
> * **Sonuçlar:** Tablo 1 açı/aralık eşikleri (±30,0°, ±7,5°, ±20,0°, v ≤ 0,295)11; sınıflandırma metrikleri erişilen parçada yok.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Hough daire kırpma, polar Hough \+ k-means (k=2) ibre tespiti ve ![][image2] varyasyon katsayısı **dış veri gerekmeden aynen uygulanabilir**11. Ancak dış rakam veri seti gerektirecek 28×28 rakam CNN'i Senaryo B'de kullanılmamalı, bunun yerine etiketsiz rakam küme konumları kullanılmalıdır.

### **Kart 8: Yazar/yıl doğrulanamadı (PMC9049046)**

> 8

> * **Erişim durumu:** Tam Metin Çıkarımı (PMC9049046)  
> * **Ön işleme adımları:** .csk dijital kalem çizimlerinin 128×128×3 üç kanallı görüntüye dönüştürülmesi ve piksel değerlerinin 255'e bölünerek ölçeklenmesi8.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Makalede kırpma adımı belirtilmemiştir8.  
> * **Çıkarılan öznitelikler:** CNN görüntü olasılık skoru \+ yaş ve eğitim düzeyi8.  
> * **Model/mimari:** ImageNet ön eğitimli **MobileNetV2**; son tam bağlı katman çıkarılıp **Global Average Pooling (GAP)** \+ **Softmax** eklenmiştir. Tüm ön eğitimli MobileNetV2 katmanları **dondurulmuş**, yalnızca Softmax eğitilmiştir. Topluluk aşamasında **Logistic Regression** kullanılmıştır8.  
> * **Eğitim ayarları:** Binary Cross-Entropy kaybı, lr \= 3×10⁻⁴, **400 epok**, **batch size \= 32**, LR düzenlileştirme λ \= 1, hiperparametre araması için random search8.  
> * **Veri çoğaltma:** Rastgele döndürme ±10°, rastgele yakınlaştırma (zoom) ±%158.  
> * **Sınıf dengesizliği çözümü:** CIND/demans sınıfına normal sınıfa göre **20 kat** daha fazla çoğaltma (normal sınıf için 20'ye karşılık bozukluk sınıfı için 400 çoğaltılmış görüntü)8.  
> * **Split ve doğrulama protokolü:** 5-katlı tabakalı çapraz doğrulama; çoğaltılmamış veriden tutulmuş test seti8.  
> * **Sonuçlar:** Command CDT tek başına: AUC %81,3±5,8 (özette %81,3±4,3), W-F1 %94,3±0,4, Acc %95,5±0,3, Sens %73,8±6,7, Spec %77,4±5,8. Ensemble (CDT+Yaş+Eğitim): AUC %91,9±1,1, Sens %86,9±1,2, Spec %84,5±4,0. Yalnızca Yaş modeli: AUC %89,3±1,2 (5 koşu ort. ± std.)8.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** ±10° döndürme ve ±%15 zoom parametreleri projeye doğrudan uyarlanabilir; MobileNetV2 dondurma \+ GAP yapısı **yalnızca Senaryo A'da** kullanılabilir (**Senaryo B'de dış ön eğitim nedeniyle uygulanamaz**). Ayrıca n=49 için epok sayısı düşürülüp erken durdurma eklenmelidir.

### **Kart 9: Harbi et al. (2015)**

> 18

> * **Erişim durumu:** Kısmi Tam Metin Parçası (*Procedia Computer Science*)  
> * **Ön işleme adımları:** A4 kağıtta önceden basılı daire üzerinde Wacom tabletle kalem darbelerinin (stroke) kaydedilmesi18.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Saat çiziminin rakamlar ve ibreler olarak bileşenlerine bölütlenmesi18.  
> * **Çıkarılan öznitelikler:** Darbe genişliği ve yüksekliği, darbeler arası ağırlık merkezi (p1–p2), minimum (p3–p4) ve uç-başlangıç (p5–p6) mesafeleri, **darbe ile saat merkezi arası mesafe ve açı** (Şekil 3), ayrıca zamansal çizim sırası18.  
> * **Model/mimari:** Support Vector Machine (SVM)18.  
> * **Eğitim ayarları:** Erişilen parçada yok.  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Erişilen parçada yok.  
> * **Split ve doğrulama protokolü:** İki veri setinde önceki k-means kümeleme yöntemiyle karşılaştırma18.  
> * **Sonuçlar:** Önceki en iyi yöntemi geçtiği raporlanmış; kesin doğruluk değerleri erişilen parçada yok18.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Zamansal özellikler fotoğraf verisinde yoktur; ancak **bağlı bileşenlerin merkeze uzaklığı, merkezle yaptığı açı ve genişlik/yükseklik oranları** statik saat görüntülerimize doğrudan aktarılabilir18.

### **Kart 10: Bako et al. (2017)**

> 13

> * **YALNIZCA ÖZET** *(Özet ve inceleme makalesindeki yöntem tarifi)*  
> * **Ön işleme adımları:** Yerel görüntü bloklarında arka plan (kağıt) ve metin/ön plan renklerinin tahmin edilmesi, yerel arka plan kestirimlerinin küresel referansa eşlenerek **gölge haritası (shadow map)** üretilmesi ve görüntünün bu haritayla düzeltilmesi13.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Özette yok.  
> * **Çıkarılan öznitelikler:** Yerel blok arka plan renk/yoğunluk kestirimleri14.  
> * **Model/mimari:** Öğrenmesiz klasik görüntü işleme algoritması13.  
> * **Eğitim ayarları:** Yok (eğitim verisi gerektirmez).  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Yok.  
> * **Split ve doğrulama protokolü:** Kontrollü ve gerçek dünya büyük gölgeli belge setleri13.  
> * **Sonuçlar:** Özette sayısal tablo yok; metin ve kenar doğruluğunu koruyarak gölge giderdiği belirtilmiştir13.  
> * **Kod/veri bağlantısı:** Özette yok.  
> * **Projeye uyarlanabilirlik:** Dış veri gerektirmediği için iki sınıf arası telefon aydınlatma/gölge farkını düzeltmede **doğrudan uygulanabilir**13.

### **Kart 11: Yazar/yıl doğrulanamadı (Jurnal RESTI 6982\)**

> 15

> * **Erişim durumu:** Kısmi Tam Metin Parçası (*Jurnal RESTI* PDF)  
> * **Ön işleme adımları:** 200 kamera kaynaklı belge görüntüsünde Otsu ve Sauvola eşiklemesi uygulanarak ori, Otsu ve Sauvola alt kümelerinin oluşturulması15.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Belge nesne tespiti (alt görev; model ayrıntısı erişilen parçada yok)15.  
> * **Çıkarılan öznitelikler:** Yok (ikili görüntü üretimi).  
> * **Model/mimari:** Otsu küresel eşikleme ve Sauvola yerel adaptif eşikleme15.  
> * **Eğitim ayarları:** Yok (eşikleme için).  
> * **Veri çoğaltma:** Yok.  
> * **Sınıf dengesizliği çözümü:** Erişilen parçada yok.  
> * **Split ve doğrulama protokolü:** 200 belge görüntüsünde deneysel karşılaştırma15.  
> * **Sonuçlar:** Kamera görüntülerinde Otsu PSNR \= 11,05, Sauvola PSNR \= 10,91; Sauvola kesinlik ile algılama aralığı arasında daha dengeli performans ve daha kararlı yapısal sınır/düzen tutarlılığı sağlamıştır15.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Sauvola doğrudan uygulanabilir; ağır gölgelerde tek başına eşikleme yerine **önce Bako gölge giderme ardından Sauvola** sırası izlenmelidir13.

### **Kart 12: Kızılırmak, F. (yıl doğrulanamadı, Sabancı Üniv. Tezi)**

> 64

> * **Erişim durumu:** Kısmi Tam Metin Parçası (Sabancı Üniversitesi Tez PDF)  
> * **Ön işleme adımları:** Çevrimdışı el yazısı görüntüsü hazırlığı (ayrıntılar erişilen parçada yok).  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Erişilen parçada yok.  
> * **Çıkarılan öznitelikler:** Derin öğrenme öznitelikleri.  
> * **Model/mimari:** Çevrimdışı el yazısı tanıma derin öğrenme modeli (tam katman adı erişilen parçada yok)65.  
> * **Eğitim ayarları:** Erişilen parçada yok.  
> * **Veri çoğaltma:** Affin dönüşümler (makaslama/shear ve döndürme), **elastik deformasyon** ve **perspektif dönüşüm**. Okunabilirliği korumak için birleşik çoğaltmada her görüntüye p=0,5 olasılıkla **aynı anda yalnızca bir dönüşüm** uygulanmıştır65.  
> * **Sınıf dengesizliği çözümü:** Erişilen parçada yok.  
> * **Split ve doğrulama protokolü:** İki kıyaslama kümesinde hata analizi65.  
> * **Sonuçlar:** Sayısal WER/CER tabloları erişilen parçada yok.  
> * **Kod/veri bağlantısı:** Erişilen parçada yok.  
> * **Projeye uyarlanabilirlik:** Rakam ve ibre okunabilirliğini korumak için **görüntü başına en fazla bir geometrik bozma (p=0,5)** kuralı doğrudan uygulanabilir65.

### **Kart 13: Vandewiele et al. (2020/2021)**

> 20

> * **Erişim durumu:** Kısmi Tam Metin Parçası (arXiv:2001.06296)  
> * **Ön işleme adımları:** EHG sinyallerinde 0,08–4,0 Hz Butterworth dijital filtre ve ilk/son 150 saniyenin (3.000 ölçüm) kırpılması20.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Yok (simülasyon ve 1B sinyal).  
> * **Çıkarılan öznitelikler:** 5 boyutlu ![][image3] simülasyon değişkenleri ve 298 EHG kaydından çıkarılan öznitelikler20.  
> * **Model/mimari:** kNN vb. sınıflandırıcılar \+ SMOTE20.  
> * **Eğitim ayarları:** Erişilen parçada yok.  
> * **Veri çoğaltma:** Bölme öncesi SMOTE vs. bölme sonrası SMOTE20.  
> * **Sınıf dengesizliği çözümü:** %90 negatif / %10 pozitif dağılımda SMOTE20.  
> * **Split ve doğrulama protokolü:** 10.000 rastgele etiketli noktada bölme öncesi vs. sonrası test; 298 EHG kaydında yeniden üretim20.  
> * **Sonuçlar:** Rastgele etiketli simülasyonda bölme **öncesi** SMOTE AUC \= 0,95; bölme **sonrası** SMOTE AUC \= 0,48; SMOTE'suz AUC \= 0,4920.  
> * **Kod/veri bağlantısı:** https\://github.com/GillesVandewiele/EHG-oversampling88.  
> * **Projeye uyarlanabilirlik:** Tablosal SMOTE yerine görüntü çoğaltma kullandığımız için yöntem birebir aynı değilse de **çoğaltmanın mutlaka bölme sonrasında ve yalnızca eğitim katında yapılması** kuralı projede değiştirilmeden uygulanmalıdır20.

### **Kart 14: Vabalas, Gowen, Poliakoff, & Casson (2019)**

> 25

> * **YALNIZCA ÖZET** *(Hakemli ikincil makalelerdeki atıflar üzerinden derlenmiştir)*  
> * **Ön işleme adımları:** Özette yok.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Özette yok.  
> * **Çıkarılan öznitelikler:** Özette yok.  
> * **Model/mimari:** Sınırlı örneklemde K-fold CV, LOOCV ve **Nested CV** karşılaştırması25.  
> * **Eğitim ayarları:** Özette yok.  
> * **Veri çoğaltma:** Özette yok.  
> * **Sınıf dengesizliği çözümü:** Özette yok.  
> * **Split ve doğrulama protokolü:** Küçük örneklem boyutlarında (n\<100 dahil) büyük arama uzayıyla CV yanlılığı analizi25.  
> * **Sonuçlar:** Özette sayısal tablo yok; küçük veride sızıntılı özellik/hiperparametre seçiminin doğruluğu yapay olarak şişirdiğini ve nested CV'nin bu yanlılığı ortadan kaldırdığını göstermiştir25.  
> * **Kod/veri bağlantısı:** Özette yok.  
> * **Projeye uyarlanabilirlik:** SFFS özellik seçimi ve hiperparametre aramasını dış test katından tamamen izole eden nested CV kuralı projemize aynen uygulanmalıdır25.

### **Kart 15: DeGrave, Janizek, & Lee (2021)**

> 22

> * **YALNIZCA ÖZET** *(Hakemli ikincil makalelerdeki atıflar üzerinden derlenmiştir)*  
> * **Ön işleme adımları:** Özette yok.  
> * **Saat/bileşen bölütleme veya kırpma yöntemi:** Özette yok.  
> * **Çıkarılan öznitelikler:** Özette yok.  
> * **Model/mimari:** Radyografi sınıflandırma CNN'leri \+ **Grad-CAM / saliency haritaları**22.  
> * **Eğitim ayarları:** Özette yok.  
> * **Veri çoğaltma:** Özette yok.  
> * **Sınıf dengesizliği çözümü:** Özette yok.  
> * **Split ve doğrulama protokolü:** İç doğrulama vs. farklı hastane/oturum verilerinde dış doğrulama22.  
> * **Sonuçlar:** Özette sayısal değer yok; modellerin klinik sinyal yerine çekim oturumu/arka plan kısayollarını öğrendiği belirginlik haritalarıyla gösterilmiştir22.  
> * **Kod/veri bağlantısı:** Özette yok.  
> * **Projeye uyarlanabilirlik:** Sınıfların farklı çekim oturumlarından geldiği projemizde, "kör" parlaklık modeli, maskeli ablasyon ve Grad-CAM denetimi aynen uygulanmalıdır22.

## **6\. Veri Seti Bağlamı (Yalnızca Karşılaştırma Amaçlıdır; Eğitimde Kullanılmaz)**

Kesin danışman kısıtları gereği hiçbir dış veri seti eğitim veya doğrulamaya dahil edilmeyecektir; aşağıdaki tablo yalnızca elimizdeki **49 görüntülük (39 DEHB / 10 sağlıklı; 3,9:1)** veri setinin literatürdeki ölçek içindeki yerini göstermek içindir.

| Çalışma / Veri Seti | Görev ve Veri Türü | Toplam n | Sınıf Dağılımı ve Oran | Projeyle Ölçek Karşılaştırması |
| :---- | :---- | :---- | :---- | :---- |
| **Bu Proje (Danışman Verisi)** | Çocuk DEHB vs. Sağlıklı (Telefon fotoğrafı CDT) | **49** | **39 DEHB / 10 Sağlıklı (3,9:1)** | Aşırı küçük ve \~4:1 dengesiz |
| Shin et al. (IEEE Access, Kaynak 4\)17 | Çocuk DEHB+OSB vs. Sağlıklı (Tablet çizgi) | 29 | 14 DEHB+OSB / 15 Sağlıklı (1:1,07) | Bizden küçük ama dengeli ve dinamik tablet verisi |
| Hynd & ark. / Kibby & Cohen (1999, Kaynak 2\)4 | Çocuk DEHB vs. Sağlıklı (Kağıt CDT) | 82 | 41 DEHB / 41 Kontrol (1:1) | Klinik çalışma, dengeli |
| Bender-Gestalt/ROCF DEHB verisi (Kaynak 9\)40 | Çocuk DEHB vs. Sağlıklı (Çizim) | 80 | 40 DEHB / 40 Kontrol (1:1) | Bizden %63 büyük ve dengeli |
| Ghanizadeh & Safavi (2013, Kaynak 1\)1 | Çocuk DEHB vs. Sağlıklı (Kağıt CDT) | 286 | 95 DEHB / 191 Kontrol (1:2,01) | En büyük çocuk DEHB CDT klinik verisi (bizim \~5,8 katımız) |
| IJRIAS Düşük Kaynaklı El Yazısı (2026, Kaynak 45\)9 | Çok düşük kaynaklı el yazısı | 20 (gerçek) | — | Aşırı küçük; derin ağ tek başına çökmüş (WER=1,00) |
| mCDT (PMC8348723, Kaynak 18\)5 | Genç gönüllü \+ Parkinson CDT | 378 | 238 gönüllü \+ 140 PD (159+79; PD: 73 pass / 67 non-pass) | Yetişkin/karma; bizim \~7,7 katımız |
| PMC9049046 (Yetişkin CDT, Kaynak 14\)8 | Sağlam vs. CIND/Demans (dCDT) | 3.423 | 3.263 sağlam / 160 bozuk (\~20,4:1) | Oran daha dengesiz ama azınlıkta 160 örnek var (bizde 10\) |
| Sato & Niimi (2022) NHATS (Kaynak 16\)7 | Yaşlılarda yürütücü işlev / demans (CDT) | \>40.000 | Kitle taraması | Bizim \>816 katımız; derin ağ başarımı buraya aittir |

Bu karşılaştırmada dikkat çeken temel nokta azınlık sınıfı büyüklüğüdür: PMC9049046 daha yüksek oran dengesizliğine (20,4:1) sahip olsa da azınlık sınıfında 160 hastaya sahiptir8; projemizde ise azınlık sınıfı yalnızca 10 çocuktan (5-katlı CV'de test katı başına 2 görüntüden) oluşmaktadır. Bu nedenle n=49 örneklemi klasik ML için (n=29 Shin ve ark.17) anlamlı bir deney alanı sunsa da derin ağları sıfırdan eğitmek için yetersizdir9.

## **7\. Kod Tablosu**

Aşağıdaki depoların yalnızca kod ve algoritma mantığı uyarlanabilir; **depolardaki eğitim verileri veya harici model API'leri projede kullanılamaz**.

| Depo | Ne Yapıyor | Dil / Çerçeve | Lisans | Son Güncelleme | Bağlı Makale / Proje Uyumu |
| :---- | :---- | :---- | :---- | :---- | :---- |
| NIH-CARD/clock\_collector12 | Kamera/dosya arayüzü, saat kırpma mantığı (image\_format.py), şeffaf raporlama ve geçici dosya silme (transient\_output.py) | Python, Streamlit | CC0-1.083 | Erişim anından \~3 ay önce83 | Makale yok (MoCA/Shulman referanslı). **Uyum:** Arayüz, "tanı koymaz" çerçevesi, kırpma ve kalıcı dosya tutmama kodu uyumlu; Claude Opus 4.8 API çağrısı dış model kısıtı nedeniyle çıkarılmalıdır. |
| JesunAhmadUshno/drawing-modality-test69 | Çizim görevlerinde (saat, ev, beşgen) statik şekil kalitesi, simetri ve kompaktlık öznitelikleri (static\_features.py) | Python (Flask, OpenCV, scikit-image, NumPy, Pandas), HTML/JS | Doğrulanamadı | Doğrulanamadı | Makale bilgisi yok. **Uyum:** features/static\_features.py modülündeki statik simetri/kompaktlık metrikleri Senaryo B Kol (a) için uyarlanabilir. |
| trebledawson/Alzheimers-Clock-Drawing70 | \[2×175\] öznitelik haritaları için 2 artık bloklu düşük filtreli PyTorch 2D CNN ve LR adım çizelgesi | Python (%83,4), Jupyter (%16,6), PyTorch | Doğrulanamadı | Doğrulanamadı | RowanSOM veri seti (makale doğrulanamadı). **Uyum:** Düşük parametreli sığ CNN kod yapısı referans alınabilir; içindeki veri kullanılmaz. |
| shariq-mohammed/clocknet49 | Saat bileşenlerinden 19 düğümlü ağırlıklı uzamsal ağ ve graf Laplasyen çıkarımı | Python | Doğrulanamadı | \~2026 | Kaynak 22 (DOI:10.64898/2026.10.15.26365699v1)49. **Uyum:** Statik bölütlenmiş bileşen merkezleri arası graf özniteliği üretmek için uyarlanabilir. |
| noc-lab/CDT86 | Saat Çizim Testi analiz kodu | Doğrulanamadı | Doğrulanamadı | Doğrulanamadı | medRxiv:10.1101/2021.03.06.2125304786. **Uyum:** İçerik ve lisans taramada doğrulanamadı; incelenmelidir. |
| Dadakskn87 | CDT için VGG-19 transfer öğrenme, ONNX dışa aktarım ve C\# dağıtımı | Python, ONNX, C\# | Doğrulanamadı | Doğrulanamadı | Makale bilgisi yok. **Uyum:** Yalnızca Senaryo A dağıtım referansıdır; n=49'da VGG-19 aşırı büyüktür. |
| GillesVandewiele/EHG-oversampling88 | Bölme öncesi vs. sonrası aşırı örnekleme sızıntısını gösteren deney kodu | Python | Doğrulanamadı | 19 Ocak 202088 | Kaynak 47 (arXiv:2001.06296)88. **Uyum:** Çapraz doğrulamada sızıntı kontrol birimi testleri yazmak için yöntemsel referans. |

## **8\. Kaynakça**

(Sıra numaraları Makale Matrisi ve İndirme Listesi ile birebir aynıdır; yalnızca özetine veya kısa indeks kaydına ulaşılanlar "yalnızca özet" olarak işaretlenmiştir.)

> 1. Ghanizadeh & Safavi (2013). Clock face drawing test performance in children with ADHD. *Basic and Clinical Neuroscience*, 4(1), 50–56. DOI: doğrulanamadı.1  
> 2. Hynd, G. W. ve ark. / Kibby, Cohen (1999). Clock drawing performance in children with attention deficit hyperactivity disorder. *Archives of Clinical Neuropsychology*, 14(8), 690–691. DOI: doğrulanamadı. *(yalnızca özet)*4  
> 3. Kibby, Cohen, et al. (2002). Clock face drawing in children with attention-deficit/hyperactivity disorder. *Archives of Clinical Neuropsychology*, 17(6), 531–546. DOI: doğrulanamadı. *(yalnızca özet / ikincil atıf)*1  
> 4. Shin, J., Maniruzzaman, M., & Uchida, Y. (yıl doğrulanamadı). Handwriting-Based ADHD Detection for Children Having ASD Using Machine Learning Approaches. *IEEE Access*. DOI: doğrulanamadı.17  
> 5. Walha, R., Baccouch, R., & Drira, F. (2025). Handwritten Patterns in Children with Attention Deficit Hyperactivity Disorder: Hybrid Learning for Efficient Prediction. *International Symposium on... (ISNCC 2025\)*. DOI: 10.1109/ISNCC66965.2025.11250472. *(yalnızca özet)*36  
> 6. Jayasinghe, N. (2025). Detection of ADHD among children based on handwriting using deep learning approaches leveraging Explainable AI. BSc. Artificial Intelligence & Data Science, dlib.iit.ac.lk. DOI: yok. *(yalnızca özet)*37  
> 7. Yazar/yıl doğrulanamadı. Is There a Deficit in Product and Process of Handwriting in Children with Attention Deficit Hyperactivity Disorder? A Systematic Review and Recommendations for Future Research. *PubMed Central (PMC10813961)*. DOI: doğrulanamadı.38  
> 8. Yazar/yıl doğrulanamadı. Organization strategies in the Rey-Osterrieth Complex Figure in children with ADHD. *MDPI*. DOI: doğrulanamadı (https\://www\.mdpi.com/2075-4418/15/7/851). *(yalnızca özet)*39  
> 9. Yazar/yıl doğrulanamadı. The Bender-Gestalt Test: A Systematic Review. *ResearchGate (391248580)*. DOI: doğrulanamadı. *(yalnızca özet)*40  
> 10. Yazar/yıl doğrulanamadı. ADHD, Dysgraphia, and Giftedness (özet makale). *Scientific Archives*. DOI: doğrulanamadı.94  
> 11. Cohen, Ricci, et al. (2000). Children's clock drawings: A new scoring system and developmental trends. PMID: 10980669\. DOI: doğrulanamadı.1  
> 12. Gündüz, H., Baykuzu Gündüz, G., Kaya, H., İnal, Ö., Gülveren, H., & Cangöz Tavat, B. (2021). Norm Determination Study of Trail Making Test, Enhanced Cued Recall Test and Clock Drawing Test for Turkish Sample Between 6-18 Years of Age. *Archives of Neuropsychiatry*, 58(4), 314–320. DOI: doğrulanamadı (PMC8665290). *(yalnızca özet/künye)*44  
> 13. Erden, G. ve ark. (yıl doğrulanamadı). Saat Çizme Testinin Çocuk ve Ergenler için Gelişimsel ve Klinik Gösterge Olarak Kullanımı. *AYNA Klinik Psikoloji Dergisi*. DOI: doğrulanamadı (DergiPark 922888).30  
> 14. Yazar/yıl doğrulanamadı. An AI-assisted Method for Dementia Detection Using Images from the Clock Drawing Test. *PubMed Central (PMC9049046)*. DOI: doğrulanamadı.8  
> 15. Chen, S. et al. (2020). Automatic dementia screening and scoring by applying deep learning on clock-drawing tests. *Scientific Reports*, 10(1), 20854\. DOI: 10.1038/s41598-020-74710-9. *(yalnızca özet)*6  
> 16. Sato, K., & Niimi, Y. (2022). Automated Evaluation of Conventional Clock-Drawing Test Using Deep Neural Network: Potential as a Mass Screening Tool to Detect Individuals With Cognitive Decline. *Frontiers in Neurology*, 13, 896403\. DOI: 10.3389/fneur.2022.896403. *(yalnızca özet)*7  
> 17. Youn, Y. C. et al. (2021). Use of the Clock Drawing Test and the Rey-Osterrieth Complex Figure Test-copy with convolutional neural networks to predict cognitive impairment. *Alzheimer's Research & Therapy*, 13(1), 85\. DOI: 10.1186/s13195-021-00821-8. *(yalnızca özet/atıf)*7  
> 18. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (mCDT derin öğrenme mobil uygulaması). *PubMed Central (PMC8348723 / PMID 34372476\)*. DOI: doğrulanamadı.5  
> 19. Yazar/başlık doğrulanamadı (2024). Başlık doğrulanamadı (Hough daire, polar ibre ve rakam CNN ile CDT skorlama). *HEALTHINF 2024 \- 17th International Conference on Health Informatics* (SciTePress 123820). DOI: doğrulanamadı.11  
> 20. Harbi, Z. et al. (2015). Segmentation of Clock Drawings Based on Spatial and Temporal Features. *Procedia Computer Science*, 60, 1640–1648. DOI: doğrulanamadı.18  
> 21. Mayne, V., Rogers, H., Sami, S., & de la Iglesia, B. (yıl doğrulanamadı). Automating the Clock Drawing Test with Deep Learning and Saliency Maps. *University of East Anglia Research Portal*. DOI: doğrulanamadı. *(yalnızca özet)*75  
> 22. shariq-mohammed / CLOCKNET (2026). Network representations of digital clock drawings for cognitive impairment detection. *medRxiv* (hakemsiz ön baskı). DOI: 10.64898/2026.10.15.26365699v1.49  
> 23. Yazar doğrulanamadı (2023). Başlık doğrulanamadı (Temel bileşen ayrıştırma ve CNN ile saat analizi). *arXiv:2305.00063v1* (hakemsiz ön baskı). DOI: yok.101  
> 24. Yazar doğrulanamadı (2016). Interpretable Machine Learning Models for the Digital Clock Drawing Test (arXiv:1606.07163 / PMC11528818 atfı). DOI: doğrulanamadı. *(yalnızca özet/atıf)*80  
> 25. Yazar doğrulanamadı (2025). Automatic Alzheimer Screening on Clock Drawing Test Using Deep Learning : ASDL. *2025 13th International Electrical Engineering Congress (iEECON)*. DOI: doğrulanamadı (IEEE 10987679). *(yalnızca özet)*76  
> 26. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (CDT puanlama sistemleri derlemesi). *PubMed Central (PMC5619209)*. DOI: doğrulanamadı.34  
> 27. Yazar/yıl doğrulanamadı. Rouleau version of the Clock Drawing Test: age- and education-adjusted normative data from a wide Italian sample. *ResearchGate (308909526)*. DOI: doğrulanamadı.32  
> 28. Yazar doğrulanamadı (2026). Başlık doğrulanamadı (Yaşlı yetişkinlerde CDT hata profilleri). DOI: 10.1080/13854046.2026.2668647.103  
> 29. Yazar/yıl doğrulanamadı. A vision transformer approach for fully automated and scalable dementia screening using clock drawing test images. *Scilit*. DOI: doğrulanamadı. *(yalnızca özet)*77  
> 30. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (CDT rakam tespit ve sınıflama çizim sistemi). *MIT DSpace*. DOI: yok. *(yalnızca özet)*105  
> 31. Yazar doğrulanamadı (2025). A deep learning approach for automated scoring of the Rey–Osterrieth complex figure. *Frontiers in Psychiatry*. DOI: 10.3389/fpsyt.2025.1746720. *(yalnızca özet)*42  
> 32. Moetesum, M., & Siddiqi, I. (yıl doğrulanamadı). Automated scoring of Bender-Gestalt Test / OBGESS. *Semantic Scholar*. DOI: doğrulanamadı. *(yalnızca özet)*43  
> 33. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (Şekil kopyalama testi PCT için ince ayarlı CNN). *Deutsche Nationalbibliothek (d-nb.info/1264898177/34)*. DOI: doğrulanamadı.10  
> 34. Sauvola, J., & Pietikäinen, M. (2000). Adaptive document image binarization. *(İkincil analiz ve formül karşılaştırması üzerinden doğrulandı)*. DOI: doğrulanamadı.16  
> 35. Bako, S. et al. (2017). Removing Shadows from Images of Documents. *ResearchGate (314664539)*. DOI: doğrulanamadı. *(yalnızca özet)*13  
> 36. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (Kamera belgelerinde Otsu ve Sauvola eşiklemesi, n=200). *Jurnal RESTI* (6982). DOI: doğrulanamadı.15  
> 37. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (Belge görüntüsü iyileştirme görevleri derlemesi). *arXiv:2112.02719v4* (hakemsiz ön baskı). DOI: yok.56  
> 38. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (DocRect: belge görüntüsü geometrik ve aydınlatma düzeltmesi). *HKUST (docrect.pdf)*. DOI: doğrulanamadı.58  
> 39. Yazar doğrulanamadı (2020). A Fast High Precision Skew Angle Estimation of Digitized Documents. *IAJIT*, 5, September 2020, 827–829+. DOI: doğrulanamadı.52  
> 40. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (El yazısı ve karma belgelerde eğim analizi derlemesi). *Malaysian Journal of Computer Science (MJCS 40178\)*. DOI: doğrulanamadı.53  
> 41. Cao, R., & Tan, C. L. (2002). Text/graphics separation in maps. *(İkincil atıflar üzerinden doğrulandı)*. DOI: doğrulanamadı. *(yalnızca özet/atıf)*50  
> 42. Simard, P. Y., Steinkraus, D., & Platt, J. C. (2003). Best practices for... *(el yazısı için evrişimli ağlarda en iyi uygulamalar; ikincil atıflar üzerinden)*. DOI: doğrulanamadı. *(yalnızca özet/atıf)*61  
> 43. Yazar/yıl doğrulanamadı. Başlık doğrulanamadı (Projektif ve elastik dönüşüm sınırları analizi). *arXiv:1812.11894v1* (hakemsiz ön baskı). DOI: yok.61  
> 44. Kızılırmak, F. (yıl doğrulanamadı). Offline Handwriting Recognition Using Deep Learning with Emphasis on Data Augmentation Effects. Yüksek Lisans Tezi, Sabancı Üniversitesi. DOI: yok.64  
> 45. Yazar doğrulanamadı (2026). Başlık doğrulanamadı (Düşük kaynaklı Kirundi el yazısı CRNN-CTC çalışması). *IJRIAS*, 11(7), 423–441. DOI: doğrulanamadı.9  
> 46. Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data*, 6(1), 60\. DOI: doğrulanamadı. *(yalnızca özet/atıf)*60  
> 47. Vandewiele, G., Dehaene, I., Kovács, G., Sterckx, L., Janssens, O., Ongenae, F., & Demeester, T. (2020/2021). Overly Optimistic Prediction Results on Imbalanced Data: a Case Study of Flaws and Benefits when Applying Over-sampling. *arXiv:2001.06296* / *Artificial Intelligence in Medicine*, 111, 101987\. DOI: doğrulanamadı.20  
> 48. Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., & Aila, T. (2020). Training Generative Adversarial Networks with Limited Data. *NeurIPS*, 33, 12104–12114. DOI: doğrulanamadı. *(yalnızca özet)*67  
> 49. Vabalas, A., Gowen, E., Poliakoff, E., & Casson, A. J. (2019). Machine learning algorithm validation with a limited sample size. *PLoS ONE*, 14(11), e0224365. DOI: doğrulanamadı. *(yalnızca özet/atıf)*25  
> 50. DeGrave, A. J., Janizek, J. D., & Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*, 3, 610–619. DOI: doğrulanamadı. *(yalnızca özet/atıf)*22  
> 51. Yazar doğrulanamadı (2026). Başlık doğrulanamadı (Parkinson basınç/çizim temsilinde bölme sonrası geometrik çoğaltma). *Heriot-Watt Research Portal*. DOI: doğrulanamadı.68  
> 52. Varoquaux, G. (yıl doğrulanamadı). Cross-validation failure: Small sample sizes lead to large error bars. DOI: doğrulanamadı. *(yalnızca özet/atıf)*21  
> 53. Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673. DOI: doğrulanamadı. *(yalnızca özet/atıf)*21  
> 54. Yazar doğrulanamadı (2026). Başlık doğrulanamadı (Küçük örneklemde tekrarlı CV ve kısayol öğrenme). *Frontiers in Medicine*. DOI: 10.3389/fmed.2026.1905869. *(yalnızca özet)*19

## **8b. İndirme Listesi ve BibTeX Kayıtları**

### **Yasal Tam Metin Bağlantıları (Kaynak 1–54)**

> 1. https\://pmc.ncbi.nlm.nih.gov/articles/PMC4202561/ (Açık Erişim PMC)1  
> 2. Ücretli, kütüphane erişimi gerekir (Özet: https\://www\.researchgate.net/publication/240249570\_Clock\_drawing\_performance\_in\_children\_with\_attention\_deficit\_hyperactivity\_disorder)4  
> 3. Ücretli, kütüphane erişimi gerekir1  
> 4. https\://www\.researchgate.net/publication/372970172\_Handwriting-Based\_ADHD\_Detection\_for\_Children\_Having\_ASD\_Using\_Machine\_Learning\_Approaches (Yazar ön izleme / *IEEE Access* açık erişim)17  
> 5. Ücretli, kütüphane erişimi gerekir (https\://doi.org/10.1109/ISNCC66965.2025.11250472)36  
> 6. http\://dlib.iit.ac.lk/xmlui/handle/123456789/3703 (Açık Kurumsal Arşiv)37  
> 7. https\://pmc.ncbi.nlm.nih.gov/articles/PMC10813961/ (Açık Erişim PMC)38  
> 8. https\://www\.mdpi.com/2075-4418/15/7/851 (Açık Erişim Yayıncı)39  
> 9. Tam metin erişimi doğrulanamadı (https\://www\.researchgate.net/publication/391248580\_The\_Bender-Gestalt\_Test\_A\_Systematic\_Review)40  
> 10. https\://www\.scientificarchives.com/article/adhd-dysgraphia-and-giftedness (Açık Erişim Yayıncı)94  
> 11. Ücretli, kütüphane erişimi gerekir (Ön izleme: https\://www\.researchgate.net/publication/295786087\_Children's\_clock\_drawings\_A\_new\_scoring\_system\_and\_developmental\_trends)23  
> 12. https\://pmc.ncbi.nlm.nih.gov/articles/PMC8665290/ ve https\://www\.noropsikiyatriarsivi.com/sayilar/2021/aralik/58\_4/en/npa\_58\_4\_314-320.pdf (Açık Erişim PDF)45  
> 13. https\://dergipark.org.tr/en/download/article-file/1720744 (Açık Erişim DergiPark PDF)30  
> 14. https\://pmc.ncbi.nlm.nih.gov/articles/PMC9049046/ (Açık Erişim PMC)8  
> 15. https\://doi.org/10.1038/s41598-020-74710-9 (Açık Erişim *Scientific Reports*)6  
> 16. https\://www\.frontiersin.org/journals/neurology/articles/10.3389/fneur.2022.896403/full (Açık Erişim *Frontiers*)7  
> 17. https\://doi.org/10.1186/s13195-021-00821-8 (Açık Erişim *BMC*)10  
> 18. https\://pmc.ncbi.nlm.nih.gov/articles/PMC8348723/ (Açık Erişim PMC)5  
> 19. https\://www\.scitepress.org/publishedPapers/2024/123820/pdf/index.html (Açık Erişim SciTePress PDF)11  
> 20. https\://www\.researchgate.net/publication/282815058\_Segmentation\_of\_Clock\_Drawings\_Based\_on\_Spatial\_and\_Temporal\_Features (Açık Erişim *Procedia*)18  
> 21. https\://research-portal.uea.ac.uk/en/publications/automating-theclock-drawing-test-withdeep-learning-andsaliency-ma/ (Kurumsal Arşiv)75  
> 22. https\://www\.medrxiv.org/content/10.64898/2026.10.15.26365699v1.full.pdf (Açık Erişim medRxiv Ön Baskı)49  
> 23. https\://arxiv.org/html/2305.00063v1 (Açık Erişim arXiv Ön Baskı)101  
> 24. http\://arxiv.org/abs/1606.07163 (Açık Erişim arXiv)102  
> 25. Ücretli, kütüphane erişimi gerekir (https\://ieeexplore.ieee.org/document/10987679/)76  
> 26. https\://pmc.ncbi.nlm.nih.gov/articles/PMC5619209/ (Açık Erişim PMC)34  
> 27. https\://www\.researchgate.net/publication/308909526\_Rouleau\_version\_of\_the\_Clock\_Drawing\_Test\_age-\_and\_education-adjusted\_normative\_data\_from\_a\_wide\_Italian\_sample (Ön izleme RG; yayıncı ücretli/doğrulanamadı)32  
> 28. Ücretli, kütüphane erişimi gerekir (https\://www\.tandfonline.com/doi/full/10.1080/13854046.2026.2668647)103  
> 29. Açık tam metin bağlantısı doğrulanamadı (https\://www\.scilit.com/publications/d368a1ac81f180dc73cedf69c97db82d)77  
> 30. https\://dspace.mit.edu/server/api/core/bitstreams/d5184f3e-1220-4a00-842a-397389692743/content (Açık Kurumsal Arşiv PDF)105  
> 31. https\://www\.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2025.1746720/full (Açık Erişim *Frontiers*)42  
> 32. Ücretli / tam metin bağlantısı doğrulanamadı43  
> 33. https\://d-nb.info/1264898177/34 (Açık Erişim D-NB PDF)10  
> 34. Orijinal makale ücretli, kütüphane erişimi gerekir (Karşılaştırma analizi PDF: https\://scispace.com/pdf/an-analysis-of-image-binarization-techniques-for-natural-2phqq0py0n.pdf)16  
> 35. Ücretli / tam metin erişimi doğrulanamadı (https\://www\.researchgate.net/publication/314664539\_Removing\_Shadows\_from\_Images\_of\_Documents)13  
> 36. https\://jurnal.iaii.or.id/index.php/RESTI/article/download/6982/1248 (Açık Erişim PDF)15  
> 37. https\://arxiv.org/html/2112.02719v4 (Açık Erişim arXiv)56  
> 38. https\://www\.cse.ust.hk/\~psander/docs/docrect.pdf (Açık Yazar Sayfası PDF)58  
> 39. https\://www\.iajit.org/downloadfile/2168 (Açık Erişim PDF)52  
> 40. https\://jier.um.edu.my/index.php/MJCS/article/download/40178/16310 (Açık Erişim PDF)53  
> 41. Ücretli, kütüphane erişimi gerekir50  
> 42. Ücretli, kütüphane erişimi gerekir (Yöntem incelemesi açık: https\://arxiv.org/html/1812.11894v1)61  
> 43. https\://arxiv.org/html/1812.11894v1 (Açık Erişim arXiv)61  
> 44. https\://research.sabanciuniv.edu/47179/1/10483904.pdf (Açık Kurumsal Arşiv PDF)65  
> 45. https\://rsisinternational.org/journals/ijrias/uploads/vol11-iss7-pg423-441-202607\_pdf.pdf (Açık Erişim PDF)9  
> 46. *Journal of Big Data* açık erişim dergisidir (doğrudan URL taramada yer almadı)108  
> 47. https\://arxiv.org/abs/2001.06296 (Açık Erişim arXiv PDF)89  
> 48. https\://users.aalto.fi/\~ailat1/ üzerinden açık PDF / NeurIPS arşivi67  
> 49. *PLoS ONE* açık erişim dergisidir (doğrudan URL taramada yer almadı)25  
> 50. Ücretli, kütüphane erişimi gerekir (*Nature Machine Intelligence*)22  
> 51. https\://researchportal.hw.ac.uk/files/172832351/1-s2.0-S1746809426016605-main.pdf (Açık Kurumsal Arşiv PDF)68  
> 52. Açık bağlantı taramada doğrulanamadı21  
> 53. Ücretli, kütüphane erişimi gerekir (*Nature Machine Intelligence*)21  
> 54. https\://www\.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1905869/full (Açık Erişim *Frontiers*)19

### **BibTeX Kayıtları (Zotero'ya Aktarım İçin)**

Kod snippet'i  
@article{k01\_ghanizadeh2013,  
  author \= {Ghanizadeh and Safavi},  
  title \= {Clock face drawing test performance in children with ADHD},  
  journal \= {Basic and Clinical Neuroscience},  
  year \= {2013},  
  volume \= {4},  
  number \= {1},  
  pages \= {50--56},  
  url \= {https\://pmc.ncbi.nlm.nih.gov/articles/PMC4202561/},  
  note \= {PMID: 25337328; yazar on adlari ve DOI dogrulanamadi}  
}

@article{k02\_hynd1999,  
  author \= {Hynd, G. W. and Kibby and Cohen},  
  title \= {Clock drawing performance in children with attention deficit hyperactivity disorder},  
  journal \= {Archives of Clinical Neuropsychology},  
  year \= {1999},  
  volume \= {14},  
  number \= {8},  
  pages \= {690--691},  
  url \= {https\://www\.researchgate.net/publication/240249570\_Clock\_drawing\_performance\_in\_children\_with\_attention\_deficit\_hyperactivity\_disorder},  
  note \= {Ilk yazar on adlari erisilen ozette kesik ("... J., & Hynd, G. W.")}  
}

@article{k03\_kibby2002,  
  author \= {Kibby and Cohen},  
  title \= {Clock face drawing in children with attention-deficit/hyperactivity disorder},  
  journal \= {Archives of Clinical Neuropsychology},  
  year \= {2002},  
  volume \= {17},  
  number \= {6},  
  pages \= {531--546},  
  note \= {Ikincil atif uzerinden dogrulandi; yazar on adlari ve DOI dogrulanamadi}  
}

@article{k04\_shin\_ieee,  
  author \= {Shin, Jungpil and Maniruzzaman, Md. and Uchida, Yuta},  
  title \= {Handwriting-Based ADHD Detection for Children Having ASD Using Machine Learning Approaches},  
  journal \= {IEEE Access},  
  url \= {https\://www\.researchgate.net/publication/372970172\_Handwriting-Based\_ADHD\_Detection\_for\_Children\_Having\_ASD\_Using\_Machine\_Learning\_Approaches},  
  note \= {Yil ve DOI dogrulanamadi}  
}

@inproceedings{k05\_walha2025,  
  author \= {Walha, Rim and Baccouch, Rawia and Drira, Fadoua},  
  title \= {Handwritten Patterns in Children with Attention Deficit Hyperactivity Disorder: Hybrid Learning for Efficient Prediction},  
  booktitle \= {International Symposium on... (ISNCC 2025)},  
  year \= {2025},  
  doi \= {10.1109/ISNCC66965.2025.11250472}  
}

@mastersthesis{k06\_jayasinghe2025,  
  author \= {Jayasinghe, Nethari},  
  title \= {Detection of ADHD among children based on handwriting using deep learning approaches leveraging Explainable AI},  
  school \= {Kurum adi dogrulanamadi (dlib.iit.ac.lk)},  
  year \= {2025},  
  url \= {http\://dlib.iit.ac.lk/xmlui/handle/123456789/3703},  
  note \= {BSc. Artificial Intelligence & Data Science tezi}  
}

@article{k07\_pmc10813961,  
  title \= {Is There a Deficit in Product and Process of Handwriting in Children with Attention Deficit Hyperactivity Disorder? A Systematic Review and Recommendations for Future Research},  
  url \= {https\://pmc.ncbi.nlm.nih.gov/articles/PMC10813961/},  
  note \= {Yazar, dergi ve yil dogrulanamadi}  
}

@article{k08\_mdpi\_rocf\_adhd,  
  title \= {Organization strategies in the Rey-Osterrieth Complex Figure in children with ADHD},  
  journal \= {MDPI},  
  url \= {https\://www\.mdpi.com/2075-4418/15/7/851},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k09\_bender\_review,  
  title \= {The Bender-Gestalt Test: A Systematic Review},  
  url \= {https\://www\.researchgate.net/publication/391248580\_The\_Bender-Gestalt\_Test\_A\_Systematic\_Review},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k10\_sciarch\_adhd,  
  title \= {ADHD, Dysgraphia, and Giftedness},  
  journal \= {Scientific Archives},  
  url \= {https\://www\.scientificarchives.com/article/adhd-dysgraphia-and-giftedness},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k11\_cohen2000,  
  author \= {Cohen and Ricci},  
  title \= {Children's clock drawings: A new scoring system and developmental trends},  
  year \= {2000},  
  url \= {https\://pubmed.ncbi.nlm.nih.gov/10980669/},  
  note \= {PMID: 10980669; dergi ve yazar on adlari dogrulanamadi}  
}

@article{k12\_gunduz2021,  
  author \= {Gündüz, Hasan and Baykuzu Gündüz, Gökçe and Kaya, Hilal and İnal, Özgü and Gülveren, Hünkar and Cangöz Tavat, Banu},  
  title \= {Norm Determination Study of Trail Making Test, Enhanced Cued Recall Test and Clock Drawing Test for Turkish Sample Between 6-18 Years of Age},  
  journal \= {Archives of Neuropsychiatry},  
  year \= {2021},  
  volume \= {58},  
  number \= {4},  
  pages \= {314--320},  
  url \= {https\://pmc.ncbi.nlm.nih.gov/articles/PMC8665290/}  
}

@article{k13\_erden\_ayna,  
  author \= {Erden, Gülsen},  
  title \= {Saat Çizme Testinin Çocuk ve Ergenler için Gelişimsel ve Klinik Gösterge Olarak Kullanımı},  
  journal \= {AYNA Klinik Psikoloji Dergisi},  
  url \= {https\://dergipark.org.tr/en/pub/ayna/article/922888},  
  note \= {Sorumlu yazar e-postasi: psysait@gmail.com; ortak yazarlar ve yil dogrulanamadi}  
}

@article{k14\_pmc9049046,  
  title \= {An AI-assisted Method for Dementia Detection Using Images from the Clock Drawing Test},  
  url \= {https\://pmc.ncbi.nlm.nih.gov/articles/PMC9049046/},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k15\_chen2020,  
  author \= {Chen, Shuqing},  
  title \= {Automatic dementia screening and scoring by applying deep learning on clock-drawing tests},  
  journal \= {Scientific Reports},  
  year \= {2020},  
  volume \= {10},  
  number \= {1},  
  pages \= {20854},  
  doi \= {10.1038/s41598-020-74710-9}  
}

@article{k16\_sato2022,  
  author \= {Sato, Kenichiro and Niimi, Yoshiki},  
  title \= {Automated Evaluation of Conventional Clock-Drawing Test Using Deep Neural Network: Potential as a Mass Screening Tool to Detect Individuals With Cognitive Decline},  
  journal \= {Frontiers in Neurology},  
  year \= {2022},  
  volume \= {13},  
  pages \= {896403},  
  doi \= {10.3389/fneur.2022.896403}  
}

@article{k17\_youn2021,  
  author \= {Youn, Y. C.},  
  title \= {Use of the Clock Drawing Test and the Rey-Osterrieth Complex Figure Test-copy with convolutional neural networks to predict cognitive impairment},  
  journal \= {Alzheimer's Research \\& Therapy},  
  year \= {2021},  
  volume \= {13},  
  number \= {1},  
  pages \= {85},  
  doi \= {10.1186/s13195-021-00821-8}  
}

@article{k18\_pmc8348723,  
  title \= {Baslik dogrulanamadi (mCDT deep learning mobile application study)},  
  url \= {https\://pmc.ncbi.nlm.nih.gov/articles/PMC8348723/},  
  note \= {PMID: 34372476; yazar ve yil dogrulanamadi}  
}

@inproceedings{k19\_healthinf2024,  
  title \= {Baslik dogrulanamadi (CDT-scoring algorithm via Hough transform and CNN)},  
  booktitle \= {Proceedings of the 17th International Conference on Health Informatics (HEALTHINF)},  
  year \= {2024},  
  url \= {https\://www\.scitepress.org/publishedPapers/2024/123820/pdf/index.html},  
  note \= {SciTePress ID 123820; yazar ve tam baslik dogrulanamadi}  
}

@article{k20\_harbi2015,  
  author \= {Harbi, Zainab},  
  title \= {Segmentation of Clock Drawings Based on Spatial and Temporal Features},  
  journal \= {Procedia Computer Science},  
  year \= {2015},  
  volume \= {60},  
  pages \= {1640--1648},  
  url \= {https\://www\.researchgate.net/publication/282815058\_Segmentation\_of\_Clock\_Drawings\_Based\_on\_Spatial\_and\_Temporal\_Features}  
}

@article{k21\_mayne\_uea,  
  author \= {Mayne, Violet and Rogers, Harry and Sami, Saber and de la Iglesia, Beatriz},  
  title \= {Automating the Clock Drawing Test with Deep Learning and Saliency Maps},  
  url \= {https\://research-portal.uea.ac.uk/en/publications/automating-theclock-drawing-test-withdeep-learning-andsaliency-ma/},  
  note \= {Yil ve dergi dogrulanamadi}  
}

@misc{k22\_clocknet2026,  
  title \= {Network representations of digital clock drawings for cognitive impairment detection},  
  year \= {2026},  
  howpublished \= {medRxiv preprint},  
  doi \= {10.64898/2026.10.15.26365699v1},  
  url \= {https\://github.com/shariq-mohammed/clocknet},  
  note \= {Hakemsiz on baski}  
}

@misc{k23\_arxiv2305,  
  title \= {Baslik dogrulanamadi (CNN and principal component decomposition on Clock-Drawing test)},  
  year \= {2023},  
  eprint \= {2305.00063},  
  archivePrefix \= {arXiv},  
  url \= {https\://arxiv.org/html/2305.00063v1},  
  note \= {Hakemsiz on baski; yazar dogrulanamadi}  
}

@misc{k24\_dcdt2016,  
  title \= {Interpretable Machine Learning Models for the Digital Clock Drawing Test},  
  year \= {2016},  
  eprint \= {1606.07163},  
  archivePrefix \= {arXiv},  
  url \= {http\://arxiv.org/abs/1606.07163},  
  note \= {Yazar dogrulanamadi}  
}

@inproceedings{k25\_ieecon2025,  
  title \= {Automatic Alzheimer Screening on Clock Drawing Test Using Deep Learning : ASDL},  
  booktitle \= {2025 13th International Electrical Engineering Congress (iEECON)},  
  year \= {2025},  
  url \= {https\://ieeexplore.ieee.org/document/10987679/},  
  note \= {Yazar dogrulanamadi}  
}

@article{k26\_pmc5619209,  
  title \= {Baslik dogrulanamadi (CDT scoring systems review)},  
  url \= {https\://pmc.ncbi.nlm.nih.gov/articles/PMC5619209/},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k27\_rouleau\_italian,  
  title \= {Rouleau version of the Clock Drawing Test: age- and education-adjusted normative data from a wide Italian sample},  
  url \= {https\://www\.researchgate.net/publication/308909526\_Rouleau\_version\_of\_the\_Clock\_Drawing\_Test\_age-\_and\_education-adjusted\_normative\_data\_from\_a\_wide\_Italian\_sample},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k28\_tf2026,  
  title \= {Baslik dogrulanamadi (Clock Drawing Test error profiles in older adults)},  
  year \= {2026},  
  doi \= {10.1080/13854046.2026.2668647},  
  note \= {Yazar ve dergi dogrulanamadi}  
}

@article{k29\_vit\_cdt,  
  title \= {A vision transformer approach for fully automated and scalable dementia screening using clock drawing test images},  
  url \= {https\://www\.scilit.com/publications/d368a1ac81f180dc73cedf69c97db82d},  
  note \= {Yazar, dergi ve yil dogrulanamadi}  
}

@misc{k30\_mit\_digit,  
  title \= {Baslik dogrulanamadi (Sketch interpretation system for CDT numerals)},  
  url \= {https\://dspace.mit.edu/server/api/core/bitstreams/d5184f3e-1220-4a00-842a-397389692743/content},  
  note \= {MIT DSpace; yazar ve yil dogrulanamadi}  
}

@article{k31\_rocf2025,  
  title \= {A deep learning approach for automated scoring of the Rey--Osterrieth complex figure},  
  journal \= {Frontiers in Psychiatry},  
  year \= {2025},  
  doi \= {10.3389/fpsyt.2025.1746720},  
  note \= {Yazar dogrulanamadi}  
}

@article{k32\_moetesum\_bender,  
  author \= {Moetesum, M. and Siddiqi, I.},  
  title \= {Automated scoring of Bender-Gestalt Test},  
  url \= {https\://www\.semanticscholar.org/paper/Automated-scoring-of-Bender-Gestalt-Test-using-Moetesum-Siddiqi/a8b463b46a80e501830a0278c99e8f608998ca5f/figure/1},  
  note \= {Yil ve tam baslik dogrulanamadi}  
}

@article{k33\_pct\_cnn,  
  title \= {Baslik dogrulanamadi (Fine-tuned CNNs for automated scoring of Figure Copying Test)},  
  url \= {https\://d-nb.info/1264898177/34},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@article{k34\_sauvola2000,  
  author \= {Sauvola, J. and Pietikäinen, M.},  
  title \= {Adaptive document image binarization},  
  year \= {2000},  
  note \= {Ikincil atif uzerinden dogrulandi; dergi adi dogrulanamadi}  
}

@article{k35\_bako2017,  
  author \= {Bako},  
  title \= {Removing Shadows from Images of Documents},  
  year \= {2017},  
  url \= {https\://www\.researchgate.net/publication/314664539\_Removing\_Shadows\_from\_Images\_of\_Documents},  
  note \= {Ortak yazarlar ve ilk adlar erisilen parcalarda yok}  
}

@article{k36\_resti\_thresholding,  
  title \= {Baslik dogrulanamadi (Otsu and Sauvola thresholding on camera-acquired document images)},  
  journal \= {Jurnal RESTI},  
  url \= {https\://jurnal.iaii.or.id/index.php/RESTI/article/download/6982/1248},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@misc{k37\_arxiv2112,  
  title \= {Baslik dogrulanamadi (Document image enhancement tasks survey)},  
  eprint \= {2112.02719},  
  archivePrefix \= {arXiv},  
  url \= {https\://arxiv.org/html/2112.02719v4},  
  note \= {Hakemsiz on baski; yazar ve yil dogrulanamadi}  
}

@article{k38\_docrect,  
  title \= {Baslik dogrulanamadi (Document image geometric and illumination correction)},  
  url \= {https\://www\.cse.ust.hk/\~psander/docs/docrect.pdf},  
  note \= {Yazar, dergi ve yil dogrulanamadi}  
}

@article{k39\_iajit2020,  
  title \= {A Fast High Precision Skew Angle Estimation of Digitized Documents},  
  journal \= {IAJIT},  
  year \= {2020},  
  number \= {5},  
  pages \= {827--829},  
  url \= {https\://www\.iajit.org/downloadfile/2168},  
  note \= {Yazar dogrulanamadi}  
}

@article{k40\_mjcs\_skew,  
  title \= {Baslik dogrulanamadi (Document image skew angle analysis in handwritten and mixed documents)},  
  journal \= {Malaysian Journal of Computer Science},  
  url \= {https\://jier.um.edu.my/index.php/MJCS/article/download/40178/16310},  
  note \= {Yazar ve yil dogrulanamadi}  
}

@inproceedings{k41\_cao2002,  
  author \= {Cao, R. and Tan, C. L.},  
  title \= {Text/graphics separation in maps},  
  year \= {2002},  
  note \= {Ikincil atif uzerinden dogrulandi}  
}

@inproceedings{k42\_simard2003,  
  author \= {Simard, P. Y. and Steinkraus, D. and Platt, J. C.},  
  title \= {Best practices for... (convolutional neural networks for visual document analysis)},  
  year \= {2003},  
  note \= {Ikincil atif uzerinden dogrulandi; tam baslik devami erisilen parçada kesiktir}  
}

@misc{k43\_arxiv1812,  
  title \= {Baslik dogrulanamadi (Projective transforms and elastic distortions analysis)},  
  eprint \= {1812.11894},  
  archivePrefix \= {arXiv},  
  url \= {https\://arxiv.org/html/1812.11894v1},  
  note \= {Hakemsiz on baski; yazar ve yil dogrulanamadi}  
}

@mastersthesis{k44\_kizilirmak,  
  author \= {Kızılırmak, Fırat},  
  title \= {Offline Handwriting Recognition Using Deep Learning with Emphasis on Data Augmentation Effects},  
  school \= {Sabancı Üniversitesi},  
  url \= {https\://research.sabanciuniv.edu/47179/1/10483904.pdf},  
  note \= {Yil dogrulanamadi}  
}

@article{k45\_ijrias2026,  
  title \= {Baslik dogrulanamadi (Low-resource handwritten Kirundi recognition using CRNN-CTC)},  
  journal \= {IJRIAS},  
  year \= {2026},  
  volume \= {11},  
  number \= {7},  
  pages \= {423--441},  
  url \= {https\://rsisinternational.org/journals/ijrias/uploads/vol11-iss7-pg423-441-202607\_pdf.pdf},  
  note \= {Yazar dogrulanamadi}  
}

@article{k46\_shorten2019,  
  author \= {Shorten, C. and Khoshgoftaar, T. M.},  
  title \= {A survey on image data augmentation for deep learning},  
  journal \= {Journal of Big Data},  
  year \= {2019},  
  volume \= {6},  
  number \= {1},  
  pages \= {60},  
  note \= {Ikincil atiflar uzerinden dogrulandi}  
}

@article{k47\_vandewiele2021,  
  author \= {Vandewiele, Gilles and Dehaene, I. and Kovács, G. and Sterckx, L. and Janssens, O. and Ongenae, F. and Demeester, Thomas},  
  title \= {Overly Optimistic Prediction Results on Imbalanced Data: a Case Study of Flaws and Benefits when Applying Over-sampling},  
  journal \= {Artificial Intelligence in Medicine},  
  year \= {2021},  
  volume \= {111},  
  pages \= {101987},  
  url \= {https\://arxiv.org/abs/2001.06296}  
}

@inproceedings{k48\_karras2020,  
  author \= {Karras, Tero and Aittala, Miika and Hellsten, Janne and Laine, Samuli and Lehtinen, Jaakko and Aila, Timo},  
  title \= {Training Generative Adversarial Networks with Limited Data},  
  booktitle \= {Advances in Neural Information Processing Systems (NeurIPS)},  
  year \= {2020},  
  volume \= {33},  
  pages \= {12104--12114}  
}

@article{k49\_vabalas2019,  
  author \= {Vabalas, A. and Gowen, E. and Poliakoff, E. and Casson, A. J.},  
  title \= {Machine learning algorithm validation with a limited sample size},  
  journal \= {PLoS ONE},  
  year \= {2019},  
  volume \= {14},  
  number \= {11},  
  pages \= {e0224365},  
  note \= {Ikincil atiflar uzerinden dogrulandi}  
}

@article{k50\_degrave2021,  
  author \= {DeGrave, A. J. and Janizek, J. D. and Lee, S.-I.},  
  title \= {AI for radiographic COVID-19 detection selects shortcuts over signal},  
  journal \= {Nature Machine Intelligence},  
  year \= {2021},  
  volume \= {3},  
  pages \= {610--619},  
  note \= {Ikincil atiflar uzerinden dogrulandi}  
}

@article{k51\_heriotwatt2026,  
  title \= {Baslik dogrulanamadi (Pressure-based representations with traditional augmentation for PD detection)},  
  year \= {2026},  
  url \= {https\://researchportal.hw.ac.uk/files/172832351/1-s2.0-S1746809426016605-main.pdf},  
  note \= {Yazar ve dergi dogrulanamadi}  
}

@article{k52\_varoquaux,  
  author \= {Varoquaux, G.},  
  title \= {Cross-validation failure: Small sample sizes lead to large error bars},  
  note \= {Dergi ve yil dogrulanamadi; ikincil atiflar uzerinden}  
}

@article{k53\_geirhos2020,  
  author \= {Geirhos, Robert},  
  title \= {Shortcut learning in deep neural networks},  
  journal \= {Nature Machine Intelligence},  
  year \= {2020},  
  volume \= {2},  
  pages \= {665--673},  
  note \= {Ortak yazarlar ve DOI ikincil atifta yok}  
}

@article{k54\_fmed2026,  
  title \= {Baslik dogrulanamadi (Small-sample cross-validation and shortcut learning)},  
  journal \= {Frontiers in Medicine},  
  year \= {2026},  
  doi \= {10.3389/fmed.2026.1905869},  
  note \= {Yazar dogrulanamadi}  
}

## **9\. Tarama Dökümü**

Bu sistematik tarama kapsamında PubMed / PubMed Central (PMC), IEEE Xplore, Google Scholar, Semantic Scholar, arXiv, medRxiv, Frontiers, Nature / Scientific Reports, Springer, ScienceDirect, Taylor & Francis, DergiPark, TR Dizin, *Archives of Neuropsychiatry*, kurumsal tez/araştırma arşivleri (Sabancı Üniversitesi, Heriot-Watt, IIT, MIT DSpace, UEA, D-NB), ResearchGate ve GitHub taranmıştır1. Toplam **209** ham arama sonucu ve tam metin/özet parçası incelenmiş; Namibya'daki *Clocknet Vocational Training Centre* gibi ilgisiz ad eşleşmeleri115, konu dışı blog/özgeçmiş kayıtları, yinelenen önbellek kopyaları ve yetersiz tek satırlık kırpıntılar elendikten sonra **54** doğrulanmış bilimsel kaynak (10 \[DOĞRUDAN\], 3 \[ÇOCUK-CDT\], 17 \[CDT-KOMŞU\], 24 \[YÖNTEM\]) ile **7** açık kaynak kod deposu değerlendirmeye alınmıştır.

| Sorgu Kümesi | Odak Alanı |
| :---- | :---- |
| "clock drawing" ADHD children "attention deficit" scoring | Çocuklarda DEHB ve CDT performansı, alt tipler, puanlama1 |
| "clock drawing" children developmental norms Turkey OR Turkish OR Cohen OR Shulman | Çocuk gelişim normları ve Shulman/Cohen ölçekleri23 |
| Gündüz "Norm Determination Study" "Clock Drawing Test" Turkish OR "Saat Çizme Testi" DEHB OR çocuk | Türkiye 6–18 yaş ve klinik çocuk SÇT çalışmaları30 |
| ADHD children "Rey-Osterrieth" OR "Bender-Gestalt" OR handwriting "machine learning" OR "deep learning" | DEHB'de el yazısı, ROCF ve Bender-Gestalt ML/DL17 |
| "clock drawing test" "deep learning" OR CNN automated scoring | Otomatik CDT derin öğrenme modelleri ve eğitim ayarları5 |
| "clock drawing" segmentation Hough OR contour OR YOLO OR digit | Daire tespiti, polar ibre bölütlemesi ve rakam tanıma11 |
| "text/graphics separation" handwritten document OR "document shadow removal" Sauvola | Metin-grafik ayrımı, gölge giderme ve Sauvola ikilileştirme13 |
| handwriting OR sketch "data augmentation" elastic distortion Simard | Elastik/perspektif çoğaltma ve sınırlı veri GAN/CRNN9 |
| "Shorten" "Khoshgoftaar" data augmentation OR "Vandewiele" "Overly optimistic" oversampling leakage | Bölme öncesi sızıntı ve etiket koruyucu çoğaltma20 |
| "small sample" "cross-validation" Vabalas OR Varoquaux "shortcut learning" Grad-CAM | Küçük örneklem CV, kısayol öğrenme ve Grad-CAM/SHAP19 |
| github "clock drawing test" OR "clock-drawing" python | Açık kaynak CDT, şekil özniteliği ve arayüz depoları69 |

*Not: Bu rapor yalnızca bir bilgisayar mühendisliği lisans tasarım projesi için bilimsel literatür taraması ve karar destek mimarisi çerçevesi sunmaktadır; incelenen hiçbir yöntem tek başına klinik tanı aracı olarak kullanılamaz.*

#### **Alıntılanan çalışmalar**

> 1. Clock Face Drawing Test Performance in Children with ADHD \- PMC, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC4202561/](https://pmc.ncbi.nlm.nih.gov/articles/PMC4202561/)  
> 2. (PDF) Clock Face Drawing Test Performance in Children with ADHD, [https\://www\.researchgate.net/publication/267734772\_Clock\_Face\_Drawing\_Test\_Performance\_in\_Children\_with\_ADHD](https://www.researchgate.net/publication/267734772_Clock_Face_Drawing_Test_Performance_in_Children_with_ADHD)  
> 3. Clock face drawing test performance in children with ADHD \- PubMed, [https\://pubmed.ncbi.nlm.nih.gov/25337328/](https://pubmed.ncbi.nlm.nih.gov/25337328/)  
> 4. (PDF) Clock drawing performance in children with attention deficit, [https\://www\.researchgate.net/publication/240249570\_Clock\_drawing\_performance\_in\_children\_with\_attention\_deficit\_hyperactivity\_disorder](https://www.researchgate.net/publication/240249570_Clock_drawing_performance_in_children_with_attention_deficit_hyperactivity_disorder)  
> 5. Automatic, Qualitative Scoring of the Clock Drawing Test (CDT, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC8348723/](https://pmc.ncbi.nlm.nih.gov/articles/PMC8348723/)  
> 6. (PDF) Automatic dementia screening and scoring by applying deep, [https\://www\.researchgate.net/publication/346542493\_Automatic\_dementia\_screening\_and\_scoring\_by\_applying\_deep\_learning\_on\_clock-drawing\_tests](https://www.researchgate.net/publication/346542493_Automatic_dementia_screening_and_scoring_by_applying_deep_learning_on_clock-drawing_tests)  
> 7. Automated Evaluation of Conventional Clock-Drawing Test Using, [https\://www\.frontiersin.org/journals/neurology/articles/10.3389/fneur.2022.896403/full](https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2022.896403/full)  
> 8. An AI-assisted Method for Dementia Detection Using Images ... \- PMC, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC9049046/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9049046/)  
> 9. Handwritten Word Recognition for Low-Resource Languages, [https\://rsisinternational.org/journals/ijrias/uploads/vol11-iss7-pg423-441-202607\_pdf.pdf](https://rsisinternational.org/journals/ijrias/uploads/vol11-iss7-pg423-441-202607_pdf.pdf)  
> 10. Deep convolutional neural networks for automated scoring of, [https\://d-nb.info/1264898177/34](https://d-nb.info/1264898177/34)  
> 11. 2 \- SciTePress, [https\://www\.scitepress.org/publishedPapers/2024/123820/pdf/index.html](https://www.scitepress.org/publishedPapers/2024/123820/pdf/index.html)  
> 12. image\_format.py \- NIH-CARD/clock\_collector \- GitHub, [https\://github.com/NIH-CARD/clock\_collector/blob/main/image\_format.py](https://github.com/NIH-CARD/clock_collector/blob/main/image_format.py)  
> 13. Removing Shadows from Images of Documents \| Request PDF, [https\://www\.researchgate.net/publication/314664539\_Removing\_Shadows\_from\_Images\_of\_Documents](https://www.researchgate.net/publication/314664539_Removing_Shadows_from_Images_of_Documents)  
> 14. A Review of Document Image Enhancement Based on ... \- MDPI, [https\://www\.mdpi.com/2076-3417/13/13/7855](https://www.mdpi.com/2076-3417/13/13/7855)  
> 15. jurnal resti \- Template IAII : RSTI, [https\://jurnal.iaii.or.id/index.php/RESTI/article/download/6982/1248](https://jurnal.iaii.or.id/index.php/RESTI/article/download/6982/1248)  
> 16. An Analysis of Image Binarization Techniques for Natural Scene, [https\://scispace.com/pdf/an-analysis-of-image-binarization-techniques-for-natural-2phqq0py0n.pdf](https://scispace.com/pdf/an-analysis-of-image-binarization-techniques-for-natural-2phqq0py0n.pdf)  
> 17. (PDF) Handwriting-Based ADHD Detection for Children Having ASD, [https\://www\.researchgate.net/publication/372970172\_Handwriting-Based\_ADHD\_Detection\_for\_Children\_Having\_ASD\_Using\_Machine\_Learning\_Approaches](https://www.researchgate.net/publication/372970172_Handwriting-Based_ADHD_Detection_for_Children_Having_ASD_Using_Machine_Learning_Approaches)  
> 18. (PDF) Segmentation of Clock Drawings Based on Spatial and, [https\://www\.researchgate.net/publication/282815058\_Segmentation\_of\_Clock\_Drawings\_Based\_on\_Spatial\_and\_Temporal\_Features](https://www.researchgate.net/publication/282815058_Segmentation_of_Clock_Drawings_Based_on_Spatial_and_Temporal_Features)  
> 19. ParkFuse: a trust-gated late-fusion framework with shortcut auditing, [https\://www\.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1905869/full](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1905869/full)  
> 20. Overly Optimistic Prediction Results on Imbalanced Data: Flaws and, [https\://www\.researchgate.net/publication/338688264\_Overly\_Optimistic\_Prediction\_Results\_on\_Imbalanced\_Data\_Flaws\_and\_Benefits\_of\_Applying\_Over-sampling](https://www.researchgate.net/publication/338688264_Overly_Optimistic_Prediction_Results_on_Imbalanced_Data_Flaws_and_Benefits_of_Applying_Over-sampling)  
> 21. MACHINE LEARNING FOR ALZHEIMER'S DISEASE PREDICTION, [https\://actainnovations.com/index.php/pub/article/view/2024](https://actainnovations.com/index.php/pub/article/view/2024)  
> 22. Pakistan Journal of Medical & Cardiological Review, [http\://pakjmcr.com/index.php/1/article/download/1834/1843](http://pakjmcr.com/index.php/1/article/download/1834/1843)  
> 23. Children's clock drawings: A new scoring system and developmental, [https\://www\.researchgate.net/publication/295786087\_Children's\_clock\_drawings\_A\_new\_scoring\_system\_and\_developmental\_trends](https://www.researchgate.net/publication/295786087_Children's_clock_drawings_A_new_scoring_system_and_developmental_trends)  
> 24. AI-Based Detection of Osteoporosis on Dental Radiographs \- MDPI, [https\://www\.mdpi.com/2313-433x/12/7/285](https://www.mdpi.com/2313-433x/12/7/285)  
> 25. RobustPixelMaker/RELATED\_WORK.md at main · amaxiom, [https\://github.com/amaxiom/RobustPixelMaker/blob/main/RELATED\_WORK.md](https://github.com/amaxiom/RobustPixelMaker/blob/main/RELATED_WORK.md)  
> 26. Clock face drawing in children with attention-deficit \- Beyond IQ, [http\://beyondiq.blogspot.com/2015/11/clock-face-drawing-in-children-with.html](http://beyondiq.blogspot.com/2015/11/clock-face-drawing-in-children-with.html)  
> 27. Clock Face Drawing Test Performance in Children with ADHD, [https\://www\.semanticscholar.org/paper/Clock-Face-Drawing-Test-Performance-in-Children-Ghanizadeh-Safavi/ccc93400854327774c43f8206228548a8bcd995d](https://www.semanticscholar.org/paper/Clock-Face-Drawing-Test-Performance-in-Children-Ghanizadeh-Safavi/ccc93400854327774c43f8206228548a8bcd995d)  
> 28. Graphomotor functions in ADHD – motor or planning defi, [https\://actaneuropsychologica.com/article/10798/en](https://actaneuropsychologica.com/article/10798/en)  
> 29. Developmental progression of clock face drawing in children, [https\://pubmed.ncbi.nlm.nih.gov/10980669/](https://pubmed.ncbi.nlm.nih.gov/10980669/)  
> 30. AYNA Klinik Psikoloji Dergisi \- DergiPark, [https\://dergipark.org.tr/en/download/article-file/1720744](https://dergipark.org.tr/en/download/article-file/1720744)  
> 31. Clock Drawing Test: How to Administer and Score It \- Creyos, [https\://creyos.com/blog/clock-drawing-test](https://creyos.com/blog/clock-drawing-test)  
> 32. (PDF) Rouleau version of the Clock Drawing Test: age \- ResearchGate, [https\://www\.researchgate.net/publication/308909526\_Rouleau\_version\_of\_the\_Clock\_Drawing\_Test\_age-\_and\_education-adjusted\_normative\_data\_from\_a\_wide\_Italian\_sample](https://www.researchgate.net/publication/308909526_Rouleau_version_of_the_Clock_Drawing_Test_age-_and_education-adjusted_normative_data_from_a_wide_Italian_sample)  
> 33. Shulman's Clock Drawing Test Results \| PDF \- Scribd, [https\://www\.scribd.com/document/950265688/SHULMAN-S-CLOCK-DRAWING-TEST](https://www.scribd.com/document/950265688/SHULMAN-S-CLOCK-DRAWING-TEST)  
> 34. Scoring systems for the Clock Drawing Test: A historical review \- PMC, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC5619209/](https://pmc.ncbi.nlm.nih.gov/articles/PMC5619209/)  
> 35. 惠 明子 (Akiko Megumi) \- Handwriting-Based ADHD Detection for, [https\://researchmap.jp/meg\_a/published\_papers/43351720](https://researchmap.jp/meg_a/published_papers/43351720)  
> 36. Handwritten Patterns in Children with Attention Deficit Hyperactivity, [https\://www\.semanticscholar.org/paper/Handwritten-Patterns-in-Children-with-Attention-for-Walha-Baccouch/5fb2de58ffc59cd127ae8daf8582cb3194037cea](https://www.semanticscholar.org/paper/Handwritten-Patterns-in-Children-with-Attention-for-Walha-Baccouch/5fb2de58ffc59cd127ae8daf8582cb3194037cea)  
> 37. Detection of ADHD among children based on handwriting using, [https\://dlib.iit.ac.lk/xmlui/handle/123456789/3703](https://dlib.iit.ac.lk/xmlui/handle/123456789/3703)  
> 38. Is There a Deficit in Product and Process of Handwriting in Children, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC10813961/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10813961/)  
> 39. The Link Between the Applied Visual Strategy When Copying the, [https\://www\.mdpi.com/2075-4418/15/7/851](https://www.mdpi.com/2075-4418/15/7/851)  
> 40. (PDF) The Bender-Gestalt Test: A Systematic Review \- ResearchGate, [https\://www\.researchgate.net/publication/391248580\_The\_Bender-Gestalt\_Test\_A\_Systematic\_Review](https://www.researchgate.net/publication/391248580_The_Bender-Gestalt_Test_A_Systematic_Review)  
> 41. A deep learning approach for automated scoring of the Rey ... \- PMC, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC11604216/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11604216/)  
> 42. Automated versus human scoring of the Rey-Osterrieth Complex, [https\://www\.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2025.1746720/full](https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2025.1746720/full)  
> 43. Figure 2 from Automated scoring of Bender Gestalt Test using image, [https\://www\.semanticscholar.org/paper/Automated-scoring-of-Bender-Gestalt-Test-using-Moetesum-Siddiqi/a8b463b46a80e501830a0278c99e8f608998ca5f/figure/1](https://www.semanticscholar.org/paper/Automated-scoring-of-Bender-Gestalt-Test-using-Moetesum-Siddiqi/a8b463b46a80e501830a0278c99e8f608998ca5f/figure/1)  
> 44. Norm Determination Study of Trail Making Test, Enhanced Cued, [https\://www\.researchgate.net/publication/350608688\_NORM\_DETERMINATION\_STUDY\_OF\_TRAIL\_MAKING\_TEST\_ENHANCED\_CUED\_RECALL\_TEST\_and\_CLOCK\_DRAWING\_TEST\_for\_TURKISH\_SAMPLE\_BETWEEN\_6-18\_YEARS\_of\_AGE](https://www.researchgate.net/publication/350608688_NORM_DETERMINATION_STUDY_OF_TRAIL_MAKING_TEST_ENHANCED_CUED_RECALL_TEST_and_CLOCK_DRAWING_TEST_for_TURKISH_SAMPLE_BETWEEN_6-18_YEARS_of_AGE)  
> 45. Norm Determination Study of Trail Making Test, Enhanced Cued, [https\://www\.noropsikiyatriarsivi.com/sayilar/2021/aralik/58\_4/en/npa\_58\_4\_314-320.pdf](https://www.noropsikiyatriarsivi.com/sayilar/2021/aralik/58_4/en/npa_58_4_314-320.pdf)  
> 46. Norm Determination Study of Trail Making Test, Enhanced Cued, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC8665290/](https://pmc.ncbi.nlm.nih.gov/articles/PMC8665290/)  
> 47. İz Sürme Testi, Artırılmış İpuçlu Hatırlama Testi ve Saat Çizme Testi, [https\://www\.noropsikiyatriarsivi.com/sayilar/2021/aralik/58\_4/tr/npa\_58\_4\_314-320.pdf](https://www.noropsikiyatriarsivi.com/sayilar/2021/aralik/58_4/tr/npa_58_4_314-320.pdf)  
> 48. Saat Çizme Testinin Çocuk ve Ergenler için Gelişimsel ve Klinik, [https\://dergipark.org.tr/en/pub/ayna/article/922888](https://dergipark.org.tr/en/pub/ayna/article/922888)  
> 49. Network representations of digital clock drawings for cognitive, [https\://www\.medrxiv.org/content/10.64898/2026.10.15.26365699v1.full.pdf](https://www.medrxiv.org/content/10.64898/2026.10.15.26365699v1.full.pdf)  
> 50. Digitisation of Complex Engineering Drawings \| PDF \- Scribd, [https\://www\.scribd.com/document/585041473/publishedversion-NCA2018](https://www.scribd.com/document/585041473/publishedversion-NCA2018)  
> 51. New trends on digitisation of complex engineering drawings, [https\://d-nb.info/1165131420/34](https://d-nb.info/1165131420/34)  
> 52. A Fast High Precision Skew Angle Estimation of Digitized Documents, [https\://www\.iajit.org/downloadfile/2168](https://www.iajit.org/downloadfile/2168)  
> 53. An overview of existing literature on document skew detection, [https\://jier.um.edu.my/index.php/MJCS/article/download/40178/16310](https://jier.um.edu.my/index.php/MJCS/article/download/40178/16310)  
> 54. FARSI HANDWRITTEN WORD RECOGNITION USING, [http\://web.cecs.pdx.edu/\~mperkows/CLASS\_573/Kumar\_2007/report.pdf](http://web.cecs.pdx.edu/~mperkows/CLASS_573/Kumar_2007/report.pdf)  
> 55. Clock Drawing Test Object Detection Dataset by Company, [https\://universe.roboflow.com/company-4mkvs/clock-drawing-test](https://universe.roboflow.com/company-4mkvs/clock-drawing-test)  
> 56. A Survey on Deep learning based Document Image Enhancement, [https\://arxiv.org/html/2112.02719v4](https://arxiv.org/html/2112.02719v4)  
> 57. A Quality, Size and Time Assessment of the Binarization of ... \- PMC, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC9967561/](https://pmc.ncbi.nlm.nih.gov/articles/PMC9967561/)  
> 58. Document Rectification and Illumination Correction using a Patch, [https\://www\.cse.ust.hk/\~psander/docs/docrect.pdf](https://www.cse.ust.hk/~psander/docs/docrect.pdf)  
> 59. DocRes: A Generalist Model Toward Unifying Document Image, [https\://arxiv.org/html/2405.04408v1](https://arxiv.org/html/2405.04408v1)  
> 60. (PDF) Deep learning for real-time strawberry detection, ripeness, [https\://www\.researchgate.net/publication/417188937\_Deep\_learning\_for\_real-time\_strawberry\_detection\_ripeness\_classification\_and\_picking\_point\_localization\_a\_review\_of\_architectures\_field\_studies\_and\_open\_challenges](https://www.researchgate.net/publication/417188937_Deep_learning_for_real-time_strawberry_detection_ripeness_classification_and_picking_point_localization_a_review_of_architectures_field_studies_and_open_challenges)  
> 61. Accurate, Data-Efficient, Unconstrained Text Recognition with ... \- arXiv, [https\://arxiv.org/html/1812.11894v1](https://arxiv.org/html/1812.11894v1)  
> 62. A Comprehensive Evaluation of Data Augmentation Strategies for, [https\://www\.researchgate.net/publication/417141230\_A\_Comprehensive\_Evaluation\_of\_Data\_Augmentation\_Strategies\_for\_Offline\_Handwritten\_Text\_Recognition\_Across\_Deep\_Learning\_Architectures](https://www.researchgate.net/publication/417141230_A_Comprehensive_Evaluation_of_Data_Augmentation_Strategies_for_Offline_Handwritten_Text_Recognition_Across_Deep_Learning_Architectures)  
> 63. Data-Centric Strategies for Ancient Chinese Text Recognition, [https\://aclanthology.org/2026.lt4hala-1.31.pdf](https://aclanthology.org/2026.lt4hala-1.31.pdf)  
> 64. CNN-BiLSTM model for English Handwriting ... \- Research Square, [https\://assets-eu.researchsquare.com/files/rs-2274499/v1/20f95c1f14e29bc8b1a27afe.pdf](https://assets-eu.researchsquare.com/files/rs-2274499/v1/20f95c1f14e29bc8b1a27afe.pdf)  
> 65. OFFLINE HANDWRITING RECOGNITION USING DEEP LEARNING, [https\://research.sabanciuniv.edu/47179/1/10483904.pdf](https://research.sabanciuniv.edu/47179/1/10483904.pdf)  
> 66. Comprehensive Analysis of Random Forest and XGBoost ... \- MDPI, [https\://www\.mdpi.com/2227-7080/13/3/88](https://www.mdpi.com/2227-7080/13/3/88)  
> 67. Timo Aila \- Homepage, [https\://users.aalto.fi/\~ailat1/](https://users.aalto.fi/~ailat1/)  
> 68. Deep learning analysis of figure copying tasks for Parkinson's, [https\://researchportal.hw.ac.uk/files/172832351/1-s2.0-S1746809426016605-main.pdf](https://researchportal.hw.ac.uk/files/172832351/1-s2.0-S1746809426016605-main.pdf)  
> 69. JesunAhmadUshno/drawing-modality-test: PulseKey: research, [https\://github.com/JesunAhmadUshno/drawing-modality-test](https://github.com/JesunAhmadUshno/drawing-modality-test)  
> 70. trebledawson/Alzheimers-Clock-Drawing \- GitHub, [https\://github.com/trebledawson/Alzheimers-Clock-Drawing](https://github.com/trebledawson/Alzheimers-Clock-Drawing)  
> 71. Machine Learning for Alzheimer's Disease Prediction, [https\://actainnovations.com/index.php/pub/article/download/2024/1061](https://actainnovations.com/index.php/pub/article/download/2024/1061)  
> 72. A guide to machine learning for biologists \| Request PDF, [https\://www\.researchgate.net/publication/354550571\_A\_guide\_to\_machine\_learning\_for\_biologists](https://www.researchgate.net/publication/354550571_A_guide_to_machine_learning_for_biologists)  
> 73. Analyse granulométrique d'échantillons de sol par vision par, [https\://espace.etsmtl.ca/id/eprint/4065/1/PLANTE\_ST\_CYR\_Thomas.pdf](https://espace.etsmtl.ca/id/eprint/4065/1/PLANTE_ST_CYR_Thomas.pdf)  
> 74. Mixture or Defect? Diagnosing Stabiliser–Damage Confounding in, [https\://www\.researchgate.net/publication/415740741\_Mixture\_or\_Defect\_Diagnosing\_Stabiliser-Damage\_Confounding\_in\_CNN-Based\_Quality\_Control\_of\_Recycled-Stabilised\_Adobe\_Blocks](https://www.researchgate.net/publication/415740741_Mixture_or_Defect_Diagnosing_Stabiliser-Damage_Confounding_in_CNN-Based_Quality_Control_of_Recycled-Stabilised_Adobe_Blocks)  
> 75. Automating the Clock Drawing Test with Deep Learning and, [https\://research-portal.uea.ac.uk/en/publications/automating-theclock-drawing-test-withdeep-learning-andsaliency-ma/](https://research-portal.uea.ac.uk/en/publications/automating-theclock-drawing-test-withdeep-learning-andsaliency-ma/)  
> 76. Automatic Alzheimer Screening on Clock Drawing Test Using Deep, [https\://ieeexplore.ieee.org/document/10987679/](https://ieeexplore.ieee.org/document/10987679/)  
> 77. A vision transformer approach for fully automated and scalable, [https\://www\.scilit.com/publications/d368a1ac81f180dc73cedf69c97db82d](https://www.scilit.com/publications/d368a1ac81f180dc73cedf69c97db82d)  
> 78. Digital Twin Cognition: AI-Biomarker Integration in Biomimetic, [https\://www\.mdpi.com/2313-7673/10/10/640](https://www.mdpi.com/2313-7673/10/10/640)  
> 79. Computational approaches to Explainable Artificial Intelligence, [https\://www\.researchgate.net/publication/372756984\_Computational\_approaches\_to\_Explainable\_Artificial\_Intelligence\_Advances\_in\_theory\_applications\_and\_trends](https://www.researchgate.net/publication/372756984_Computational_approaches_to_Explainable_Artificial_Intelligence_Advances_in_theory_applications_and_trends)  
> 80. The application of explainable artificial intelligence (XAI) in ... \- PMC, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC11528818/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11528818/)  
> 81. XAI in EHR Research: A Scoping Review (DIGITAL HEALTH), [https\://www\.studocu.vn/vn/document/truong-dai-hoc-kinh-te-thanh-pho-ho-chi-minh/he-thong-thong-tin-quan-ly/xai-in-ehr-research-a-scoping-review-digital-health/170243961](https://www.studocu.vn/vn/document/truong-dai-hoc-kinh-te-thanh-pho-ho-chi-minh/he-thong-thong-tin-quan-ly/xai-in-ehr-research-a-scoping-review-digital-health/170243961)  
> 82. HEALTHINF 2024 Abstracts, [https\://healthinf.scitevents.org/Abstract.aspx?idEvent=PUdi+H2GutM=](https://healthinf.scitevents.org/Abstract.aspx?idEvent=PUdi+H2GutM%3D)  
> 83. ALPHA prototype: vision-LLM Clock Drawing Test (CDT) screening, [https\://github.com/NIH-CARD/clock\_collector](https://github.com/NIH-CARD/clock_collector)  
> 84. shariq-mohammed/clocknet: Build weighted spatial ... \- GitHub, [https\://github.com/shariq-mohammed/clocknet](https://github.com/shariq-mohammed/clocknet)  
> 85. Network representations of digital clock drawings for cognitive, [https\://www\.medrxiv.org/content/10.64898/2026.10.15.26365699v1](https://www.medrxiv.org/content/10.64898/2026.10.15.26365699v1)  
> 86. An AI-assisted Online Tool for Cognitive Impairment Detection Using, [https\://www\.medrxiv.org/content/10.1101/2021.03.06.21253047.full](https://www.medrxiv.org/content/10.1101/2021.03.06.21253047.full)  
> 87. Denis Keskin Dadakskn \- GitHub, [https\://github.com/Dadakskn](https://github.com/Dadakskn)  
> 88. Overly Optimistic Prediction Results on Imbalanced Data, [https\://www\.opentrain.ai/papers/overly-optimistic-prediction-results-on-imbalanced-data-a-case-study-of-flaws-an--arxiv-2001.06296/](https://www.opentrain.ai/papers/overly-optimistic-prediction-results-on-imbalanced-data-a-case-study-of-flaws-an--arxiv-2001.06296/)  
> 89. a Case Study of Flaws and Benefits when Applying Over-sampling, [https\://arxiv.org/abs/2001.06296](https://arxiv.org/abs/2001.06296)  
> 90. \[PDF\] Overly Optimistic Prediction Results on Imbalanced Data, [https\://www\.semanticscholar.org/paper/Overly-Optimistic-Prediction-Results-on-Imbalanced-Vandewiele-Dehaene/b027eb154f435fa4b59465544bbaa289be42e362](https://www.semanticscholar.org/paper/Overly-Optimistic-Prediction-Results-on-Imbalanced-Vandewiele-Dehaene/b027eb154f435fa4b59465544bbaa289be42e362)  
> 91. A User Guide for High-Throughput Workflows \- PMC \- NIH, [https\://pmc.ncbi.nlm.nih.gov/articles/PMC10722570/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10722570/)  
> 92. Handwriting-Based ADHD Detection for Children Having ASD Using, [https\://www\.ablesci.com/assist/detail?id=awoZLn](https://www.ablesci.com/assist/detail?id=awoZLn)  
> 93. Handwriting-Based ADHD Detection for Children Having ASD Using, [https\://ndlsearch.ndl.go.jp/books/R100000136-I1360302865745797760](https://ndlsearch.ndl.go.jp/books/R100000136-I1360302865745797760)  
> 94. ADHD, Dysgraphia, and Giftedness \- Scientific Archives, [https\://www\.scientificarchives.com/article/adhd-dysgraphia-and-giftedness](https://www.scientificarchives.com/article/adhd-dysgraphia-and-giftedness)  
> 95. Gülsen Erden Doctor of Psychology Professor at Beykoz University, [https\://www\.researchgate.net/profile/Guelsen-Erden](https://www.researchgate.net/profile/Guelsen-Erden)  
> 96. Automatic dementia screening and scoring by applying deep, [https\://pubmed.ncbi.nlm.nih.gov/33257744/](https://pubmed.ncbi.nlm.nih.gov/33257744/)  
> 97. (PDF) Automated Evaluation of Conventional Clock-Drawing Test, [https\://www\.researchgate.net/publication/360341412\_Automated\_Evaluation\_of\_Conventional\_Clock-Drawing\_Test\_Using\_Deep\_Neural\_Network\_Potential\_as\_a\_Mass\_Screening\_Tool\_to\_Detect\_Individuals\_With\_Cognitive\_Decline](https://www.researchgate.net/publication/360341412_Automated_Evaluation_of_Conventional_Clock-Drawing_Test_Using_Deep_Neural_Network_Potential_as_a_Mass_Screening_Tool_to_Detect_Individuals_With_Cognitive_Decline)  
> 98. Automatic Scoring of Cognition Drawings \- arXiv, [https\://arxiv.org/html/2312.16887v2](https://arxiv.org/html/2312.16887v2)  
> 99. Automatic, Qualitative Scoring of the Clock Drawing Test (CDT, [https\://pubmed.ncbi.nlm.nih.gov/34372476/](https://pubmed.ncbi.nlm.nih.gov/34372476/)  
> 100. zainab abbas harbi Al juburi, [https\://staff.uokufa.edu.iq/zainab.aljuburi/english/](https://staff.uokufa.edu.iq/zainab.aljuburi/english/)  
> 101. Applications of Computer Vision in Analysis of the Clock-Drawing, [https\://arxiv.org/html/2305.00063v1](https://arxiv.org/html/2305.00063v1)  
> 102. (PDF) The application of explainable artificial intelligence (XAI) in, [https\://www\.researchgate.net/publication/385409011\_The\_application\_of\_explainable\_artificial\_intelligence\_XAI\_in\_electronic\_health\_record\_research\_A\_scoping\_review](https://www.researchgate.net/publication/385409011_The_application_of_explainable_artificial_intelligence_XAI_in_electronic_health_record_research_A_scoping_review)  
> 103. A timely warning: Clock drawing errors in young adults and the long, [https\://www\.tandfonline.com/doi/full/10.1080/13854046.2026.2668647](https://www.tandfonline.com/doi/full/10.1080/13854046.2026.2668647)  
> 104. Clock drawing errors in young adults and the long-term validity of, [https\://www\.tandfonline.com/doi/pdf/10.1080/13854046.2026.2668647](https://www.tandfonline.com/doi/pdf/10.1080/13854046.2026.2668647)  
> 105. MIT Open Access Articles Balancing appearance ... \- DSpace@MIT, [https\://dspace.mit.edu/server/api/core/bitstreams/d5184f3e-1220-4a00-842a-397389692743/content](https://dspace.mit.edu/server/api/core/bitstreams/d5184f3e-1220-4a00-842a-397389692743/content)  
> 106. Generative Adversarial Network in Medical Imaging: A Review \- arXiv, [https\://arxiv.org/html/1809.07294v4](https://arxiv.org/html/1809.07294v4)  
> 107. Fine-tuned vision transformer for robust and interpretable plant, [https\://www\.growingscience.com/ijds/online/ijdns\_2026\_152.pdf](https://www.growingscience.com/ijds/online/ijdns_2026_152.pdf)  
> 108. arXiv:2205.08944v1 \[cs.CR\] 18 May 2022 \- Giovanni Apruzzese, [https\://www\.giovanniapruzzese.com/files/papers/eurosp22/eurosp22.pdf](https://www.giovanniapruzzese.com/files/papers/eurosp22/eurosp22.pdf)  
> 109. Key Technology Considerations in Developing and Deploying, [https\://medinform.jmir.org/2021/9/e28776/](https://medinform.jmir.org/2021/9/e28776/)  
> 110. ‪Gilles Vandewiele‬ \- ‪Google Scholar‬, [https\://scholar.google.com/citations?user=oPHQ2owAAAAJ\&hl=en](https://scholar.google.com/citations?user=oPHQ2owAAAAJ&hl=en)  
> 111. Generative Adversarial Networks for Image Augmentation in ... \- arXiv, [https\://arxiv.org/html/2204.04707v2](https://arxiv.org/html/2204.04707v2)  
> 112. Regularizing Neural Networks with Meta-Learning Generative Models, [https\://proceedings.neurips.cc/paper\_files/paper/2023/file/572cd21bd5dea96b065476b77d21b3c6-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2023/file/572cd21bd5dea96b065476b77d21b3c6-Paper-Conference.pdf)  
> 113. Cross-Lingual Transfer for Mammography Report Classification in, [https\://www\.mdpi.com/2078-2489/17/9/928](https://www.mdpi.com/2078-2489/17/9/928)  
> 114. Saat Çizme Testinin Çocuk ve Ergenler için Gelişimsel ve Kli \- TRDizin, [https\://search.trdizin.gov.tr/tr/yayin/detay/507787/](https://search.trdizin.gov.tr/tr/yayin/detay/507787/)  
> 115. Clocknet Vocational Training Centre \- NTA Training Providers Portal, [https\://trainingproviders.nta.com.na/training\_providers/clocknet-vocational-training-centre/](https://trainingproviders.nta.com.na/training_providers/clocknet-vocational-training-centre/)  
> 116. Clocknet Vocational Training Application \| PDF \- Scribd, [https\://www\.scribd.com/document/745588118/Civil-university-Application](https://www.scribd.com/document/745588118/Civil-university-Application)  
> 117. Clocknet Vocational Training Centre \- NTA Training Providers Portal, [https\://trainingproviders.nta.com.na/training\_providers/clocknet-vocational-training-centre-2/](https://trainingproviders.nta.com.na/training_providers/clocknet-vocational-training-centre-2/)  
> 118. Clocknet VTC Profile, [https\://cvtc.com.na/apply/wp-content/uploads/2026/09/Clocknet-VTC-Profile-2026.pdf](https://cvtc.com.na/apply/wp-content/uploads/2026/09/Clocknet-VTC-Profile-2026.pdf)  
> 119. STUDENT REGISTRATION FORM Requirements, [http\://clocknettechnologycollege.com/wp-content/uploads/2018/09/application.pdf](http://clocknettechnologycollege.com/wp-content/uploads/2018/09/application.pdf)  
> 120. Requirements & fees \| CVTC \- Clocknet Vocational Training centre, [https\://cvtc.com.na/page/requirements-fees](https://cvtc.com.na/page/requirements-fees)  
> 121. CLOCKNET VTC TRAINS ADMINISTRATORS ON NDP6 ... \- nbc, [https\://nbcnews.na/node/119248](https://nbcnews.na/node/119248)

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAsAAAAUCAYAAABbLMdoAAAAtklEQVR4Xu3PsQqBYRTG8bORHRPZKLdgolglC5dgsVHuwGxjUOx2JUoGF+AG5BqkpPh/3/neOr29g9Hgqd/gOU9vH5F/vksdN7xx9m7BZEXHU/8QSl903PAPoaxxR8qWGRyxNYeF6KtDN3KZ4YWS6Uai44rpJIcn9rYkO1y9TjqiL4xNl8YDc9PFaYuOm6aL/n3UdVHDwB3yoq/0kt8FXETHRSxRTm5xWjhhgxWqot98wMTsfiEfiUch+V8YOW0AAAAASUVORK5CYII=>

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAsAAAAUCAYAAABbLMdoAAAAgUlEQVR4XmNgGAVDH8gA8TogZgLiC0C8CiouBMQvgPgklA8GeUBsDcQKQPwPiAuQ5BKBeBkSHw4agPgXEIsgiSUBcRoSHw5uAPFONLE1QCyBJsbAA8T/gbgWSUwJiOcj8VHAKyCeCmVzMUA8LY2QRgVOQHwOiLcA8QogNkSVHjQAACdEEys0JyTSAAAAAElFTkSuQmCC>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGwAAAAVCAYAAACjSwvEAAAEIElEQVR4Xu2YV6gVVxSGf7tYgqjYHsSABntFFCvqQ1QSSUTsBUXELjYsoFFBBX0yBIKaaAqmgNgRu2AvqNgbeFFQQQVLsCBY1n/Xntw5687MmTnX61WYD/6H8+/N2TOz9l577Q2kpKSkpKTkM1C0zJofiTmicdZMCaez6JyoovEHiU6LDouOi3pnNiemkqiWNYUyokOinrahOClljc+ECqKboi7G7yd6LvrK/W4j+k/U/f8e8aku6i+6KJpl2jwaix6IvrANcflSdAP60O+c8lDwAut8/mvRdRSeocVNDegKuA99jmeis6IZvj6/Qj8025+IDvjayATRGeORK6LVxvtHdNR42dgguiPaB32GsICR3aL51kxKC+hAj0TlfX5VaADHG78kWAl9xjG2wdFDdALBE+oCNGh+mkH/b4rxFzm/tvHj0BHZAzZA9BCaIovEXuhgI9xv5uJd+Mg5NwLuP29FdWyDYy4Kf3zSEPpezY0/3PmjjD/d+V8bPw5xAsaJwD7tbUNSvoX+0SnoLN2B3B66OOBLMlhMhWEwDTaypjAMmi5LG3829H2HGH+S88NWchRxAkZuQ8cvEnyhW9ABmVq4IX8qeKshrCSvLLpmTccK6Oq0/AD9z8HGZ+qkP834cYgbMGaz36yZCxyIA26xDQmoBi1W7kEDPxLh1eX3onrWDOAP6HN1tQ2Ob0Q/W9Pxu+igNVGwV5VEwDaKtlszKdwE/xa9FL1C8FkiGwzMftFMUVNoSuVs2gQtYCw/QldHNlghPhWVtQ2On6DBD4KTb7M1EZ4SJzp/rPHj4AUsW7r7RXTMmklgOlwP3YBXQQddkNEjHjzn2JnJILIguAQ9vHoMhU6QbLSEPs9W2+DjKsLPNgxWUMAYKP7vaON7RUcuB2gvYLzViIIBY/bJCX7QNSiYUayquMEzpZXzOsVkMsJTHIN5GXpM4KZ7UlQzo0cwTFlRaaab6C9r+uAZLSgl8hDL/2U28LPU+WHVaBRewDhBo2BK5HksMQwWcz/PWX5YIXJgroIk8LQfBVcyz3ytEb6vWTpAn2WqbYAGnFdKDYzvJ6zoIDw4rzXeNhROV9+JWhkvCC9g82yDgdvEn9bMBlfCv9AUaOkLHTjodqAk2CM6j4LDLIPNZzwiaut1CoFpnrcjtqwnrIS5N3pntE7QGx3/FVY76Ld4jOBDuR+udvZdbBsMzDD+m5pImGLuQv+Y4rUUB/Lg4dO75qHYN/Fs+MBUES2H7lVcFSzhWWjU9XcKoT70PezB2YPfg+c7pmiurF6ZzfnFVx70m4StsiXQI9EL6FhvoEHZ6e/k8A7OnBwpITDQ9moqKbwaa2LNHODVFOuDoBWf4mBBVdT0zio17r4bBYuNhdZMyYTVLlOW/1iRhD7Ivi/FgZUpVxcvF2LxHvXM5Yio2Bt+AAAAAElFTkSuQmCC>