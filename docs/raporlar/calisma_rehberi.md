# Saat Çizimlerinden Görüntü İşleme Teknikleri ile DEHB Tespiti

Çalışmayı anlama ve hocaya anlatma rehberi · Tarık Toplu · 18.11.2026

Bu dosya, projede şimdiye kadar yaptığımız işleri ve teknik terimleri ilk kez duyan biri için açıklar. En önemli cümle şudur: **Bir modeli çalıştırdık, ancak şu anki veriyle modelin DEHB ile ilgili saat çizimi özelliklerini öğrendiğini kanıtlayamadık.** Fotoğraf çekim koşulları sonucu güçlü biçimde etkiliyor. Bu çalışma tanı koyan bir sistem değildir.

## 1. Proje tam olarak ne yapmaya çalışıyor?

Elimizde çocukların çizdiği saatlerin 49 telefon fotoğrafı var: 39'u DEHB, 10'u sağlam grubundan. Amaç, yalnızca saat çizimine bakarak iki grubu ayırabilen bir bilgisayar yöntemi olup olmadığını araştırmak. Sayfalarda işlem ve yazılar da var. Bunlar görevle ilgili olmadığı için saati fotoğraftan ayırıyoruz.

Her fotoğrafın bir sınıf etiketi var. Bilgisayar, eğitim bölümündeki fotoğraf ve etiketlerden örüntü öğreniyor; daha önce görmediği test bölümünde tahmin yapıyor. Tahmin genellikle 0 ile 1 arasında bir DEHB olasılığı. Bu sayı tek başına klinik yorum veya tanı değildir.

## 2. Başından sonuna ne yaptık?

1. **Veriyi denetledik.** 49 dosyanın boyutunu, sınıfını, çekim tarihini ve dosya bütünlüğünü kaydettik. Çok benzer veya yinelenmiş saat çizimi aradık; belirlenen yakınlık eşiğinde kopya bulmadık.
2. **Saati ayırdık.** Sen, fotoğraflar karışık ve anonim sıradayken 49 saatin çevresine birer kutu çizdin. Bu kutulara R0 diyoruz. Klasik görüntü işleme yöntemi R1 ve YOLO11 saat dedektörü R2 de aynı işi otomatik yapmaya çalıştı.
3. **Görüntüyü hazırladık.** Kırpılan saati kareye yerleştirdik; griye çevirme, aydınlatma düzeltme, siyah beyaza çevirme ve kenar çıkarma seçenekleri geliştirdik.
4. **Modelleri eğittik ve karşılaştırdık.** El yapımı saat ölçüleri, önceden eğitilmiş görüntü ağları, bu ağların ince ayarı, YOLO11 ve model ortalamaları denendi.
5. **Kontrol deneyleri yaptık.** Saatin şekline bakmayan sayfa istatistikleriyle ve saati fotoğrafta kapatarak da tahmin ürettik. Bunlar projenin en kritik deneyleri oldu.
6. **Sonuçları kaydettik.** Test katındaki her görüntünün tahmini saklandı; tablolar bu kayıtlardan üretildi. Basit bir gösterim arayüzü de hazırlandı.

## 3. Kullanılan teknoloji ve yöntemler ne demek?

**Python** programlama dili. **OpenCV** ve **scikit-image** görüntüyü kırpmak, aydınlatmayı düzeltmek ve çizgi/şekil ölçmek için kullanıldı. **scikit-learn** daha küçük sınıflandırıcıları ve değerlendirme bölmelerini sağladı. **PyTorch/torchvision** önceden eğitilmiş görüntü ağlarını çalıştırdı. **Ultralytics YOLO11** saat bulma ve sınıflandırma denemelerinde kullanıldı. **Streamlit** basit arayüzü oluşturdu. **uv**, Python paketlerini ve çalışma ortamını sabit tutuyor. Ham fotoğraflar buluta yüklenmedi.

**Saat bölgesi (ROI):** Fotoğrafın yalnızca saati içeren kısmı. R0 elle çizilen kutu, R1 klasik algoritma, R2 YOLO11 dedektörüdür. R1'in elle kutuya ortalama örtüşmesi 0,83; R2'ninki 0,79. Örtüşme 1 olursa kutular aynı demektir.

**Ön işleme:** Modellerin göreceği görüntüyü hazırlama. P0 düz gri; P1 ışık farkını azaltıp yerel kontrastı artırır; P2 çizgiyi siyah, zemini beyaz yapan Sauvola işlemini kullanır; P3 gri görüntüye ve kontrasta bir de kenar bilgisini ekler. Bunlar farklı sorulara cevap verir: ışık etkisini azaltınca sonuç değişiyor mu, model çizgiye mi bakıyor?

**El yapımı öznitelik:** Saatten bizim tanımladığımız sayılar. Örneğin daire ne kadar düzgün, rakamlar çevreye nasıl yayılmış, merkez kaymış mı, akrep ve yelkovan açısı nasıl? Doku ve çizgi ölçüleri de eklendi. Bu sayıların tamamı daha sonra sınıflandırıcıya verilir.

**Lojistik regresyon (LR):** Bu ölçülerden bir olasılık çıkaran, görece basit bir sınıflandırıcı. **SVM:** İki sınıf arasına ayırıcı sınır koymaya çalışan yöntem. **Rastgele orman (RF):** Birçok karar ağacının oyunu birleştirir. H1 bu ölçülerle LR, H4 aynı aileyle RF kullanır.

**CNN ve ViT:** Görüntüden kendi özniteliklerini çıkaran ağlar. ResNet50, MobileNetV2, DenseNet121, EfficientNet-B0 ve GoogLeNet CNN ailesindendir; ViT görüntüyü parçalara ayıran farklı bir ağdır. F kolunda ağların önceden öğrenilmiş gövdesi sabit tutuldu; yalnız çıkardıkları sayıları LR/SVM/RF'ye verdik. F1 ResNet50, F5 DenseNet121 kullanır. T kolunda son katmanları bizim verimizle yeniden eğiterek **ince ayar** yaptık. Ön eğitimli ağırlık kullanıldı, ancak dış veri setinden yeni örneklerle eğitim yapılmadı.

**YOLO11:** Görüntüde nesne bulabilen veya tüm görüntüyü sınıflandırabilen model ailesi. R2 saatin yerini buluyor. Y1a, danışmanın el yazısı çalışmasındaki nesne tespiti ayarlarını bu göreve taşıyan tekrardır. Y2 ise kırpılmış saat görüntüsünü sınıflandırır. Danışmanın makalesindeki sonuç ile buradaki Y1a sonucu doğrudan kıyaslanamaz; veriler ve görev farklı.

**Topluluk:** Birden çok modelin olasılıklarını ortalamak. E1 H1, F1 ve Y2'yi; E2 H1 ve F1'i birleştirdi. Amaç tek bir modelin hatasını azaltmaktı.

**Model kodları nasıl okunur?** Harf yaklaşımı, sayı o yaklaşım içindeki deneyi gösterir: H el yapımı öznitelik, F sabit tutulan ön eğitimli ağ, T ince ayar, Y YOLO11, E topluluk, K kontrol. Örneğin F5 “beşinci derin ağ deneyi”dir; beş katlı değerlendirme anlamına gelmez. Bir modelin çok katmanlı veya yeni olması daha iyi sonuç vereceğini garanti etmez. Hangi girdiyi gördüğünü ve hangi test bölmelerinde ölçüldüğünü bilmek gerekir.

## 4. Hangi veri artırmaları denendi?

Veri artırma, eğitimdeki bir saatten küçük değişikliklerle yeni görünümler üretmektir. Test fotoğraflarına uygulanmaz. Yeni çocuk verisi yaratmaz; yalnız var olan çizimi farklı açılarda gösterir.

| Seçenek | İçerik | Gerçekte koşulan karşılaştırma |
|---|---|---|
| A0 | Artırma yok | H1, F1, Y2 ve birçok başka deneyin temeli |
| A1 | En fazla 10 derece döndürme, %85–115 ölçek, %10 kaydırma ve hafif eğme | H1 0,63 → H7 0,73 AUC |
| A2 | A1'e ek parlaklık/kontrast, hafif bulanıklık, gürültü, perspektif | F1 0,63 → F9 0,59; Y2 0,63 → Y5 0,64; T kollarında da kullanıldı |
| A3 | A2'ye ek çizgi kalınlığı ve elastik bozulma | Yazılımda tanımlı; bu raporda A3 sonuç koşusu yok |
| TTA | Test sırasında aynı saatin −2, −1, 0, +1, +2 derece görünümlerinin ortalaması | F1 0,63 → F10 0,63; eğitim artırması değildir |

**Bu tablodan nasıl sonuç çıkarılır?** H1 ile H7 aynı temel modeldir; fark A1 artırmasıdır. H7'nin AUC'sinin yüksek çıkması A1'in bu kol için yararlı olabileceğini düşündürür. F1 ile F9 karşılaştırmasında ise A2 yarar göstermedi. Y2 ile Y5 arasında fark çok küçük. Dolayısıyla “veri artırma genel olarak iyidir” diyemeyiz; her yöntemi kendi artırmasız sürümüyle karşılaştırmalıyız. Üstelik 49 görüntüde farkın tesadüf veya çekim koşullarıyla ilişkili olma olasılığı yüksektir.

Saati aynadan yansıtır gibi çevirmek veya 90/180 derece döndürmek rakam konumunu değiştirir; normal deneylerde kullanılmadı. Y1a'da danışmanın yazılım çağrısını birebir tekrarlamak için Ultralytics'in varsayılan yatay çevirme ayarı açık bırakıldı; Y1b'de kapatıldı. Az bulunan sağlam sınıfından eğitimde daha fazla artırılmış kopya üretme seçeneği de denendi: eğitim görüntüsü başına sağlam için 16, DEHB için 4 kopya. Bu yeni bağımsız çocuk sayısını artırmaz. **SMOTE**, görüntü değil, ölçü vektörleri arasında yapay örnek üreten ayrı bir dengeleme yöntemidir; H1 için denendi (AUC 0,63, belirgin değişim yok).

## 5. Sonuçlar nasıl okunmalı?

**ROC-AUC:** Rastgele seçilen bir DEHB ve bir sağlam örneği doğru sıraya koyabilme gücü. 0,50 yaklaşık şans düzeyi, 1,00 kusursuz sıralama. **Dengeli doğruluk:** İki sınıftaki doğru bulma oranlarının ortalaması; 39'a 10 dengesizliğini dengeler. **MCC:** İki sınıftaki doğru ve yanlışları birlikte hesaba katar; 0 yaklaşık ilişkisizliktir. **Özgüllük:** Sağlam çocukların ne kadarını sağlam bulduğu. Bu veri setinde birçok modelin özgüllüğü düşüktür.

| Deney | Basit anlamı | AUC | Ne öğreniyoruz? |
|---|---|---:|---|
| K0 | Herkese DEHB de | 0,49 | Doğruluğu %79,6 olsa da ayırt etmez |
| H1 | Saat ölçüleri + LR | 0,63 | Önceden seçilen ana yöntem |
| H4 | Aynı ölçüler + rastgele orman | 0,73 | Sınıflandırıcı değişince AUC yükseldi, dengeli doğruluk 0,54 kaldı |
| H7 | H1 + A1 artırma | 0,73 | Geometrik artırmanın H1'e etkisini ölçtü |
| F1 | ResNet50 + LR | 0,63 | Önceden seçilen ana yöntem |
| F2 | ResNet50 + rastgele orman | 0,72 | Aynı ağdan çıkan ölçülere farklı sınıflandırıcı uygulandı |
| Y2 | Kırpılmış saat + YOLO11 | 0,63 | Önceden seçilen ana yöntem |
| F5 | DenseNet121 + LR | 0,79 | Denenen saat modellerinin en yüksek AUC'si |
| F6 | EfficientNet-B0 + LR | 0,74 | F1/F5 ile ağ seçimini karşılaştırdı |
| T2 | MobileNetV2 son blok ince ayarı | 0,65 | Ağın son kısmı bu veriyle yeniden eğitildi |
| Y3 | Tam sayfa + YOLO11 | 0,78 | Saat dışı sayfa ipuçlarını da görebilir |
| E1 | H1 + F1 + Y2 olasılık ortalaması | 0,67 | Birleştirme tek başına F5'i geçmedi |
| K1 | Sayfanın genel fotoğraf istatistikleri | 0,95 | Çekim ve sayfa farkları çok güçlü ipucu |
| K2 | Saat kapatılmış sayfa | 0,74 | Saat dışındaki bilgi de tahmine yetebiliyor |
| Y1a | Danışman yaklaşımının bu veride tekrarı | 0,48 | Bu görevde çalışmadı; çoğunluk sınıfına yöneldi |

Tablodaki AUC değerleri tekrarlı testlerin ortalamasıdır ve yuvarlanmıştır. H/F/K deneyleri 10, T/Y/E1 deneyleri 3 tekrar kullandı; bu nedenle küçük farklara kesin sıralama gibi bakmamalıyız. F5'in AUC 0,79 olması tek başına başarı kanıtı değildir: K1 yaklaşık 0,95 ve K2 yaklaşık 0,74 alıyor. Modellerin saatten ayırt ettiğini söylemek için saati kullanmayan kontrolleri güvenilir biçimde geçmeleri gerekir. Hiçbiri bu koşulu karşılamadı. Üstelik aynı gün çekilen 44 fotoğrafla K1 yeniden çalıştırıldığında AUC yaklaşık 0,91 kaldı. Demek ki sorun yalnız tarih etiketi değil; ışık, sayfa düzeni, kâğıt ya da çekim mesafesi de sınıfla ilişkili olabilir. Hangisinin ne kadar etkili olduğu henüz kesin değil.

**AUC ile dengeli doğruluk neden farklı?** AUC, fotoğrafları olasılığa göre sıralamaya bakar; “DEHB” kararının verileceği tek bir eşik seçmez. Dengeli doğruluk ise eşikten sonra oluşan doğru ve yanlış kararlara bakar. Örneğin H4'ün AUC'si 0,73 iken dengeli doğruluğu 0,54'tür. Sıralaması fena görünmese de kullanılan karar eşiğinde sağlam çocukların büyük bölümünü DEHB diye etiketler. T4'te fark daha da belirgin: AUC 0,67, dengeli doğruluk 0,50 ve özgüllük 0,00. Bu yüzden AUC'yi tek başına “kullanıma hazır” diye yorumlamıyoruz.

**Kontrol deneyi neden zorunlu?** K1 tam fotoğrafın birkaç genel sayısını kullanır; saatin rakam veya akrep-yelkovan yapısını çözmez. K2'de saat pikselleri kapatılır. Bu iki denetim yine yüksek skor veriyorsa modelin ışık, kâğıt, arka plan veya sayfa düzeninden faydalanma olasılığı vardır. Bir saat modeli K2'den biraz yüksek çıksa bile farkın güven aralığı sıfırı içeriyorsa üstünlük gösterilmiş sayılmaz. Bu çalışmada önceden belirlenen karar koşulu hiçbir kol için sağlanmadı.

## 6. Hangi kaynaklardan ne aldık?

**Ghanizadeh (2013) ve Kibby (2002):** DEHB bağlamında saat çiziminin hangi parçalarının incelenebileceğini gösterdi; rakamların yerleşimi ile akrep ve yelkovan ölçülerini bu yüzden ele aldık. **Yıldız Budak, Adak ve Sarıgedik (2025) ile ilgili tez:** Danışmanın YOLO11 yaklaşımını karşılaştırma yöntemi olarak aldık. **Amini ve arkadaşları (2021):** Saat çizimi görüntüsünde ön eğitimli ağ ve veri artırma fikrine dayanak oldu; bu yetişkin demans çalışmasının sonuçlarını çocuklarda DEHB başarısı olarak kullanmıyoruz. **Sauvola (2000):** Siyah beyaz çizgi çıkarma yöntemi. **Vabalas (2019) ve Varoquaux (2018):** Az veriyle değerlendirme ve hata payı. **Geirhos (2020) ve DeGrave (2021):** Modellerin görev dışı kolay ipuçlarına, yani kısayollara dayanabileceğini gösteren çalışmalar.

Tam kaynakça ve her deneyin kaynak kimliği `docs/literatur/yontem_kararlari.md` ile `configs/experiments.yaml` içinde bulunur. Bazı kaynaklar yetişkin demans, Parkinson veya başka çizim görevleriyle ilgilidir; bunlar yalnız yöntem fikri sağlar, DEHB için beklenen başarı oranı vermez.

## 7. Hocaya bir dakikada nasıl anlatırım?

“49 fotoğrafta çocukların saat çiziminden DEHB ve sağlam gruplarını ayırmayı araştırdık. Önce 49 saati etiket bilgisi görmeden kutuladık; otomatik saat bulucuları da geliştirdik. El yapımı saat ölçüleri, önceden eğitilmiş görüntü ağları, ince ayar ve YOLO11 yöntemlerini aynı test bölmelerinde karşılaştırdık. Hafif geometrik artırma H1'in AUC'sini 0,63'ten 0,73'e çıkardı; daha yoğun fotoğraf artırması ResNet50'yi iyileştirmedi. En yüksek saat modeli F5, AUC 0,79 aldı. Fakat saatin biçimini kullanmayan fotoğraf istatistikleri AUC 0,95, saati kapatılmış sayfa AUC 0,74 aldı. Bu yüzden şu aşamada modelin saatten DEHB özelliği öğrendiğini söyleyemiyoruz. Sınıflar çekim koşullarıyla karışıyor. Sonraki adım aynı koşullarda daha dengeli veri toplamak ve kısayol denetimlerini sürdürmek.”

## 8. Hoca sorarsa kısa cevaplar

**Neden %79,6 doğruluk başarı değil?** Çünkü 49 görüntünün 39'u DEHB. Hepsine DEHB diyen sistem de %79,6 doğru görünür, fakat hiçbir sağlamı bulamaz.

**Neden sabit test kümesi ayırmadık?** Sadece 10 sağlam var. Küçük bir tek test kümesinde 1–2 sağlam kalırdı. Her görüntünün farklı turlarda test edildiği tabakalı 5 katlı düzen kullandık. Bu da küçük örneklem belirsizliğini tümüyle gidermez.

**Model neden saati kırpınca da fotoğraf koşullarını öğrenebilir?** Kırpılan bölgenin içinde bile kâğıdın tonu, gölge, kalem koyuluğu ve çekim keskinliği kalabilir. Daha geniş otomatik kutular sayfa arka planını da artırabilir.

**Danışmanın yöntemi neden burada düşük?** Çalışmadaki görev el yazısı, buradaki görev saat çizimi; veri büyüklüğü ve etiket yapısı da farklı. Buradaki tekrarda Y1a AUC 0,48 verdi. Bu, önceki çalışmanın yanlış olduğunu göstermez.

**Neden F5'i hemen seçmiyoruz?** F5 diğer saat modellerinden yüksek AUC aldı, fakat saat dışı denetimler de güçlü. Önce kısayol etkisini ayırmamız ve farklı çekim koşullarında doğrulamamız gerekir.

**Şimdi ne yapılmalı?** Aynı kâğıt, ışık, kamera ve çekim düzeniyle iki sınıftan yeni çizimler toplanmalı. Aynı çocuğun birden fazla görüntüsü varsa birlikte test/eğitim ayrılmalı. Kalan ön işleme ve kırpma karşılaştırmaları ile hata analizi tamamlanmalı.

## Kaynak ve kayıtların yeri

- Yöntem ve kaynak anahtarı: `docs/literatur/yontem_kararlari.md`
- Uygulama planı: `docs/superpowers/plans/2026-11-17-dehb-saat-siniflandirma.md`
- Her deneyin ayarı: `configs/experiments.yaml`
- Sayısal sonuçlar: `runs/summary.csv`, ayrıntılı tahminler `runs/*/predictions.csv`
- Danışmana verilecek kısa 3. ara rapor: `docs/raporlar/rapor3_sade.pdf`
