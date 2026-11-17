# BSM 401 — 3. Ara Rapor (19.11.2026)

**Proje:** Saat Çizimlerinin Görüntü İşleme ile Analizi
**Öğrenci:** Tarık Toplu · **Danışman:** M. Fatih Adak

> Bu sistem tanı koymaz. Amaç, uzman değerlendirmesini destekleyen bir karar destek aracının fizibilitesini incelemektir. Bütün sonuçlar 49 görüntülük küçük bir veriye dayanır ve keşif niteliğindedir.

## 1. Bu dönemde yapılanlar

1. Üç tur literatür taraması yapıldı. Görüntü tabanlı makalelerin tam metinleri incelendi ve özetlendi (`docs/literatur/makale ozetleri.pdf`).
2. Bir yöntem karar belgesi hazırlandı (`docs/literatur/yontem_kararlari.md`). Tek bir yöntem seçmek yerine birden çok model kolu, ön işleme, veri artırma ve kontrol modeli aynı veri bölmeleri üzerinde karşılaştırılacak şekilde tasarlandı.
3. Yazılım altyapısı kuruldu (Python, `cdt` paketi). Veri manifesti, bölme dosyası, saat bölgesi bulma, ön işleme, öznitelik çıkarımı, sınıflandırıcılar, YOLO11 ve ince ayar kolları, metrikler ve Streamlit arayüzü yazıldı. Her modül otomatik testlerle doğrulandı.
4. Veri denetimi yapıldı ve önemli bir karıştırıcı faktör bulundu (Bölüm 3).
5. 49 fotoğrafta saat bölgesi elle etiketlendi. Etiketleme etikete kör yapıldı: görüntüler karışık sırada ve anonim adlarla gösterildi.
6. Kontrol modelleri ile el yapımı öznitelik ve CNN öznitelik kollarının ilk sonuçları alındı (Bölüm 5).

## 2. Literatürden çıkan sonuçlar

- DEHB'li çocukların saat çizimini statik görüntüden otomatik sınıflandıran yayımlanmış bir çalışma bulunamadı. Bu, projenin özgün katkı alanıdır.
- En yakın çalışma danışmanın grubuna ait: Yıldız Budak, Adak ve Sarıgedik (2025, IEEE ICHORA). Çocukların el yazısı görüntülerinden YOLO11 ile DEHB/kontrol ayrımı yapılmış ve 67 görüntülük testte doğruluk %72, AUC 0,75 bildirilmiş. Bu projede aynı yöntem saat çizimine uyarlanarak karşılaştırma kolu olarak kullanılıyor (Y1a birebir tekrar, Y1b, Y2).
- Klinik literatüre göre DEHB'li çocuklarda rakam yerleşimi ile akrep ve yelkovan ayarı bozuluyor (Ghanizadeh 2013; Kibby vd. 2002). El yapımı öznitelikler bu bulgulara dayanıyor.
- Diğer makalelerden şu yöntemler alındı: saati sayfadan ayırma (Hu vd. 2026), veri artırma reçetesi (Langer vd. 2024), donmuş CNN öznitelikleri + SVM/LR (Kunhoth vd. 2023; Ahmad Khair vd. 2026). Bu çalışmalar yetişkin demans, Parkinson veya disgrafi alanındadır ve "komşu alan" olarak etiketlenmiştir; sonuçları DEHB için beklenti oluşturmaz.

## 3. Veri ve denetim

- 49 telefon fotoğrafı (3120×4160): 39 DEHB, 10 sağlam. Kişi kimliği, yaş ve cinsiyet bilgisi yok.
- **Çekim oturumu sınıfla karışık:** DEHB fotoğraflarının 39'u da 03.01.2022 oturumunda çekilmiş. Sağlamların 5'i aynı gün, 5'i 09.03.2022'de çekilmiş.
- Fotoğraf istatistikleri sınıflar arasında farklı. Sayfa parlaklığının standart sapması DEHB'de 57,5 ± 4,6, sağlamda 68,6 ± 3,5.
- Aynı çizimin tekrarı yok: en benzer iki çizim arasındaki fark 78/256 bit, eşik 20.

## 4. Yöntem

**Saat bölgesi.**
- R0: etikete kör elle çizilen kutu (varsayılan).
- R1: klasik bulucu (bağlı bileşenler, mürekkep yoğunluğu ve en-boy oranı kuralı). Elle çizilen kutulara karşı ortalama IoU 0,83; görüntülerin %92'sinde IoU ≥ 0,7.
- R2: YOLO11s saat dedektörü.

**Ön işleme.** Aydınlatma düzeltme, CLAHE, Sauvola eşikleme ve Canny kanalı ile dört varyant (P0–P3).

**Veri artırma.** Yalnızca eğitim kısmına uygulanır. Döndürme ±10°, ölçek, kaydırma, shear, parlaklık/kontrast, bulanıklık, gürültü, perspektif, çizgi kalınlığı ve elastik bozulma. **Çevirme ve 90°/180° döndürme yasak**, çünkü saat yönünü bozarlar.

**Model kolları.**
- K: kontrol modelleri (Bölüm 4.1).
- H: el yapımı geometri ve doku öznitelikleri + LR/SVM/RF.
- F: donmuş ImageNet CNN öznitelikleri + LR/SVM/RF. Danışmanın çalışmasındaki "Forest CNN" karşılaştırması F2'dir.
- T: ince ayar (MobileNetV2, GoogLeNet).
- Y: YOLO11 kolları.
- E: topluluk.

**Doğrulama.** Sabit test kümesi kullanılmadı. Tabakalı 5-katlı çapraz doğrulama 10 kez tekrarlandı; her test katında 2 sağlam örnek var. Hiperparametreler iç 4-katlı CV ile seçildi. Doldurma, ölçekleme ve sınıf ağırlığı gibi her şey yalnızca eğitim katından öğrenildi.

**Metrikler.** Birincil: ROC-AUC, dengeli doğruluk, MCC. Ayrıca duyarlılık, özgüllük, kesinlik ve doğruluk (danışmanın tablosuyla aynı biçim). Güven aralıkları bootstrap ile, özgüllük aralığı Wilson yöntemiyle hesaplandı. Herkese "DEHB" diyen bir model doğruluk %79,6 ve F1 0,886 alır; bu yüzden doğruluk ve F1 birincil metrik değildir.

### 4.1 Kısayol denetimi

- K1, saat çizimini görmeden yalnızca fotoğrafın genel istatistikleriyle (parlaklık, renk, keskinlik, dosya boyutu) sınıflandırır.
- K2, saat kutusu maskelenmiş sayfayla sınıflandırır.
- Bir kolun "saat çiziminden ayırt ettiği" ancak bu iki kontrolü eşli bootstrap ile geçerse söylenir.

## 5. İlk sonuçlar

Tablolar `docs/raporlar/tablolar.md` dosyasında; bu dosya `uv run cdt tables` komutuyla sonuç dosyalarından otomatik üretilir.

<!-- SONUÇLAR: koşular bitince tablolar.md'den aktarılacak -->

## 6. Riskler ve sınırlılıklar

- Örneklem çok küçük ve dengesiz (10 sağlam). Özgüllük tahmininin güven aralığı çok geniş; örneğin 9/10 doğru için %95 GA 0,60–0,98.
- Çekim oturumu ve fotoğraf koşulları sınıfla karışık olduğu için bir modelin saat çiziminden mi, fotoğraftan mı öğrendiği tam olarak ayrıştırılamayabilir.
- Yaş bilgisi yok, oysa çocuklarda saat çizimi performansı yaşla güçlü biçimde değişiyor.
- Harici doğrulama yapılmadı.

## 7. Kalan iş (10.12'ye kadar)

- YOLO11 ve ince ayar kollarının tamamlanması.
- Ablasyonlar (ROI, ön işleme, veri artırma, TTA, dengesizlik yöntemi).
- Topluluk modelleri ve permütasyon testi.
- Grad-CAM ve öznitelik önemi analizi.
- Kazanan hattın Streamlit arayüzüne aktarılması.
- 4. rapor.

**Danışmana sorular:**
1. Aynı çocuğun birden fazla fotoğrafı var mı?
2. Yaş ve sınıf bilgisi paylaşılabilir mi?
3. Veri, el yazısı çalışmasıyla aynı çocuklardan mı geliyor?
4. Aynı koşullarda çekilmiş ek sağlam örnek toplanabilir mi?
