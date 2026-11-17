# Görüntü Tabanlı Makalelerden Yöntem Özeti

Kaynak: `makale_matrisi.csv` (her satır makalenin tam metninden çıkarıldı). Tüm çalışmalar **yetişkin/yaşlı** grupta (demans, MCI, Parkinson); DEHB'li çocukların saat çizimine görüntü işleme uygulayan çalışma bulunamadı. Bu yüzden aşağıdakiler "komşu alan" yöntemleridir.

## 1. Veri artırma: ne kullanılmış?

| Teknik | Kullanan | Aralık | Bizde |
|---|---|---|---|
| Küçük döndürme | 14, 15, 17, 29, 33 | ±10° (14), ±30° (15), ±45° (29) | **Evet**, ±10–15° |
| Zoom / ölçekleme | 14, 17, 29, 33 | ±%15, 0.7–1.0 | **Evet** |
| Kaydırma (shift) | 14, 18, 29, 33 | ±%10, ±10 piksel | **Evet** |
| Shear | 14, 29 | ±%10, ±10° | **Evet**, hafif |
| Parlaklık/kontrast | 25 | — | **Dikkat**: bizde parlaklık sınıfla karışık; train'de rastgele parlaklık, karıştırıcıyı bozmak için faydalı |
| Gürültü, çizgi ekleme | 25, 29 (Crop-Net) | — | **Evet**, telefon fotoğrafı gerçekçiliği için |
| Rastgele boyutlandırmalı kırpma | 15, 25 | 224 | Kısmen (saatin tamamı kadrajda kalmalı) |
| Yatay/dikey çevirme | 15, 16 | — | **Hayır** (saat yönü tersine döner) |
| 90°/180° döndürme | 16 | — | **Hayır** (12 aşağıda kalır) |
| Siyah-beyaz ters çevirme | 16 | — | Gereksiz |
| Elastik bozulma | (Simard 2003, kaynak 42; el yazısı) | — | **Evet**, el çizimine uygun |
| Azınlık sınıfını fazla çoğaltma | 14 (20 kat) | — | Bizde sağlam sınıfı (10) için uygun |

Ortak kural: test/validasyon görüntüleri **çoğaltılmamış** orijinallerdir (14 ve 16 açıkça belirtiyor).

## 2. Modeller ve mimariler

| Yaklaşım | Makaleler | Not |
|---|---|---|
| Transfer öğrenme, gövde donuk, sadece baş eğitilir | 14 (MobileNetV2 + GAP + softmax), 29 (önce donuk ViT) | **Küçük veri için en uygun**; n=49'da ilk tercih |
| Transfer öğrenme, tam ince ayar | 15 (VGG16/ResNet-152/DenseNet-121), 25, 33 (GoogLeNet/VGG/ResNet-50/Inception) | 1000+ görüntüde yapılmış; bizde aşırı öğrenme riski yüksek |
| Sıfırdan küçük CNN | 16 (miniVGG: 4 konv blok + FC), 17 (basit CNN + dropout 0.2–0.3) | 16'da 40 bin görüntü var; bizde zayıf kalır |
| ViT | 29, 25 | 29: ViT-L/16 en iyisi ama 54 bin görüntüyle önceden eğitilmiş |
| Bölütleme (U-Net) + parça puanlama | 18 (çerçeve, akrep-yelkovan, rakamlar ayrı), 19 (kontur + MNIST rakam CNN) | Açıklanabilir öznitelik üretmek için |
| Kural tabanlı klasik görüntü işleme | 32 (eşikleme, iskelet, bağlantı bileşenleri), 19 | El yapımı öznitelik kolu için şablon |
| Derin öznitelik + doğrusal model | 14 (+lojistik regresyon), 29 (ViT öznitelik + Lasso, iç içe LOOCV) | **Bizim n için en savunulabilir değerlendirme** |

Sık görülen baş değişikliği: son FC katmanı atılır → **Global Average Pooling** → 2 sınıflı çıkış (14, 15, 29, 33).

## 3. Optimizasyon ve eğitim ayarları

| Ayar | Değerler |
|---|---|
| Optimizer | Adam (16, 17, 23, 29; 14'te belirtilmemiş); SGD+momentum (33); 15'te Adam/SGD/RMSprop karşılaştırıldı |
| Öğrenme oranı | 3e-4 (14, 33), 1e-3 (16, Keras varsayılan), 2e-5 (29, ViT ince ayar) |
| LR planı | Her 7 epokta ×0.1 (15); platoda ÷5 (29) |
| Batch | 32 (14, 16, 33), 20 (17), 16 (25) |
| Epok | 50–400; hepsinde erken durdurma |
| Kayıp | (Binary/categorical) cross-entropy; 29'da puan regresyonu için MSE |
| Düzenlileştirme | Dropout 0.2–0.3 (17), weight decay (25), GAP (14), donuk gövde |
| Sınıf dengesizliği | Azınlığı fazla çoğaltma (14), çoğunluğu azaltma (16), LLE ile dengeli bölme (15) |

## 4. Ön işleme

- **Kırpma**: 16 otomatik kare kırpma; 29 **Crop-Net** ile telefon fotoğrafından saati bulma (gölge, alakasız yazı sorunlarını çözüyor). Bizim için en ilgili yöntem.
- **Boyut**: 112 (16), 128 (14, 18), 224 (15, 25, ViT).
- **Normalizasyon**: /255 (14, 17); ImageNet ort./std (15); düşük pikselleri sıfırlama (29).
- **İkili görüntü**: global eşikleme (32), eşikleme + kontur (19, 23).

## 5. Bizim projeye çıkarımlar (n=49, 39/10)

1. **Ana kol**: donuk ImageNet gövde (MobileNetV2 / DenseNet-121 / ResNet-50) → GAP öznitelikleri → lojistik regresyon/SVM; değerlendirme tekrarlı stratified k-fold veya iç içe LOOCV (14 ve 29'un şablonu).
2. **İkinci kol**: klasik görüntü işleme öznitelikleri (dairesellik, rakam sayısı/konumu, akrep-yelkovan varlığı, boşluk dağılımı) + basit sınıflandırıcı (32, 18, 19'dan).
3. **Veri artırma**: ±10–15° döndürme, ±%15 zoom, ±%10 kaydırma, hafif shear, elastik, gürültü; yalnızca train fold'unda. Çevirme ve 90°/180° kapalı.
4. **Kırpma**: 29'daki Crop-Net mantığı; bizde veri az olduğu için önce elle/yarı otomatik (Hough daire) kırpma.
5. **Uyarı**: 25'teki %98.8 gibi sonuçlar train/val ayrımı belirsiz olduğu için güvenilir değil; 15 sabit tek ayırım kullanıyor. Raporda bunlar "iyimser olabilir" diye anılmalı.

## 6. Eksik kalan (aranması gereken) görüntü tabanlı çalışmalar

- Çocuk çizimleri / el yazısı **görüntülerinden** CNN ile sınıflandırma (disgrafi, DEHB, otizm).
- Rey figürü derin öğrenme puanlama (Langer vd.; 31'deki derlemenin kaynakları).
- Küçük veri ile tıbbi görüntü transfer öğrenme karşılaştırmaları (n<100).
