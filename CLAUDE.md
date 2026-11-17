# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Proje durumu

BSM 401 Bilgisayar Mühendisliği Tasarımı dersi projesi: **Saat Çizimlerinin Görüntü İşleme ile Analizi** (Clock Drawing Test, CDT; DEHB bağlamı). Öğrenci: Tarık Toplu. Danışman: M. Fatih Adak (Sakarya Üni. Bilgisayar Müh.).

Görev: çocukların saat çizimi fotoğraflarından **DEHB / sağlam ikili sınıflandırması**. Model yalnızca saate bakmalı; sayfalarda alakasız yazı ve hesaplamalar var.

**Veri (`dataset/`, değiştirilmez):** 49 telefon fotoğrafı, hepsi 3120×4160 JPEG. `dataset/dehb` 39, `dataset/saglam` 10. Kişi kimliği, yaş, cinsiyet yok (varsayım: görüntü başına bir çocuk). DEHB'lerin hepsi 03.01.2022 oturumunda; sağlamların 5'i 03.01.2022, 5'i 09.03.2022 → **sınıf ile çekim oturumu/parlaklık karışık**, kısayol denetimi zorunlu.

**Durum:** Literatür ve yöntem seçimi bitti. Kod henüz yok; uygulama aşağıdaki planla başlıyor.

## Kaynak belgeler (kod yazmadan önce oku)

1. `docs/literatur/yontem_kararlari.md` — **karar kaydı (spec)**. Ön işleme (P0–P3), artırma (A0–A3), saat bölgesi (R0–R2), model kolları (K, H, F, T, Y, E), doğrulama, metrikler, kazanan seçme kuralı ve kaynak anahtarı burada.
2. `docs/superpowers/plans/2026-11-17-dehb-saat-siniflandirma.md` — **uygulama planı** (16 görev, durum tablosu, günlük). Eski plan `2026-10-29-...` geçersizdir.
3. `configs/experiments.yaml` (Görev 0'da oluşturulur) — her deneyin kimliği ve `kaynak` alanı.
4. Literatür: `docs/literatur/makale ozetleri.pdf`, `makale_matrisi.csv`, `makaleler/` (numaralı), `makaleler/v3/` (V.. kimlikli). Danışmanın çalışması: `makaleler/v3/V00_*.pdf` ve tezi `V00b_*.pdf`.

## Plan ve kararların güncellenmesi

- Bir görev bitince planın **Durum** tablosu, görevin onay kutuları ve **Günlük** bölümü aynı oturumda güncellenir.
- Bir karar değişirse sıra: önce `yontem_kararlari.md` (değişiklik günlüğüne tarihli satır) → `configs/experiments.yaml` → plan. Sonuçlara bakarak ana kollar veya topluluk üyeleri geriye dönük değiştirilmez.
- Danışmandan yeni bilgi gelirse (kişi kimliği, yaş, ek veri) spec Bölüm 13'teki ilgili soru kapatılır ve etkilenen görevler güncellenir.

## Teknik kararların özeti

Tek yöntem yoktur; kollar aynı bölmeler üzerinde karşılaştırılır.

- **Saat bölgesi:** R0 etikete kör elle kutu (varsayılan), R1 klasik bulucu (bağlı bileşen, yoğunluk < 0,6), R2 YOLO11s saat dedektörü.
- **Ön işleme:** P0 gri, P1 aydınlatma düzeltme + CLAHE (CNN varsayılanı), P2 Sauvola ikili (el yapımı varsayılanı), P3 gri + CLAHE + Canny üç kanal.
- **Artırma (yalnızca eğitim kısmında):** A0 yok, A1 ±10° / ölçek / kaydırma / shear, A2 + parlaklık, bulanıklık, gürültü, perspektif, A3 + çizgi kalınlığı, elastik. TTA ±2°. **Çevirme, 90/180° döndürme, mixup, GAN yasak** (tek istisna Y1a).
- **Kollar:** K kontroller (çoğunluk, kör istatistik modeli, oturum, maskeli sayfa, permütasyon); H el yapımı öznitelik + LR/SVM/RF; F donmuş ön eğitimli CNN (ResNet50, MobileNetV2, DenseNet121, EfficientNet-B0, GoogLeNet, ViT-B/16) + LR/SVM/RF; T ince ayar (MobileNetV2, GoogLeNet; wBCE/focal); Y danışmanın YOLO11 yöntemi (Y1a birebir tekrar, Y1b güvenli ayarlar, Y2 `yolo11s-cls`); E topluluk. **Ana kollar: H1, F1, Y2.**
- **Ön eğitimli ağırlıklar serbest** (ImageNet, COCO; danışman onayı). Harici veri seti eğitimde kullanılmaz.

## Değerlendirme kuralları (sızıntı önleme)

- **Sabit test kümesi yok.** Dış döngü tekrarlı tabakalı 5-kat × 10 tekrar (`manifests/splits_v1.csv`, tohum 42; her test fold'unda 2 sağlam). Manifest bir kez üretilir, değişmez; bütün kollar aynısını kullanır. Derin kollar (T, Y) ilk 3 tekrarda koşar.
- Hiperparametre seçimi iç tabakalı 4-katta; erken durdurma dış eğitim kısmından ayrılan %20 ile. Dış test görüntüleri hiçbir kararda kullanılmaz.
- Doldurma, ölçekleme, PCA, sınıf ağırlığı, eşik, artırma, SMOTE yalnızca fold'un eğitim kısmından öğrenilir. Test görüntüleri her zaman orijinal.
- Aynı çizimin kopyası bulunursa (algısal hash) gruplu bölmeye geçilir (`splits_v2`).
- **Birincil metrikler:** ROC-AUC, dengeli doğruluk, MCC. İkincil: duyarlılık, özgüllük, kesinlik, FPR, doğruluk (danışmanın tablosu), F1, PR-AUC, Brier. F1 birincil değildir (herkese DEHB diyen model F1 = 0,886). Referans: çoğunluk sınıfı doğruluk %79,6.
- Belirsizlik: tabakalı bootstrap %95 GA, özgüllük için Wilson; şanstan fark için permütasyon testi; kollar arası eşli bootstrap ΔAUC.
- Bir kol ancak K0, K1 (kör istatistik) ve K2 (saat maskeli sayfa) kontrollerini eşli bootstrap ile geçerse "saatten ayırt ediyor" denir.
- Sayılar yalnızca `runs/.../predictions.csv` dosyalarından üretilir; elle kopyalanmaz. "Analiz edilemedi" tahminleri sayılır, sessizce düşürülmez.

## Kısıtlar

- Sistem **tanı koymaz**. "Uzman değerlendirmesini destekleyen karar destek aracı" dili kullanılır; "klinik olarak başarılı / tanı koyar" yazılmaz. Geçersiz girdide skor yerine "analiz edilemedi".
- Ham veri harici API'ye veya barındırılan servise (Colab dahil) gönderilmez. Ajanlar veri görüntülerini `Read` ya da ekran görüntüsüyle açmaz; yalnızca yerel istatistik ve metin çıktılarıyla çalışır. Kutu çizimi gibi görsel işleri kullanıcı yapar.
- Ham dosyalar değişmez; çıktılar `runs/<YYYYMMDD>_<deney-id>_<split-id>/` altına. Sabitler ve ızgaralar `configs/*.yaml` içinde; varsayılan tohum 42.
- Ortam: `uv` ile Python 3.12 sanal ortamı (sistem Python'u 3.14). GPU GTX 1650 4 GB; batch 16 sığmazsa 8 ve sapma `config.snapshot.yaml`'a yazılır.
- Komşu alan (yetişkin demans, Parkinson) sonuçları DEHB beklentisi gibi sunulmaz; "doğrudan / komşu" etiketiyle ayrılır.
- BSM 401 projesi BSM 498 Bitirme Projesi'nden bağımsızdır.

## Teslim takvimi

Rapor son tarihleri (SABİS'teki tarihler geçersiz): 05.11.2026 (teslim edildi), **19.11.2026**, **10.12.2026**, her biri 23:50; sunumlar ertesi gün, oda 1161, **laptop ile katılım zorunlu**. Rapor şablonu ders duyurusunun ekinde; bu klasörde yok.
