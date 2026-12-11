| Test dosyası | Doğrulanan davranış | Geçen | Kalan |
|---|---|---|---|
| test_config.py | Deney kataloğu: her deneyin kaynağı var, kimlikler tam, çevirme yalnız Y1a'da | 6 | 0 |
| test_data.py | EXIF yönü, manifest sütunları ve etiketleri, değişen/eklenen dosyanın yakalanması | 3 | 0 |
| test_audit.py | Fotoğraf istatistiklerinin doğruluğu | 2 | 0 |
| test_splits.py | Her görüntü tekrar başına bir kez test edilir; her katta 2 sağlam; deterministik; grup bütünlüğü | 7 | 0 |
| test_roi.py | Kör dışa aktarımda etiket sızmaz; kare kırpma; IoU; dağınık sayfada saat bulma; boş sayfada 'bulunamadı' | 13 | 0 |
| test_preprocess.py | P0–P3 boyutları; aydınlatma eğiminin giderilmesi; parlaklığa duyarsız ikili görüntü; geçersiz girdiler | 13 | 0 |
| test_metrics.py | Çoğunluk sınıfı referansı (doğruluk 39/49, MCC 0); sklearn ile tutarlılık; Wilson; bootstrap; permütasyon | 7 | 0 |
| test_evaluate.py | Koşucu sözleşmesi; test etiketleri kola verilmez; 'analiz edilemedi' sayılır | 3 | 0 |
| test_features_handcrafted.py | Kusursuz saat geometrisi; eksik rakamda açısal boşluk; akrep-yelkovan açısı; NaN güvenliği | 8 | 0 |
| test_models_classic.py | Ölçekleyici yalnız eğitimden öğrenir; iç CV tohumlu; SMOTE hattı | 28 | 0 |
| test_augment.py | Çevirme/büyük döndürme yok; saat çerçevede kalır; tohumlu; artırılmış kopyalar yalnız eğitimden | 16 | 0 |
| test_features_deep.py | Gövde öznitelik boyutları; deterministik; önbellek anahtarı | 4 | 0 |
| test_yolo_arms.py | Kutu → görüntü skoru kuralı; veri seti yapısı; çevirme yalnız Y1a'da; Ultralytics anahtarları; GPU bellek düşüşü | 6 | 0 |
| test_models_finetune.py | Gövde donuk; ikinci aşamada yalnız son bloklar açılır; focal=BCE (γ=0); duman testi | 6 | 0 |
| test_ablation.py | Saat maskeleme; topluluk ortak tekrarlar; karşılaştırma antisimetrik | 4 | 0 |
| test_explain.py | Grad-CAM boyut/aralık/determinizm; kutu içi enerji; öznitelik önemi | 3 | 0 |
| test_predict.py | Boş/siyah girdide 'analiz edilemedi'; olasılık [0,1]; bantlar; uyarı metni; dedektör yedeği | 6 | 0 |
| test_api.py | FastAPI uç noktaları (/health, /model-info, /analyze), Mobil PWA (/mobile, manifest, sw.js) ve kalite reddi | 7 | 0 |

Toplam: **142 test geçti, 0 başarısız** (`uv run pytest`; ağ/GPU gerektiren `slow` testleri hariç). Ham çıktı: 142 passed, 6 deselected, 6 warnings in 151.69s (0:02:31).
