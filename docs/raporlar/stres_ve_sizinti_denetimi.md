# Stres, Kamera Dayanıklılığı ve Sızıntı Denetimi Raporu

> [!NOTE]
> Bu sistem tanı koymaz; uzman (çocuk psikiyatrisi / nöropsikoloji) değerlendirmesini destekleyen karar destek aracıdır. Aktif `models/final` paketi: **E5**.

## 1. Kamera Pertürbasyon Dayanıklılığı (`E4` vs `E5`, 10 dengeli görüntü, `R0` kutusu)

| Pertürbasyon | `E4` ort. \|Δp\| | `E4` maks. \|Δp\| | `E4` etiket dönmesi | `E5` ort. \|Δp\| | `E5` maks. \|Δp\| | `E5` etiket dönmesi |
|---|---|---|---|---|---|---|
| `dark_0.55x` | 0.055 | 0.176 | 0/10 | 0.030 | 0.076 | 0/10 |
| `bright_1.35x` | 0.041 | 0.124 | 0/10 | 0.022 | 0.068 | 0/10 |
| `blur_s2` | 0.044 | 0.120 | 0/10 | 0.028 | 0.056 | 0/10 |
| `rot_8deg` | 0.056 | 0.252 | 0/10 | 0.063 | 0.288 | 0/10 |
| `jpeg_q25` | 0.155 | 0.652 | 2/10 | 0.034 | 0.179 | 0/10 |

## 2. Uçtan Uca Tam Sayfa ve Kalite Reddi Doğrulaması (`models/final`, `detector=classic`)

- 49 tam sayfa fotoğrafta (`user_box=None`): **49/49** `status == "ok"`
- Aşırı bulanık girdi (`GaussianBlur sigma=18`): `status=analiz_edilemedi`, `reason=bos`
- Boş beyaz sayfa (`255`): `status=analiz_edilemedi`, `reason=saat_bulunamadi`
- Çok karanlık sayfa (`10`): `status=analiz_edilemedi`, `reason=cok_koyu`

## 3. Tek-Oturum (`20220103`: 39 DEHB + 5 sağlam) OOF ROC-AUC Duyarlılık Analizi

| Kol | Koşu | Tekrar | Tek-oturum OOF AUC (ort ± SS) |
|---|---|---|---|
| `K1` | `20261117_K1_splits_v1` | 10 | 0.931 ± 0.035 |
| `H1` | `20261130_H1_splits_v1` | 10 | 0.566 ± 0.060 |
| `H9` | `20261130_H9_splits_v1` | 10 | 0.672 ± 0.051 |
| `H13` | `20261201_H13_splits_v1` | 10 | 0.662 ± 0.043 |
| `F1` | `20261117_F1_splits_v1` | 10 | 0.465 ± 0.090 |
| `F17` | `20261130_F17_splits_v1` | 10 | 0.872 ± 0.058 |
| `F24` | `20261130_F24_splits_v1` | 10 | 0.841 ± 0.047 |
| `F25` | `20261201_F25_splits_v1` | 10 | 0.724 ± 0.090 |
| `F26` | `20261201_F26_splits_v1` | 10 | 0.777 ± 0.038 |
| `E4` | `20261201_E4_splits_v1` | 10 | 0.855 ± 0.050 |
| `E5` | `20261201_E5_splits_v1` | 10 | 0.833 ± 0.084 |

## 4. Otomatik Saat Bulucu (`R1`) ve Uçtan Uca `@roi=R1` Sonuçları

- `R1` kutu değerlendirmesi (`20261201_roi_R1`): bulunan **49/49**, ortalama IoU **0.853**, IoU≥0.70 başarı oranı **%93.9**.

| Kol (`@roi=R1`) | AUC (ort ± SS) | Dengeli Doğruluk | MCC | Duyarlılık | Özgüllük |
|---|---|---|---|---|---|
| `H1@roi=R1` | 0.567 ± 0.089 | 0.523 | 0.048 | 0.805 | 0.240 |
| `F1@roi=R1` | 0.776 ± 0.030 | 0.701 | 0.501 | 0.962 | 0.440 |
| `H13@roi=R1` | 0.765 ± 0.054 | 0.702 | 0.359 | 0.774 | 0.630 |
| `F25@roi=R1` | 0.640 ± 0.035 | 0.611 | 0.182 | 0.603 | 0.620 |
| `F26@roi=R1` | 0.690 ± 0.030 | 0.647 | 0.247 | 0.685 | 0.610 |
