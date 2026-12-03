# Aşırı Öğrenme (Overfitting) ve Sızıntı Denetimi Raporu

> [!NOTE]
> Tarih: 03.12.2026 | Toplam denetim süresi: **5620.8 sn**. Bu sistem tanı koymaz; yalnızca uzman değerlendirmesini destekleyen karar destek aracıdır.

## 1. Genelleme Açığı (`Train AUC − OOF AUC`) ve Kalibrasyon (`Brier`, `ECE`)

> `Train AUC`, her dış fold'da seçilen nihai boru hattının yalnızca **orijinal (artırılmamış)** eğitim görüntüleri üzerindeki başarısıdır (RF kolları `H13`/`H14` ilk 3 tekrar = 15 dış fold; diğer kollar ilk 5 tekrar = 25 dış fold). `Brier` ve `ECE (5 dilim)` tüm 10 tekrarın `predictions.csv` dosyalarından hesaplanmıştır.

| Kol | Train AUC (ort.) | OOF AUC (3/5 tek.) | Açık (`Train − OOF`) | OOF AUC (10 tek.) | Brier | ECE (5 dilim) |
|---|---|---|---|---|---|---|
| `H1` | 0.995 | 0.653 | +0.342 | 0.643 | 0.184 | 0.170 |
| `H13` | 0.998 | 0.804 | +0.194 | 0.817 | 0.165 | 0.205 |
| `H14` | 0.996 | 0.795 | +0.201 | 0.801 | 0.173 | 0.223 |
| `F1` | 1.000 | 0.665 | +0.335 | 0.626 | 0.192 | 0.152 |
| `F17` | 1.000 | 0.901 | +0.099 | 0.906 | 0.109 | 0.087 |
| `F25` | 1.000 | 0.738 | +0.262 | 0.750 | 0.203 | 0.187 |
| `F26` | 1.000 | 0.796 | +0.204 | 0.815 | 0.155 | 0.154 |
| `F28` | 0.880 | 0.783 | +0.097 | 0.770 | 0.173 | 0.161 |
| `F29` | 0.910 | 0.808 | +0.102 | 0.797 | 0.171 | 0.163 |
| `F30` | 0.830 | 0.617 | +0.212 | 0.638 | 0.260 | 0.282 |
| `E4` (topluluk) | — | — | — | 0.909 | 0.102 | 0.077 |
| `E5` (topluluk) | — | — | — | 0.890 | 0.116 | 0.130 |
| `E6` (topluluk) | — | — | — | 0.795 | 0.170 | 0.188 |

## 2. Leave-Pair-Out Cross-Validation (LPOCV)

> Her çift değerlendirmesinde test edilen `(DEHB, sağlam)` ikilisi ve tüm artırılmış kopyaları eğitimden tamamen çıkarılır (`F29` için tüm `39×10 = 390` çift; doğrusal kollar için sağlam başına 10 eşleştirme = `100` çift; RF kolları `H13`/`H14` için sağlam başına 4 eşleştirme = `40` çift).

| Kol | Çift Sayısı | LPOCV AUC | Doğru Sıralanan Çift |
|---|---|---|---|
| `H13` | 40 | 0.875 | 35/40 |
| `H14` | 40 | 0.775 | 31/40 |
| `F17` | 100 | 0.910 | 91/100 |
| `F26` | 100 | 0.840 | 84/100 |
| `F28` | 100 | 0.770 | 77/100 |
| `F29` | 390 | 0.813 | 317/390 |
| `F30` | 100 | 0.590 | 59/100 |

## 3. Oturumlar Arası (Cross-Session) Sıfır-Zaman-Örtüşmeli Genelleme Testi

> - **Yön A (`20220103 → 20220309`):** Yalnız `03.01.2022` oturumu (`39 DEHB + 5 sağlam`) ile eğitilip 2 ay sonraki `09.03.2022` oturumundaki `5` sağlam görüntüde test edilir.
> - **Yön B (`DEHB + 20220309 → 20220103 sağlam`):** `39 DEHB` + `5 09.03.2022 sağlam` ile eğitilip DEHB'lerle **aynı gün çekilen** `5 03.01.2022 sağlam` üzerinde test edilir (oturum kısayolu ezberleyen modeller burada çöker).

| Kol | Yön A Özgüllük (`20220309`) | Yön A ort. `p(DEHB)` | Yön B Özgüllük (`20220103`) | Yön B ort. `p(DEHB)` |
|---|---|---|---|---|
| `K1` | 4/5 (%80) | 0.178 | 0/5 (%0) | 0.560 |
| `H13` | 0/5 (%0) | 0.645 | 0/5 (%0) | 0.708 |
| `H14` | 1/5 (%20) | 0.566 | 1/5 (%20) | 0.627 |
| `F17` | 0/5 (%0) | 0.744 | 2/5 (%40) | 0.643 |
| `F24` | 0/5 (%0) | 0.992 | 1/5 (%20) | 0.758 |
| `F25` | 2/5 (%40) | 0.572 | 2/5 (%40) | 0.587 |
| `F26` | 2/5 (%40) | 0.718 | 1/5 (%20) | 0.764 |
| `F28` | 5/5 (%100) | 0.224 | 1/5 (%20) | 0.685 |
| `F29` | 4/5 (%80) | 0.370 | 2/5 (%40) | 0.654 |
| `F30` | 4/5 (%80) | 0.399 | 3/5 (%60) | 0.499 |

## 4. Görünmemiş Taze Tohumlu CV (`seed=777, 1337, 2027`) ve Çift-İç-İçe Seçim Yanlılığı

### 4a. 3 Taze Tohum (her biri 2 tekrar, toplam 6 tekrar = 30 dış fold) üzerinde AUC

| Kol / Topluluk | Taze Tohum AUC (ort ± SS) |
|---|---|
| `H13` | 0.797 ± 0.024 |
| `H14` | 0.772 ± 0.023 |
| `F17` | 0.885 ± 0.042 |
| `F26` | 0.798 ± 0.028 |
| `F28` | 0.750 ± 0.016 |
| `F29` | 0.784 ± 0.013 |
| `F30` | 0.633 ± 0.054 |
| `E4` (`H9|F17|F18|F22`) | 0.862 ± 0.044 |
| `E5` (`H13|F17|F25|F26`) | 0.873 ± 0.031 |
| `E6` (`H14|F28|F29|F30`) | 0.780 ± 0.024 |

### 4b. Çift-İç-İçe Otomatik Seçici (`Double-Nested Selector`, `splits_v1` tekrar 0–2 = 15 dış fold)

- Aday havuzu: `H13, H14, F17, F25, F26, F28, F29, F30`
- En yüksek tekil kol AUC (tekrar 0–2 ort.): **`F17` = 0.901**
- Çift-iç-içe otomatik seçici AUC (dokunulmamış dış test): **0.788 ± 0.092**
- **Seçim İyimserliği (`Winner's Curse = max(tekil) − DoubleNested`):** **+0.113**
- Kat başına seçilme dağılımı: `H13`: 2/15, `F17`: 8/15, `F26`: 1/15, `F28`: 3/15, `F30`: 1/15

## 5. Yakın-Kopya ve Ardışık Çekim (Aynı Çocuk / Çizim Kopyası) Denetimi

- Toplam görüntü çifti: **1176** (`49×48/2`).
- `dHash <= 6` bit mesafeli çift sayısı: **7**; DenseNet121 `cosine > 0.95` çift sayısı: **13**.
- Aynı gün zaman kümelemesi: `<60 sn` çiftler (`n=35`) ort. cos=0.863 vs `>=60 sn` (`n=921`) ort. cos=0.843 (Mann-Whitney U tek yönlü p=0.0393).

| Çift A | Çift B | Sınıflar | Oturumlar | dHash (bit/64) | DenseNet121 Kosinüs | Zaman Farkı (sn) |
|---|---|---|---|---|---|---|
| `IMG_20220103_110905` | `IMG_20220103_111211` | dehb/dehb | 20220103/20220103 | 15 | 0.967 | 186 |
| `IMG_20220103_110153` | `IMG_20220103_110611` | dehb/dehb | 20220103/20220103 | 15 | 0.963 | 258 |
| `IMG_20220103_102604` | `IMG_20220103_110153` | dehb/dehb | 20220103/20220103 | 16 | 0.960 | 2149 |
| `IMG_20220103_102841` | `IMG_20220309_173055` | dehb/saglam | 20220103/20220309 | 17 | 0.957 | farklı gün |
| `IMG_20220103_102841` | `IMG_20220309_173032` | dehb/saglam | 20220103/20220309 | 12 | 0.957 | farklı gün |

## 6. Tam Boru Hattı Etiket Permütasyon Testi (`splits_v1` tekrar 0)

> Her permütasyonda etiketler **artırma, iç-CV hiperparametre seçimi ve Youden eşiği adımlarının TAMAMINDAN ÖNCE** karıştırılır. Sızıntısız boru hattında sıfır hipotezi ortalaması ≈ `0.50` beklenir.

| Kol | Permütasyon (`n`) | Gözlenen Tekrar-0 AUC | Sıfır Hipotezi (`null` ort ± SS) | Ampirik `p` değeri | Yorum |
|---|---|---|---|---|---|
| `F28` | 100 | 0.779 | 0.488 ± 0.125 | 0.0198 | Sızıntı yok (`null≈0.50`) |
| `F29` | 100 | 0.810 | 0.501 ± 0.120 | 0.0198 | Sızıntı yok (`null≈0.50`) |
| `F30` | 100 | 0.654 | 0.486 ± 0.121 | 0.0792 | Sızıntı yok (`null≈0.50`) |
| `F17` | 100 | 0.928 | 0.491 ± 0.117 | 0.0099 | Sızıntı yok (`null≈0.50`) |
| `H14` | 30 | 0.841 | 0.471 ± 0.103 | 0.0323 | Sızıntı yok (`null≈0.50`) |
