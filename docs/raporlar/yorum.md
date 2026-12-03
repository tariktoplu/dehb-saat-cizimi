### Sonuçların yorumu

1. **Saatten öğrenen kollar ileri veri artırma, geometrik düzeltme ve Youden kalibrasyonuyla belirgin biçimde güçlendi.**
   - **İlk dönem (18.11.2026):** En iyi saat kolları F5 (DenseNet121, AUC 0,79), Y3 (tam sayfa, 0,78), F6 (EfficientNet-B0, 0,74) ve H4/H7 (0,73) iken ana kollar (H1/F1/Y2) ~0,63 düzeyindeydi ve sabit 0,5 eşiği nedeniyle özgüllük 0,00–0,48 aralığında kalıyordu.
   - **İkinci dönem (30.11–01.12.2026 iyileştirmeleri):**
     - Açık saat çemberleri için konveks zarf iç-maske düzeltmesi ve 8 yeni klinik geometrik öznitelik (`n_components == 0` oranı 22/49 → 0/49; ≥2 ibre tespiti 12/49 → 30/49) ile yalnız geometrik kol **H5** 0,572 → **0,635** AUC'ye çıktı.
     - **A4** (yerel grid bükülme + 2B gölge gradyanı + mikro cutout) ve **A5** (kontrollü stokastik çizim politikası) artırmaları, gruplu sızıntısız iç-CV ve iç-CV Youden $J$ eşiğiyle:
       - **E4** (`H9|F17|F18|F22` yumuşak oylama topluluğu): **AUC 0,909 ± 0,029** (%95 GA 0,85–0,99), **Dengeli Doğruluk 0,790 ± 0,070**, **MCC 0,587 ± 0,104**, Duyarlılık **0,92**, Özgüllük **0,66** (Wilson GA 0,40–0,89).
       - **F17** (`DenseNet121 + A4 + Youden`): **AUC 0,906 ± 0,036**, **BA 0,776**, **MCC 0,532**, Özgüllük **0,67**.
       - **F18** (`DenseNet121 + A5`): **AUC 0,866 ± 0,045**, **BA 0,767**, **MCC 0,509**.
       - **F22** (`DenseNet121 + geo + tex + A5`): **AUC 0,858 ± 0,027**, **BA 0,762**, **MCC 0,482**, Özgüllük **0,68**.
       - **F24** (parlaklık bilgisini tamamen silen Sauvola ikili `P2 + DenseNet121 + A5 + Shrinkage LDA`): **AUC 0,797 ± 0,044**, **BA 0,729**, **MCC 0,427**, Özgüllük **0,62**.
       - **H10** (el yapımı `P2 + A5 + RF + Youden`): **AUC 0,794 ± 0,056**, **BA 0,736**, **MCC 0,427**, Özgüllük **0,66**; **H9** (`A4`): **AUC 0,762 ± 0,045**, **BA 0,707**, **Özgüllük 0,72**.
2. **Kontrol modelleri ve kısayol durumu (Tablo 3).**
   - Saat çizimini hiç görmeyen sayfa istatistikleri kontrolü **K1** AUC **0,945**, saat kutusu maskelenmiş sayfa kontrolü **K2** AUC **0,740** almaktadır.
   - Yeni **E4** (0,909) ve **F17** (0,906) modelleri:
     - **K2**'nin üzerine çıkmıştır (`E4 − K2 = +0,110`, %95 GA `−0,02 – +0,26`; `F17 − K2 = +0,095`, GA `−0,04 – +0,25`), ancak %95 güven aralığı hâlâ sıfırı içermektedir.
     - **K1** ile fark istatistiksel olarak kapanmıştır (`E4 − K1 = −0,038`, GA `−0,13 – +0,05`; `F17 − K1 = −0,054`, GA `−0,15 – +0,04`), ancak K1'i kesin biçimde geçememektedir.
     - Önceden belirlenen kesin karar kuralına göre ("hem K1 hem K2'yi GA sıfırı dışlayacak şekilde geçme"), n = 49 (10 sağlam) örnekleminde kısayol riskinin tamamen dışlandığı iddia edilemez; bununla birlikte **F24** (parlaklık/renk tonunu sıfırlayan Sauvola ikili görüntü) ve **H10** (ikili geometrik/doku öznitelikleri) modellerinin **0,794–0,797 AUC** ve **0,73–0,74 Dengeli Doğruluk** elde etmesi, saat çiziminin kendi biçimsel örüntüsünde de gerçek bir ayırt edici sinyal bulunduğunu desteklemektedir.
3. **Danışmanın yöntemi saat çiziminde işe yaramadı.**
   - Y1a, danışman yönteminin birebir tekrarı: AUC 0,478. Danışmanın kullandığı `conf = 0,25` eşiğinde bütün görüntüleri "DEHB" olarak etiketliyor; doğruluk %79,6 görünse de özgüllük 0,00'dır.
   - Y1b, çevirme ve mosaic kapalı: AUC 0,480. Bu sonuç 49 görüntülük verinin nesne tespiti eğitimi için yetersiz olmasından kaynaklanmaktadır.
4. **Doğruluk yanıltıcı; dengeli doğruluk, MCC ve özgüllük iyileşti.**
   - İç-CV'de Youden $J$ eşiği seçimi sayesinde özgüllük ilk dönemdeki 0,00–0,48 bandından **0,62–0,72** bandına, MCC ise 0,12–0,35 bandından **0,43–0,59** bandına yükselmiştir.

5. **Sızıntı Denetimi, Hata Düzeltmeleri ve Kamera/Genel Veri Dayanıklılığı (01.12.2026 — 2. Dalga).**
   - **Tespit edilen hatalar ve düzeltmeler:**
     - `youden_threshold` içinde `roc_curve` dönüşünde ilk eşik olan `np.inf` ve aşırı uç eşikler seçildiğinde tüm tahminlerin tek sınıfa düşme riski vardı; sonlu eşikler ve `[0.15, 0.92]` güvenli kırpma ile düzeltildi.
     - Kırpılmış görüntü içindeki arka plan kağıt/JPEG dokusu kısayoluna ve kamera bozulmalarına karşı **P4** (bilateral + kağıt zemini beyazlatma + ikili + mesafe dönüşümü 3 kanal), `blur_lap_min: 8.0` bulanıklık reddi ve **A6** (kamera bulanıklığı + JPEG sıkıştırma + kontrast/çizim artırması) eklendi.
     - Klasik saat bulucu (**R1**) sayfa kenarına değen masa gölgelerini temizleyip çok ölçekli kapama ve dairesellik/halka skoru kullanacak şekilde güncellendi: 49 fotoğrafta **49/49 tespit**, ortalama **IoU 0,853**, IoU ≥ 0,70 başarı oranı **%93,9**.
   - **Dayanıklı kolların çapraz doğrulama ve tek-oturum sonuçları:**
     - **H13** (`P2 + A6 + RF`): **AUC 0,817 ± 0,029**, **BA 0,754 ± 0,032**, **MCC 0,454 ± 0,075**, Duyarlılık 0,81, Özgüllük 0,70 (`H13@roi=R1`: AUC 0,765, BA 0,702, MCC 0,359).
     - **F26** (`DenseNet121 + P1 + A6`): **AUC 0,815 ± 0,031**, BA 0,695, MCC 0,341 (`F26@roi=R1`: AUC 0,690).
     - **F25** (`DenseNet121 + P4 + A6`): **AUC 0,750 ± 0,050**, BA 0,693, MCC 0,317, Özgüllük 0,73 (`F25@roi=R1`: AUC 0,640); temiz R0'da `P1`'den düşük çıkması arka plan kısayolu bastırıldığında sinyalin saf biçime indiğini göstermektedir.
     - **E5** (`H13|F17|F25|F26`): **AUC 0,890 ± 0,045** (%95 GA 0,82–0,98), **BA 0,776 ± 0,047**, **MCC 0,561 ± 0,096**, Duyarlılık 0,91, Özgüllük 0,64.
     - **Tek-oturum (`20220103`: 39 DEHB + 5 sağlam) OOF AUC:** Oturum farkının olmadığı alt kümede `F17` **0,872 ± 0,058**, `E4` **0,855 ± 0,050**, `F24` (yalnız ikili görüntü) **0,841 ± 0,047**, `E5` **0,833 ± 0,084**, `F26` **0,777 ± 0,038** almıştır (temel kollar `F1` 0,465 ve `H1` 0,566).
   - **Kamera Pertürbasyon Stres Testi (`E4` vs `E5`, bkz. [stres_ve_sizinti_denetimi.md](file:///home/tarik/Projects/TasarımDersi-DEHB/docs/raporlar/stres_ve_sizinti_denetimi.md)):**
     - `jpeg_q25` altında `E4` ort. |Δp| = 0,155 (2/10 etiket dönmesi) iken `E5` **0,034 (0/10 dönme)** elde etmiştir.
     - `blur_s2` altında `E4` 0,044 → `E5` **0,028**; `dark_0.55x` altında 0,055 → **0,030**; `bright_1.35x` altında 0,041 → **0,022**; `E5` beş pertürbasyonun hiçbirinde (0/10) etiket dönmesi yaşamamış ve 49/49 tam sayfa fotoğrafta uçtan uca `status == "ok"` vermiştir. Bu kararlılık nedeniyle `models/final` altında **E5** dağıtım paketi seçilmiştir (CPU çıkarım ort. **731,5 ms**).

6. **Aşırı Öğrenme (Overfitting) Engelleme ve 6'lı Denetim Protokolü (03.12.2026 — 3. Dalga, bkz. [overfit_denetimi.md](file:///home/tarik/Projects/TasarımDersi-DEHB/docs/raporlar/overfit_denetimi.md)).**
   - **Düşük kapasiteli aşırı öğrenme karşıtı kollar (`H14`, `F28–F30`, `E6`):**
     - **H14** (`P2 + A6 + rf_reg`, `max_depth∈{2,3}`, `min_samples_leaf∈{3,5}`, `max_samples=0.7`): **AUC 0,801 ± 0,037**, **BA 0,743**, **MCC 0,460** (sınırsız `H13`'ün `0,454` MCC'sini daha düşük kapasiteyle geçti).
     - **F29** (`DenseNet121 + P1 + A6 + nc_cosine`, 0 hiperparametre): **AUC 0,797 ± 0,020**, **BA 0,708**, **MCC 0,340**, Özgüllük **0,76** (en düşük varyanslı derin kol).
     - **F28** (`DenseNet121 + P1 + A6 + pca_lr`, `k ≤ 12`): **AUC 0,770 ± 0,025**, **BA 0,688**, **MCC 0,316**, Özgüllük **0,67**; **F30** (`P4 + pca_lr`): AUC 0,638 ± 0,054; **E6** (`H14|F28|F29|F30`): AUC **0,795 ± 0,024** (`E6` `< 0,87` olduğu için `models/final` altında **`E5`** korunmuştur).
   - **Train vs Test (OOF) genelleme açığı ve kalibrasyon:** İlk dönem ana kolları `H1` (`0,995` vs `0,653`, açık **`+0,342`**) ve `F1` (`1,000` vs `0,665`, açık **`+0,335`**) ağır aşırı öğrenme gösterirken, en küçük Train–OOF açığı **`F28` (`+0,097`, Train `0,880` → OOF `0,783`)**, **`F17` (`+0,099`, Train `1,000` → OOF `0,901`, Brier `0,109`, ECE `0,087`)** ve **`F29` (`+0,102`, Train `0,910` → OOF `0,808`)** kollarında görüldü (`E4` Brier `0,102`, ECE `0,077`; `E5` Brier `0,116`, ECE `0,130`).
   - **LPOCV, Taze Tohumlar ve Seçim İyimserliği (`Winner's Curse`):**
     - **LPOCV** (test çifti ve tüm artırılmış kopyaları eğitim dışı): `F17` **0,910** (91/100), `H13` **0,875** (35/40), `F26` **0,840** (84/100), `F29` tüm 390 çiftte **0,813** (317/390), `H14` **0,775** (31/40), `F28` **0,770** (77/100).
     - **3 görünmemiş taze tohumlu CV (`777, 1337, 2027`, 30 dış fold):** `F17` **0,885 ± 0,042**, **`E5` 0,873 ± 0,031**, `E4` **0,862 ± 0,044**, `F26` **0,798 ± 0,028**, `H13` **0,797 ± 0,024**, `F29` **0,784 ± 0,013**, `E6` **0,780 ± 0,024** — sonuçlar `splits_v1` tohumuna özgü değildir.
     - **Çift-İç-İçe Otomatik Seçici:** Aday seçimi kat içinde otomatik yapıldığında OOF AUC `0,788 ± 0,092` olurken en iyi tekil kol `F17` `0,901` olup **`+0,113`** düzeyinde model seçim iyimserliği (`Winner's Curse`) saptanmıştır.
   - **Oturumlar Arası (`20220103 ↔ 20220309`), Yakın-Kopya ve Permütasyon Denetimi:**
     - `K1` kontrolü Yön A'da `4/5` alırken Yön B'de (DEHB'lerle aynı gün çekilen sağlamlar üzerinde) **`0/5 (%0)`** özgüllüğe çökmüş; `F17`, `H13` ve `F24` Yön A'da `0/5` verirken düşük kapasiteli **`F28` (`5/5` / `1/5`)**, **`F29` (`4/5` / `2/5`)** ve **`F30` (`4/5` / `3/5`)** oturum kaymasına en dayanıklı sonuçları üretmiştir.
     - **Yakın-kopya denetimi:** `1176` çiftin hiçbirinde gerçek çizim kopyası bulunmamıştır (`max cosine = 0,967 < 0,97`; `dHash <= 6` olan 7 çift farklı dakikalar/çizimler arası `0,846–0,900` kosinüs benzerliğindedir); aynı gün `<60 sn` arayla çekilen 35 çiftte ortalama kosinüs hafifçe daha yüksektir (`0,863` vs `0,843`, `p=0,0393`).
     - **Tam boru hattı etiket permütasyon testi (`n_perm=100`, `H14` `30`):** Tüm adımlardan önce `y` karıştırıldığında sıfır hipotezi AUC ortalaması tüm kollarda `0,471–0,501` aralığındadır (`F28` `0,488, p=0,0198`; `F29` `0,501, p=0,0198`; `F17` `0,491, p=0,0099`; `H14` `0,471, p=0,0323`; `F30` `0,486, p=0,0792`), boru hattında **veri sızıntısı yoktur**.

7. **F1 Skorları, Karışıklık Matrisleri ve Anti-Overfit F1 İyileştirme Denemeleri (03.12.2026 — 4. Dalga, bkz. [f1_ve_karisiklik_matrisi.md](file:///home/tarik/Projects/TasarımDersi-DEHB/docs/raporlar/f1_ve_karisiklik_matrisi.md)).**
   - **Mevcut en güçlü F1 ve karışıklık matrisleri:** Çoğunluk sınıfı `K0` herkese DEHB diyerek `F1 (DEHB) = 0,886` ancak **`F1-Makro = 0,443`** (`TN=0, FP=10, FN=0, TP=39`) alırken:
     - **E4 (`H9|F17|F18|F22`):** `F1 (DEHB) = 0,917`, **`F1-Makro = 0,790`**, `MCC = 0,587`, Ort. CM `6,6 / 3,4 / 3,1 / 35,9`, 49-Görüntü CM **`TN=7, FP=3, FN=2, TP=37`** (`0,937 / 0,837`).
     - **E5 (`H13|F17|F25|F26`, aktif `models/final`):** `F1 (DEHB) = 0,910`, **`F1-Makro = 0,779`**, `MCC = 0,561`, Ort. CM `6,4 / 3,6 / 3,4 / 35,6`, 49-Görüntü CM **`TN=6, FP=4, FN=4, TP=35`** (`0,897 / 0,749`).
     - **F17 (en iyi tekil kol):** `F1 (DEHB) = 0,897`, **`F1-Makro = 0,763`**, 49-Görüntü CM **`TN=7, FP=3, FN=3, TP=36`** (`0,923 / 0,812`).
   - **Yeni anti-overfit F1 kolları (`H15, F31–F33, E7` — `bag_lr` + `nc_cosine` + büzüştürülmüş iç-CV `f1macro` eşiği):**
     - `F33` (0 hiperparametre `nc_cosine + A4 + f1macro`): `AUC = 0,804`, `F1 (DEHB) = 0,894`, en düşük kalibrasyon hatası (`ECE = 0,063`), düşük genelleme açığı (`+0,142`) ve sıfır sızıntı (`null = 0,488, p = 0,0196`).
     - `E7` (`H15|F31|F32|F33`): düşük kapasiteli `E6`'daki `F1 (DEHB) = 0,791` değerini **`0,900`**'e (49-görüntüde `0,907`) yükseltti; ancak `f1macro` eşiği `n = 10` azınlıkta özgüllüğü `0,23–0,41`'e çektiği için **`F1-Makro = 0,623`** (`E4` `0,790` ve `E5` `0,779`'un altında) kaldı. Bu nedenle üretim paketi `models/final` altında **`E5`** olarak korundu.

**Sonuç:** Geliştirilen `A4`/`A5`/`A6` veri artırmaları, `P4` zemin beyazlatma, `R1` saat bulucu iyileştirmesi, düşük kapasiteli `rf_reg`/`pca_lr`/`nc_cosine`/`bag_lr` modelleri, açık kontur geometrik düzeltmesi, sızıntısız gruplu iç-CV ve Youden eşik kalibrasyonu hem küçük örneklem ayrımını hem de kamera/JPEG ve aşırı öğrenme dayanıklılığını belirgin biçimde güçlendirmiştir (`E4` AUC 0,909, `F1-Makro` 0,790; `E5` AUC 0,890, `F1-Makro` 0,779, taze tohumlarda AUC 0,873, tüm kamera bozulmalarında 0/10 etiket dönmesi). Ancak n = 49 (yalnız 10 sağlam) ve oturum/çekim koşulları karışıklığı ile `+0,113` seçim iyimserliği nedeniyle sistem bir **tanı aracı değil, uzman değerlendirmesini destekleyen karar destek aracı** olarak konumlandırılmalı ve klinik kullanım öncesi aynı çekim koşullarında toplanmış daha geniş bağımsız veriyle doğrulanmalıdır.
