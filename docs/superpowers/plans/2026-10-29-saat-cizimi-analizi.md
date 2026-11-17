# Saat Çizimlerinin Görüntü İşleme ile Analizi — Proje Planı

> **GEÇERSİZ (17.11.2026):** Bu planın yerini `2026-11-17-dehb-saat-siniflandirma.md` aldı. Görev 1–3 (literatür ve yöntem seçimi) tamamlandı; Görev 4–10 yeni planda veri gerçeklerine göre yeniden yazıldı (sabit test kümesi yok, harici veri yok, YOLO11 kolları eklendi). Bu dosya yalnızca geçmiş kayıt olarak duruyor.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Saat çizimi (CDT) görüntülerini analiz eden, literatüre dayalı yöntemlerle eğitilmiş ve uzman değerlendirmesini destekleyen çalışır bir prototip (Python + OpenCV + model + basit arayüz) teslim etmek.

**Architecture:** (1) Literatür taraması yöntem/model/optimizasyon/algoritma kataloğu üretir; (2) katalogdan seçilen aday hatlar tek bir değişmez split manifesti üzerinde karşılaştırılır; (3) kazanan hat, "tanı koymayan" bir arayüze sarılır. Düzen, daha önceki Teknofest projelerindeki (`../teknoDataset`, `../teknofest/mabi_paylasim`) config-güdümlü, sızıntıya duyarlı, nested-CV protokolünü izler.

**Tech Stack:** Python, OpenCV, NumPy/pandas, scikit-learn, PyTorch + timm (ConvNeXt/ResNet/EfficientNet), Optuna, LightGBM/XGBoost (el yapımı öznitelik kolu), Grad-CAM, Streamlit veya PyQt5 (arayüz — Görev 9'da seçilir), pytest.

**Spec:** `Tasarim_Proje_Tanitimi(1).pdf` (1. Ara Rapor) ve ders duyurusu (BSM 401; raporlar 05.11, 19.11, 10.12; sunumlar ertesi gün, oda 1161, laptop ile katılım zorunlu, rapor yüklenip katılınmazsa 50 puan üzerinden değerlendirme).

## Global Constraints

- Rapor son tarihleri (SABİS'teki tarihler geçersiz): **2. rapor 05.11.2026 23:50**, **3. rapor 19.11.2026 23:50**, **4. rapor 10.12.2026 23:50**; sunumlar 06.11 10:00–12:00, 20.11 14:00–16:00, 11.12 14:00–16:00.
- Sistem **tanı koymaz**; her arayüz ve rapor metninde "uzman değerlendirmesini destekleyen karar destek aracı" dili kullanılır. "Klinik olarak başarılı", "tanı koyar" gibi iddialar yasak.
- BSM 401 projesi BSM 498 Bitirme Projesi'nden bağımsızdır; bu proje o dersin hazırlığı olarak sunulmaz.
- Ham veri (görüntüler, kişi kimlikleri) hiçbir harici API'ye/barındırılan servise gönderilmez. Derin araştırma yalnızca literatür tarar.
- Ham veri dosyaları hiçbir zaman üzerine yazılmaz; çıktılar `runs/<tarih>_<config>_<split-id>/` altına gider.
- Varsayılan tohum `random_state=42`; ek tohumlar kayıt altına alınır.
- Sabitler, yollar, arama uzayları kod içinde değil `configs/*.yaml` içinde durur.
- Değerler kaydedilmiş tahminlerden üretilir; rapora elle kopyalanmaz.
- Deney karşılaştırmaları aynı manifest, aynı ön işleme kapsamı, aynı eşik seçim protokolüyle yapılır.

## Review Focus

Spec'in ima ettiği ama görevlerin testlerinin doğal olarak yakalamayacağı, en olası beş risk (her biri ilgili görevde bir testle sabitlenir):

1. **Kişi-düzeyi sızıntı:** Aynı kişinin birden çok çizimi farklı split'lere düşerse sonuç şişer. Beklenen: split anahtarı kişi/denek kimliği; kimlik yoksa dosya adından türetilir ya da riski rapora yazılır. (Görev 4)
2. **Kısayol öğrenme (artefakt):** Tarayıcı/kağıt/kalem/okul farkı sınıfla örtüşürse model çizimi değil artefaktı öğrenir. Beklenen: grup başına arka plan/çözünürlük/parlaklık istatistiği denetimi ve normalize edilmiş girdi. (Görev 4, 6)
3. **Yaş karıştırıcısı:** Çocuklarda CDT performansı yaşla güçlü değişir; yaş dağılımı gruplar arasında farklıysa model yaşı öğrenir. Beklenen: yaş metadatası varsa grup başına dağılım raporu ve yaşa göre tabakalı değerlendirme. (Görev 4, 8)
4. **Küçük veri / yüksek varyans:** Birkaç yüz görüntüde tek bir train/test ayrımı yanıltıcıdır. Beklenen: fold dağılımı (ortalama ± SD) ve güven aralığı raporlanır; test seti yalnızca bir kez açılır. (Görev 4, 8)
5. **Geçersiz çizim girdileri (boş, döndürülmüş, kırpık, çok koyu/açık, renkli, çoklu sayfa):** Beklenen: arayüz/hat sessizce skor üretmek yerine "analiz edilemedi" döndürür. (Görev 5, 9)

---

## Dosya Yapısı

```
TasarımDersi-DEHB/
├── docs/
│   ├── literatur/
│   │   ├── derin-arastirma-prompt.md        # hazır
│   │   ├── ciktilar/                        # derin araştırma çıktıları (A–H bölümleri)
│   │   └── makale_matrisi.csv               # çıktıdan türetilir
│   ├── superpowers/plans/                   # bu dosya
│   └── raporlar/rapor2.md, rapor3.md, rapor4.md
├── configs/
│   ├── data.yaml        # veri yolları, etiket sütunu, kimlik sütunu, split oranları
│   ├── preprocess.yaml
│   ├── baseline_cv.yaml # el yapımı öznitelik kolu
│   └── dl_*.yaml        # CNN kolları
├── src/cdt/
│   ├── data.py          # yükleme, doğrulama, kimlik/etiket sözleşmesi
│   ├── splits.py        # değişmez manifest üretimi
│   ├── preprocess.py    # OpenCV ön işleme
│   ├── components.py    # kontur / rakam / ibre bölütleme ve öznitelikler
│   ├── features.py      # el yapımı öznitelik vektörü
│   ├── models_classic.py, models_dl.py
│   ├── tune.py          # Optuna
│   ├── metrics.py, explain.py
│   └── cli.py           # audit / make-splits / train / evaluate / predict
├── app/                 # arayüz
├── tests/
├── manifests/           # split manifestleri (CSV)
├── runs/
└── pyproject.toml
```

Mevcut referanslar: `../teknofest/models/ConvNeXt/Tiny2_BCE_256/ConvNext_Tiny2_BCE_256.py` (ConvNeXt-Tiny + BCE başlangıç noktası), `../teknoDataset/src/pah_enrichment/{splits,metrics,config}.py` (manifest/metrik/config kalıbı), `../MedicalVision-AI` (PyQt5 arayüz + 5-fold ensemble + focal loss örneği).

---

## Zaman Çizelgesi (bugün 29.10.2026)

| Dönem | Görevler | Teslim |
|---|---|---|
| 29.10 – 04.11 | 1, 2, 3 (literatür + çıkarım + yöntem kataloğu) | **2. rapor 05.11**, sunum 06.11 |
| 06.11 – 18.11 | 4, 5, 6 (veri denetimi, split, ön işleme, baseline) | **3. rapor 19.11**, sunum 20.11 |
| 20.11 – 09.12 | 7, 8, 9, 10 (optimizasyon, değerlendirme, arayüz, rapor) | **4. rapor 10.12**, sunum 11.12 |

Veri seti henüz gelmedi; 4. görevden itibaren takvim veri geliş tarihine bağlıdır. Veri 06.11'den sonra gelirse Görev 4–6 kayar ve 3. rapor baseline yerine "denetim + hazır hat + literatür tabanlı deney tasarımı" içerir (Görev 6'daki sentetik duman testi hattı doğrular, sonuç olarak sunulmaz).

---

## Görev 1: Derin araştırmayı çalıştır

**Files:**
- Read: `docs/literatur/derin-arastirma-prompt.md`
- Create: `docs/literatur/ciktilar/ham_cikti.md`

**Interfaces:**
- Produces: A–H bölümleri, makale matrisi ve veri seti tablosu içeren tek markdown raporu.

- [ ] **Step 1:** Prompt'taki "PROMPT" kod bloğunu derin araştırmaya yapıştır; ek bağlam ekleme (veri satırı/kimlik yok).
- [ ] **Step 2:** Çıktıyı `ham_cikti.md` olarak kaydet.
- [ ] **Step 3: Doğrulama:** Makale matrisinden rastgele 10 kaynağın DOI'sini aç; başlık/yıl/sonuç eşleşiyor mu? Eşleşmeyen varsa o satırı "doğrulanamadı" işaretle. **Geçti ölçütü:** 10 örnekten en az 9'u doğru; değilse derin araştırmayı "doğrudan DEHB kaynakları" ve "CNN CDT skorlama" olarak iki ayrı koşuya bölüp tekrarla.
- [ ] **Step 4:** Doğrudan DEHB kanıtı yoksa raporun "boşluk" bölümüne bunu yaz (2. raporda dürüstçe belirtilecek).

## Görev 2: Çıktıyı yapılandır (bulgular, yöntemler, modeller, optimizasyon, algoritmalar)

**Files:**
- Create: `docs/literatur/makale_matrisi.csv`, `docs/literatur/ciktilar/{A_bulgular,B_yontemler_modeller,C_optimizasyon,D_algoritmalar,E_veri_setleri,F_degerlendirme}.md`
- Create: `src/cdt/lit_matrix.py` (isteğe bağlı küçük yardımcı)
- Test: `tests/test_lit_matrix.py`

**Interfaces:**
- Produces: `load_matrix(path: Path) -> pandas.DataFrame` (sütunlar prompt'taki matris sütunlarıyla aynı), `techniques_by_category(df) -> dict[str, list[str]]`.

- [ ] **Step 1: Test:** `test_load_matrix_has_required_columns` — örnek CSV'de `doi`, `katman`, `yontem_model`, `optimizasyon`, `metrikler`, `split_dogrulama` sütunları var ve `doi` boş olmayan satırlarda tekrar yok.
- [ ] **Step 2:** Testi çalıştır, düşmesini doğrula (`pytest tests/test_lit_matrix.py -v`).
- [ ] **Step 3:** `load_matrix` ve `techniques_by_category` yaz; kategori sözlüğü anahtarları: `"model"`, `"optimizasyon"`, `"artirma"`, `"kayip"`, `"on_isleme"`.
- [ ] **Step 4:** Testi geçir. Ham çıktıyı A–F dosyalarına böl; her dosyanın başına kaynak numaralarını koy.
- [ ] **Step 5: Çıkarım tablosu:** `docs/literatur/ciktilar/sentez.md` içinde dört ayrı tablo oluştur — (a) bulgular, (b) kullanılan modeller, (c) optimizasyon teknikleri, (d) algoritmalar/görüntü işleme — her satırda kaynak no, "doğrudan/komşu" etiketi ve **bu projede kullanılabilirlik** (evet/hayır/neden).

## Görev 3: Yöntem kataloğunu ve deney matrisini kilitle

**Files:**
- Create: `docs/literatur/yontem_secimi.md`, `configs/experiments.yaml`

**Interfaces:**
- Produces: `configs/experiments.yaml` — her deney için `id`, `girdi` (`ham_goruntu` | `bilesen` | `el_yapimi_oznitelik`), `model`, `artirma`, `kayip`, `kaynak_no`.

- [ ] **Step 1:** Sentezden en çok kanıt alan 3–5 aday hattı seç; her biri için "neden bu proje için" ve "veri küçükse risk" notu yaz.
- [ ] **Step 2:** Aşağıdaki iskeleti literatür bulgularına göre doldur/değiştir (iskelet tahmindir; kaynak numarası olmayan satır kalmasın):
  - `E0` el yapımı öznitelik + LightGBM/XGBoost/SVM (yorumlanabilir, küçük veride güçlü)
  - `E1` ConvNeXt-Tiny / ResNet transfer öğrenme (ham görüntü)
  - `E2` EfficientNet veya DenseNet transfer öğrenme
  - `E3` iki aşamalı hat: bileşen bölütleme → öznitelik → sınıflandırıcı
  - `E4` E0+E1 topluluğu
- [ ] **Step 3:** `configs/experiments.yaml`'ı yaz; bir YAML doğrulama testi ekle (`tests/test_experiments_config.py::test_every_experiment_has_source`).
- [ ] **Step 4: 2. rapor taslağını yaz** → `docs/raporlar/rapor2.md`: proje tanımı, literatür sentezi, seçilen yöntemler, split/değerlendirme planı, risk ve boşluklar, takvim. PDF'e çevirme formatı derste ek olarak verilen rapor şablonuna göre (**şablon bu çalışma alanında yok; kullanıcı sağlamalı**).
- [ ] **Step 5:** 05.11 23:50'den önce SABİS'e yükle; 06.11 sunumu için laptopta demo/slayt hazırla.

## Görev 4: Veri sözleşmesi, denetim ve değişmez split

**Files:**
- Create: `configs/data.yaml`, `src/cdt/data.py`, `src/cdt/splits.py`, `src/cdt/cli.py`
- Test: `tests/test_data_and_splits.py`

**Interfaces:**
- Produces:
  - `load_dataset(cfg: DataConfig) -> pandas.DataFrame` — sütunlar: `image_id`, `subject_id`, `path`, `label`, ve varsa `age`, `sex`, `site`.
  - `make_splits(df: DataFrame, cfg: SplitConfig) -> DataFrame` — `image_id`, `split` (`train`/`val`/`test`), `fold` sütunları; çıktı `manifests/<ad>_seed42.csv`.
- Konfigürasyon varsayılanı (veri boyutuna göre revize edilir): sabit **test %15** (tek seferlik), kalan %85 üzerinde **5-fold StratifiedGroupKFold** (her fold'da train/val), grup = `subject_id`.

- [ ] **Step 1: Testler (kod olarak):**
  - `test_no_subject_crosses_splits` — hiçbir `subject_id` birden fazla `split` değerinde görünmez.
  - `test_stratification_within_tolerance` — her fold'da sınıf oranı genel orandan ±5 puan fazla sapmaz.
  - `test_manifest_is_deterministic` — aynı tohum aynı CSV'yi üretir (hash eşit).
  - `test_label_never_in_features` — özellik matrisi sütunlarında `label`, `subject_id`, `image_id` yok.
- [ ] **Step 2:** Testleri çalıştır, düşmesini doğrula.
- [ ] **Step 3:** `data.py` ve `splits.py` yaz. Kural: split, **herhangi bir istatistik öğrenmeden önce** yapılır; manifest oluşturulduktan sonra değiştirilmez.
- [ ] **Step 4:** `cdt audit` komutu: görüntü sayısı, sınıf dağılımı, kişi sayısı, kişi başına görüntü, çözünürlük/format dağılımı, bozuk dosya listesi, **grup başına** ortalama parlaklık/çözünürlük (artefakt riski), yaş/cinsiyet dağılımı (varsa). Çıktı `runs/audit_<tarih>/audit.json`.
- [ ] **Step 5:** Testleri geçir; ham dosyaların SHA-256 listesini `manifests/raw_hashes.csv`'ye yaz (sonradan değişim tespiti).
- [ ] **Step 6:** Dengesiz sınıf varsa (ör. DEHB:kontrol ≠ 1:1) hangi metriğin birincil olduğunu `configs/data.yaml`'a yaz (öneri: F1 + MCC + PR-AUC, ikinci olarak duyarlılık/özgüllük; Teknofest projesindeki konvansiyon).

## Görev 5: Ön işleme ve bileşen çıkarımı (OpenCV)

**Files:**
- Create: `configs/preprocess.yaml`, `src/cdt/preprocess.py`, `src/cdt/components.py`, `src/cdt/features.py`
- Test: `tests/test_preprocess.py`, `tests/test_components.py`

**Interfaces:**
- Produces:
  - `preprocess(img: np.ndarray, cfg: PreprocessConfig) -> PreprocessResult` — alanlar: `binary: np.ndarray`, `normalized: np.ndarray` (sabit boyut), `valid: bool`, `reason: str | None`. `valid=False` boş/aşırı koyu/aşırı açık/çizim bulunamayan görüntülerde.
  - `extract_components(res: PreprocessResult) -> ClockComponents` — `contour`, `digit_boxes: list[Box]`, `hands: list[Line]`, `center: tuple[float, float]`.
  - `build_features(comp: ClockComponents) -> dict[str, float]` — ör. `circularity`, `center_offset`, `digit_count`, `digit_angle_std`, `digit_radius_std`, `hand_angle_diff`, `hand_length_ratio`, `symmetry_score` (tam liste Görev 2 sentezindeki D tablosundan gelir).

- [ ] **Step 1: Testler:** `test_blank_image_is_invalid`, `test_rotated_scan_is_deskewed` (sentetik daire + 12 işaret; bilinen açıyla döndür, düzeltme hatası < 3°), `test_perfect_clock_circularity_near_one`, `test_digit_count_on_synthetic_clock == 12`, `test_features_are_finite_or_nan_not_error` (eksik bileşen hata vermez, `NaN` verir).
- [ ] **Step 2:** Düşmesini doğrula, sonra uygula. Ön işleme parametreleri (eşik yöntemi, kernel, hedef boyut) yalnızca `configs/preprocess.yaml` içinde.
- [ ] **Step 3:** Sentetik saat üreticisi (`tests/synthetic.py::make_clock(...)`) yaz; gerçek veri olmadan hattı doğrulamak için kullanılır — sonuçları asla gerçek sonuç gibi raporlama.
- [ ] **Step 4:** Gerçek veri geldiğinde 30 görüntüde bileşen bölütlemesini gözle doğrula (kaplama görselleri `runs/.../qc/` altına); başarı oranını raporla.

## Görev 6: Baseline'lar (aynı manifest, aynı protokol)

**Files:**
- Create: `configs/baseline_cv.yaml`, `configs/dl_convnext_tiny.yaml`, `src/cdt/models_classic.py`, `src/cdt/models_dl.py`, `src/cdt/metrics.py`
- Test: `tests/test_metrics.py`, `tests/test_training_smoke.py`

**Interfaces:**
- Consumes: `make_splits`, `preprocess`, `build_features`.
- Produces:
  - `evaluate_predictions(y_true, y_prob, threshold: float) -> dict` — F1 (0.5 ve eşikli), macro-F1, MCC, ROC-AUC, PR-AUC, duyarlılık, özgüllük, precision, Brier, karışıklık matrisi.
  - `fit_classic(train_df, cfg) -> Model`, `fit_dl(train_df, val_df, cfg) -> Model`; ikisi de `predict_proba(df) -> np.ndarray`.
  - Her koşu `runs/<id>/predictions.csv` (`image_id, fold, y_true, y_prob`) ve `config.snapshot.yaml` kaydeder.

- [ ] **Step 1: Testler:** `test_metrics_match_sklearn_on_known_case`, `test_threshold_selected_on_train_only` (eşik seçim fonksiyonu val/test etiketlerini görmez), `test_smoke_train_runs_on_synthetic_2_epochs` (CPU, 16 sentetik görüntü, 2 epoch, hata yok ve çıktı dosyaları üretilir).
- [ ] **Step 2:** Düşmesini doğrula, sonra uygula.
- [ ] **Step 3:** `E0` (el yapımı öznitelik + LightGBM/SVM) ve `E1` (ConvNeXt-Tiny, `../teknofest/models/ConvNeXt/Tiny2_BCE_256/ConvNext_Tiny2_BCE_256.py` temel alınarak, `timm` ile, ağırlıklı BCE) çalıştır. Hepsi 5-fold; fold içi val ile erken durdurma; **test seti açılmaz**.
- [ ] **Step 4:** Eksik değer doldurma, kodlama, ölçekleme ve sınıf ağırlığı yalnızca fold'un train kısmından öğrenilir (Teknofest AGENTS.md kuralı 3).
- [ ] **Step 5:** Sonuçları tek tabloda topla: ortalama ± SD, fold başına değerler. Bu tablo 3. raporun ana çıktısıdır.
- [ ] **Step 6:** Aşırı ezber kontrolü: train vs val F1 farkı raporlanır; fark büyükse Görev 7'ye düzenlileştirme önceliği olarak taşınır.

## Görev 7: Optimizasyon ve literatür tekniklerinin ablasyonu

**Files:**
- Create: `src/cdt/tune.py`, `configs/optuna_*.yaml`
- Test: `tests/test_tune.py`

**Interfaces:**
- Produces: `tune(model_family: str, train_df, cfg: TuneConfig) -> TuneResult` — `best_params: dict`, `trials: DataFrame`. Optuna **yalnızca iç CV'de** (3-fold) çalışır; dış fold'un val'i kullanılmaz.

- [ ] **Step 1: Test:** `test_tune_does_not_touch_outer_validation` — dış val etiketleri maskelenmiş sentetik veride tune çalışır ve hata vermez; `test_tune_is_seeded` aynı tohumla aynı en iyi parametreleri verir.
- [ ] **Step 2:** Sentezdeki C tablosundan **tek tek, tek değişkenli** ablasyonlar: veri artırma setleri (CDT'de anlamı bozmayan: küçük kaydırma/ölçek/parlaklık; çevirme ve büyük döndürme **kapalı** başlangıçta — literatür doğrulamasına göre güncelle), kayıp (BCE / ağırlıklı BCE / focal), öğrenme oranı çizelgesi, dondurma/ince ayar derinliği, giriş çözünürlüğü, topluluk (5-fold ensemble), kalibrasyon (Platt/isotonic), TTA.
- [ ] **Step 3:** Her teknik için tablo: `teknik | kaynak no | ΔF1 | ΔMCC | ΔPR-AUC | fold SD`. Fark SD içindeyse "kanıtlanmadı" yaz.
- [ ] **Step 4:** Eşik: iç CV'de veya ayrı kalibrasyon bölümünde seçilir; tüm OOF üzerinde seçilip aynı etiketlerde raporlanıyorsa "iyimser" diye etiketle (Teknofest AGENTS.md kuralı 5).
- [ ] **Step 5:** Kazanan hatları (en fazla 2) seç; test seti hâlâ kapalı.

## Görev 8: Nihai değerlendirme, açıklanabilirlik ve hata analizi

**Files:**
- Create: `src/cdt/explain.py`, `docs/raporlar/hata_analizi.md`
- Test: `tests/test_explain.py`

**Interfaces:**
- Produces: `gradcam(model, image) -> np.ndarray` (girdiyle aynı boyutta ısı haritası, [0,1]); `feature_importance_report(model, df) -> DataFrame` (el yapımı kol için SHAP/permütasyon).

- [ ] **Step 1: Test:** `test_gradcam_shape_and_range` ve `test_gradcam_deterministic_in_eval_mode`.
- [ ] **Step 2:** Kazanan hatları tüm eğitim+val verisiyle yeniden eğit (veya 5-fold ensemble), **test setini bir kez** aç; metrikler + %95 güven aralığı (bootstrap, kişi-düzeyi yeniden örnekleme).
- [ ] **Step 3:** Hata analizi: yanlış sınıflananlardan 20 örnek (Grad-CAM ile); hata türleri (kötü tarama, hafif çizim, atipik saat); yaş/cinsiyet/kaynak alt grup metrikleri.
- [ ] **Step 4:** El yapımı özniteliklerle model kararını eşleştir: hangi çizim özellikleri (rakam yerleşimi, ibre vb.) sınıfı yönlendiriyor? Bunu DEHB literatürüyle karşılaştır (Görev 2 A bölümü).
- [ ] **Step 5:** Sınırlılıklar bölümü: örneklem, tek merkez/tek tarayıcı, yaş dağılımı, harici doğrulama yok, tanı iddiası yok.

## Görev 9: Uygulama prototipi (çizim yükle → analiz → sonuç)

**Files:**
- Create: `app/main.py`, `app/results_view.py`, `src/cdt/predict.py`
- Test: `tests/test_predict_contract.py`

**Interfaces:**
- Produces: `analyze(image_path: Path, model_dir: Path) -> AnalysisResult` — `status` (`ok` | `analiz_edilemedi`), `prob: float | None`, `features: dict[str, float]`, `overlay: np.ndarray` (bileşen kaplaması), `heatmap: np.ndarray | None`, `disclaimer: str`.

- [ ] **Step 1: Testler:** `test_blank_returns_analiz_edilemedi`, `test_valid_clock_returns_prob_in_unit_interval`, `test_result_always_has_disclaimer` (metin "tanı koymaz" ifadesini içerir).
- [ ] **Step 2:** Düşmesini doğrula, `predict.py` yaz (aynı `preprocess` ve eğitimde kaydedilen eşik/ölçekleyici).
- [ ] **Step 3:** Arayüz seç: yalnızca laptopta sunum için **Streamlit** (en hızlı) önerilir; masaüstü paketleme gerekirse `../MedicalVision-AI` PyQt5 kalıbı. Ekranlar: görüntü yükle, bileşen kaplaması, öznitelik tablosu, olasılık + "uzman değerlendirmesini destekler" uyarısı, Grad-CAM.
- [ ] **Step 4:** Uçtan uca duman testi: 5 geçerli + 3 geçersiz (boş, siyah, kırpık) görüntü; geçersizlerde çökme yok.
- [ ] **Step 5:** Sunum için offline çalışır hale getir (internet bağımlılığı yok, laptopa model dosyaları kopyalı).

## Görev 10: Raporlar ve sunumlar

**Files:**
- Create: `docs/raporlar/rapor3.md`, `docs/raporlar/rapor4.md`, sunum dosyaları

- [ ] **Step 1: 3. rapor (19.11):** veri denetimi, split protokolü, baseline tablosu (Görev 6), ilk ablasyon eğilimleri, kalan riskler.
- [ ] **Step 2: 4. rapor (10.12):** kazanan hat, ablasyon tablosu, nihai test sonuçları + güven aralığı, hata analizi, uygulama ekran görüntüleri, sınırlılıklar, gelecek çalışma.
- [ ] **Step 3:** Her rapor için: sayılar `runs/` içindeki `predictions.csv`'den üretilen tablolardan gelir; "daha önce rapor edilen" sayıyı sessizce değiştirme — protokol farkı varsa açıkla.
- [ ] **Step 4:** Her sunumdan önce laptop kontrolü: uygulama açılıyor, örnek görüntü hazır, rapor PDF'i yedekli.

---

## Öz-denetim

- **Spec kapsamı:** Literatür (G1–2), yöntem seçimi (3), veri bölme train/val/test (4), ön işleme/OpenCV (5), eğitim (6), optimizasyon teknikleri ayrı ayrı (7), değerlendirme (8), arayüz (9), rapor takvimi (10) — 1. raporun tüm vaatleri karşılanıyor. 1. rapor yalnızca OpenCV ve basit arayüz diyordu; model eğitimi kapsamı büyütüyor. **2. raporda bunu "kapsam genişletmesi" olarak açıkça belirt** ve danışmanla teyit et.
- **Bilinmeyenler (kullanıcıdan gerekli):** veri setinin etiket türü (DEHB/kontrol mü, skor mu), boyutu, kişi kimliği ve yaş bilgisi olup olmadığı, geliş tarihi, ders rapor şablonu, danışman beklentisi. Bunlar netleşince Görev 4 ve 6'daki varsayılanlar güncellenir.
- **Orantı:** Görev 5, 6 ve 9 kod görevleridir; kod gövdeleri bilerek yazılmadı, yalnızca imza, test ve karar noktaları verildi.
