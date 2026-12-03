# DEHB Saat Çizimi Sınıflandırma — Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 49 telefon fotoğrafındaki saat çizimlerinden DEHB/sağlam ayrımını birden çok model koluyla, sızıntısız ve kısayol denetimli biçimde karşılaştırmak ve kazanan hattı tanı koymayan bir karar destek arayüzüne sarmak.

**Architecture:** Tek veri manifesti ve tek değişmez bölme manifesti (tekrarlı tabakalı 5-kat × 10). Her deney `configs/experiments.yaml` içindeki bir kimliktir; koşucu o kimlik için fold dışı tahminleri `runs/<tarih>_<id>_splits_v1/predictions.csv` dosyasına yazar. Metrikler, güven aralıkları ve tablolar yalnızca bu dosyalardan üretilir. Kollar: kontroller (K), el yapımı öznitelik (H), donmuş CNN özniteliği (F), ince ayar (T), YOLO11 (Y), topluluk (E).

**Tech Stack:** Python 3.12 (uv sanal ortamı; sistem Python'u 3.14), PyTorch + torchvision (CUDA, GTX 1650 4 GB), Ultralytics (YOLO11), OpenCV, scikit-image, scikit-learn, imbalanced-learn, albumentations, pandas, PyYAML, pytorch-grad-cam, Streamlit, pytest.

**Spec:** `docs/literatur/yontem_kararlari.md` (v1). Kol kimlikleri (K0…E2), ön işleme (P0–P3), artırma (A0–A3) ve ROI (R0–R2) tanımları oradadır; bu plan onları tekrar etmez.

## Durum

Görev bitince bu tablo, görevin onay kutuları ve en alttaki günlük güncellenir.

| Görev | Başlık | Faz | Durum |
|---|---|---|---|
| 0 | İskelet, ortam, deney kataloğu | 1 | tamam |
| 1 | Veri manifesti ve denetim | 1 | tamam |
| 2 | Bölme manifesti | 1 | tamam |
| 3 | Saat bölgesi: kör etiketleme, kırpma, klasik bulucu | 1 | tamam (R0 49/49; R1 IoU 0,83; R2 IoU 0,79) |
| 4 | Ön işleme P0–P3 | 1 | tamam |
| 5 | Metrikler, istatistik, deney koşucusu | 1 | tamam |
| 6 | El yapımı öznitelikler, K0/K1 ve H kolları | 1 | tamam |
| 7 | 3. rapor (19.11) | 1 | taslak tamam (`docs/raporlar/rapor3.docx/.pdf`); yükleme kullanıcıda |
| 8 | Veri artırma ve dengesizlik seçenekleri | 2 | tamam (H7, H1@smote koşuldu) |
| 9 | Donmuş CNN öznitelikleri (F kolları) | 2 | tamam (F1–F13) |
| 10 | YOLO11 kolları (Y0–Y5) | 2 | tamam (Y0–Y5) |
| 11 | İnce ayar kolları (T1–T4) | 2 | tamam (T1–T4) |
| 12 | Kontroller, ablasyonlar, topluluk, kazanan | 2 | büyük ölçüde tamam (K2, K3, E1, E2, kontrol tablosu, oturum alt kümesi); kalan: ROI × kol ve ön işleme ablasyon ızgarası |
| 13 | Açıklanabilirlik ve hata analizi | 3 | kod tamam; analiz kazanan sonrası |
| 14 | Streamlit uygulaması, CPU API ve mobil istemci | 3 | tamam (Streamlit + FastAPI `/api/v1/analyze` + `/mobile` PWA + Flutter/RN istemcileri + `E4` dışa aktarım) |
| 15 | 4. rapor ve sunum (10.12) | 3 | bekliyor |

## Zaman çizelgesi

| Dönem | Görevler | Teslim |
|---|---|---|
| 17.11 – 19.11 | 0–7 | **3. rapor 19.11 23:50**, sunum 20.11 |
| 20.11 – 03.12 | 8–12 | — |
| 04.12 – 09.12 | 13–15 | **4. rapor 10.12 23:50**, sunum 11.12 |

19.11'e yetişmeyen görev olursa 3. rapor elde olanla yazılır: en az denetim (Görev 1), bölme protokolü (2), ROI sonuçları (3) ve K0/K1/H1 tablosu (6). Eksik kalan görev raporda "planlandı" diye belirtilir.

## Global Constraints

- Sistem **tanı koymaz**; her çıktı ve arayüz metni "uzman değerlendirmesini destekleyen karar destek aracı" dilini kullanır.
- Ham veri (`dataset/`) harici API'ye veya barındırılan servise gitmez; Colab kullanılmaz. Ajanlar veri görüntülerini `Read` ile ya da ekran görüntüsüyle **açmaz**; yalnızca yerel istatistik ve metin çıktılarıyla çalışır.
- Ham dosyalar değişmez; çıktılar `runs/<YYYYMMDD>_<deney-id>_<split-id>/` altına gider.
- Eğitimde harici veri seti yok. Ön eğitimli ağırlıklar (ImageNet, COCO) serbest.
- Sabit test kümesi yok: tekrarlı tabakalı 5-kat × 10 tekrar, `manifests/splits_v1.csv`, tohum 42. Manifest üretildikten sonra değişmez.
- Doldurma, ölçekleme, PCA, sınıf ağırlığı, eşik, artırma ve SMOTE yalnızca dış fold'un eğitim kısmından öğrenilir. Test görüntüleri her zaman orijinaldir.
- Yatay/dikey çevirme, 90°/180° döndürme, mixup/cutmix ve GAN kapalıdır. Tek istisna Y1a (danışmanın çağrısının birebir tekrarı).
- Birincil metrikler: ROC-AUC, dengeli doğruluk, MCC. Sayılar kaydedilmiş `predictions.csv` dosyalarından üretilir; elle kopyalanmaz.
- Her deneyin `configs/experiments.yaml` içinde en az bir `kaynak` kimliği vardır. Sabitler ve ızgaralar kodda değil `configs/*.yaml` içindedir.
- Görüntüler tek bir yükleyiciden (`cdt.data.load_image`) geçer; EXIF yönü uygulanır.
- Depo henüz git değil; Görev 0 `git init` yapar. `dataset/`, `runs/`, `annotations/blind/`, `*.pt` ve `.venv/` izlenmez. Uzak depoya push yapılmaz.
- 4 GB VRAM: batch 16 sığmazsa 8'e düşülür ve sapma `config.snapshot.yaml` içine yazılır.

## Review Focus

1. **Fotoğrafta saat bulunamaması** (boş sayfa, çok soluk çizim, birden çok daire): hat çökmemeli, `analiz_edilemedi` dönmeli. → Görev 3 ve 14 testleri.
2. **EXIF yönü:** telefon JPEG'leri döndürme bayrağı taşıyabilir; OpenCV, PIL ve Ultralytics bunu farklı ele alır ve kutular kayar. → Görev 1 testi (`load_image` yönü uygular), Görev 3 (kör dışa aktarım EXIF'siz piksel yazar).
3. **İç bölmede tek sınıf kalması:** dış eğitim kısmında 8 sağlam var; iç doğrulamada 0 sağlam kalırsa AUC tanımsız olur. → Görev 2 testi.
4. **Y1 kolunda kutusuz tahminin sessizce düşmesi:** metrikleri şişirir. → Görev 10 testi (`status` sütunu ve sayım).
5. **Veri klasörüne sonradan dosya eklenmesi ya da dosyanın değişmesi:** eski manifestle sessizce devam edilmemeli. → Görev 1 testi (`verify_manifest` hata verir).

---

## Dosya yapısı

```
pyproject.toml  .gitignore
configs/   data.yaml  roi.yaml  preprocess.yaml  augment.yaml  eval.yaml  experiments.yaml
src/cdt/
  config.py              # yaml ve deney kataloğu yükleme
  data.py                # load_image, manifest, hash doğrulama
  audit.py               # genel görüntü istatistikleri, kör öznitelikler
  splits.py              # dış ve iç bölmeler
  roi.py                 # kör dışa aktarım, YOLO txt, kırpma, klasik bulucu, IoU
  preprocess.py          # P0–P3, geçerlilik
  augment.py             # A0–A3, TTA
  features_handcrafted.py# geo + tex
  features_deep.py       # donmuş gövde öznitelikleri, önbellek
  models_classic.py      # sklearn hatları, iç içe CV
  models_finetune.py     # T kolları
  yolo_arms.py           # Y kolları
  metrics.py             # metrikler, bootstrap, Wilson, permütasyon
  evaluate.py            # deney koşucusu, özet tablo
  explain.py             # Grad-CAM, önem
  predict.py             # analyze()
  cli.py                 # cdt manifest|audit|splits|blind-export|annotate|run|summary
app/main.py
tests/   synthetic.py + test_*.py
manifests/   data_v1.csv  splits_v1.csv
annotations/ blind_map.csv  labels/*.txt  (blind/ görüntüleri izlenmez)
runs/
docs/raporlar/  rapor3.md  rapor4.md  hata_analizi.md
```

`tests/synthetic.py::make_clock(size=512, n_digits=12, hands=True, seed=0) -> np.ndarray` beyaz zemine daire, rakam yerine küçük dolu kareler ve iki çizgi çizer; `make_page(clock, clutter=True, seed=0)` saati büyük beyaz bir sayfaya yerleştirip etrafına rastgele yazı benzeri çizgiler ekler ve gerçek kutuyu döndürür. Gerçek görüntü gerektirmeyen tüm testler bunları kullanır; sentetik sonuçlar hiçbir raporda sonuç olarak sunulmaz.

---

## Faz 1 — Altyapı ve ilk tablo (3. rapora kadar)

### Task 0: İskelet, ortam, deney kataloğu

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `configs/data.yaml`, `configs/eval.yaml`, `configs/experiments.yaml`, `src/cdt/__init__.py`, `src/cdt/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `load_yaml(path: Path) -> dict`; `@dataclass Experiment(id, kol, rol, roi, preprocess, augment, ozellik, model, dengesizlik, tekrar, kaynak: list[str], durum, notlar)`; `load_experiments(path: Path = Path("configs/experiments.yaml")) -> list[Experiment]`; `get_experiment(id: str) -> Experiment`.

- [ ] **Step 1:** `uv init --python 3.12` ile proje ve `.venv` oluştur; bağımlılıkları ekle (Tech Stack listesi; `torch`/`torchvision` CUDA tekerlekleri). `git init`, `.gitignore` Global Constraints'teki yolları içerir.
- [ ] **Step 2: Testleri yaz** (`tests/test_config.py`):
  - `test_every_experiment_has_source`: her deneyde `kaynak` boş değil.
  - `test_ids_unique_and_cover_spec`: kimlikler benzersiz ve şu kümeyi **tam olarak** içeriyor: K0, K1, K1s, K2, K3, H1–H7, F1–F13, T1–T4, Y0, Y1a, Y1b, Y2–Y5, E1, E2.
  - `test_primary_arms`: `rol == "ana"` olanlar tam olarak {H1, F1, Y2}.
  - `test_no_flip_outside_y1a`: `augment == "ultralytics_varsayilan"` (çevirme açık) olan tek deney Y1a.
  - `test_fields_in_allowed_sets`: `roi ∈ {R0, R1, R2, yok}`, `preprocess ∈ {P0, P1, P2, P3, yok}`, `augment ∈ {A0, A1, A2, A3, ultralytics_varsayilan, ultralytics_guvenli}`, `durum ∈ {planlandi, calisti, iptal}`.
- [ ] **Step 3:** Testleri çalıştır, düşmesini doğrula: `uv run pytest tests/test_config.py -v`.
- [ ] **Step 4:** `configs/experiments.yaml`'ı spec Bölüm 6'daki tablolardan satır satır yaz (alanlar `Experiment` ile aynı; `tekrar`: klasik ve F kolları 10, T ve Y kolları 3). `configs/eval.yaml`: `n_splits: 5`, `n_repeats: 10`, `seed: 42`, `inner_splits: 4`, `n_boot: 2000`, `n_perm: 1000`, sınıflandırıcı ızgaraları (spec Bölüm 6-H). `configs/data.yaml`: `data_dir: dataset`, `classes: {dehb: 1, saglam: 0}`.
- [ ] **Step 5:** `config.py`'yi yaz, testleri geçir.
- [ ] **Step 6:** Commit: `chore: proje iskeleti ve deney kataloğu`.

### Task 1: Veri manifesti ve denetim

**Files:**
- Create: `src/cdt/data.py`, `src/cdt/audit.py`, `src/cdt/cli.py`
- Test: `tests/test_data.py`, `tests/test_audit.py`

**Interfaces:**
- Produces:
  - `load_image(path: Path) -> np.ndarray` — BGR, EXIF yönü uygulanmış.
  - `build_manifest(data_dir: Path) -> pd.DataFrame` — sütunlar: `image_id` (dosya adı gövdesi), `path`, `label` (dehb=1, saglam=0), `label_name`, `session` (`YYYYMMDD`), `capture_time` (`HHMMSS`), `sha256`, `width`, `height`, `file_kb`. `manifests/data_v1.csv`'ye yazar.
  - `verify_manifest(df: pd.DataFrame, data_dir: Path) -> None` — dosya eksik, fazla ya da hash farklıysa `ValueError`.
  - `global_stats(img_bgr: np.ndarray) -> dict[str, float]` — anahtarlar: `bright_mean`, `bright_std`, `r_mean`, `g_mean`, `b_mean`, `sat_mean`, `sharpness` (Laplace varyansı).
  - `run_audit(manifest: pd.DataFrame, out_dir: Path) -> dict` — `audit.json` ve `blind_features.csv` (`image_id` + `global_stats` + `file_kb` + `session_code` + `time_minutes`) yazar.

- [ ] **Step 1: Testler:**
  - `test_load_image_applies_exif`: EXIF yönü 6 olan sentetik JPEG (PIL ile yazılır) `load_image` sonrası döndürülmüş boyutta gelir.
  - `test_manifest_columns_and_labels`: geçici klasörde 3 `dehb` + 2 `saglam` sentetik dosyayla sütunlar tam, `label` toplamı 3, `session` dosya adından doğru ayrışır (`IMG_20220103_110529.jpg` → `20220103`, `110529`).
  - `test_verify_manifest_detects_change`: bir dosya değiştirilince ve yeni dosya eklenince `ValueError`.
  - `test_global_stats_keys_and_range`: tek renk gri görüntüde `bright_std == 0`, `sharpness == 0`, anahtar kümesi tam.
- [ ] **Step 2:** Düşmesini doğrula; `data.py`, `audit.py` ve `cdt manifest`, `cdt audit` komutlarını yaz; testleri geçir.
- [ ] **Step 3:** Gerçek veride çalıştır: `uv run cdt manifest && uv run cdt audit`. Beklenen: 49 satır (39/10), tüm boyutlar 3120×4160, `audit.json` içinde sınıf × oturum tablosu (dehb: 20220103=39; saglam: 20220103=5, 20220309=5) ve sınıf başına istatistik ortalamaları.
- [ ] **Step 4:** Commit: `feat: veri manifesti ve denetim`.

### Task 2: Bölme manifesti

**Files:**
- Create: `src/cdt/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Consumes: `manifests/data_v1.csv`.
- Produces:
  - `make_outer_splits(manifest, n_splits=5, n_repeats=10, seed=42, groups=None) -> pd.DataFrame` — sütunlar `image_id`, `repeat`, `fold`; `manifests/splits_v1.csv`. `groups` verilirse grup bazlı tabakalı bölme.
  - `iter_folds(splits, manifest, repeats: Iterable[int]) -> Iterator[tuple[int, int, list[str], list[str]]]` — `(repeat, fold, train_ids, test_ids)`.
  - `inner_folds(train_ids, y, n_splits=4, seed) -> list[tuple[list[str], list[str]]]`.
  - `early_stop_split(train_ids, y, val_frac=0.2, seed) -> tuple[list[str], list[str]]`.

- [ ] **Step 1: Testler** (39/10 etiketli sahte manifestle):
  - `test_each_image_tested_once_per_repeat`.
  - `test_every_outer_test_fold_has_two_controls`: her (repeat, fold) test kısmında tam 2 sağlam.
  - `test_deterministic`: aynı tohum → aynı CSV içeriği (hash eşit).
  - `test_inner_folds_have_both_classes`: her iç doğrulama kısmında en az 1 sağlam ve 1 DEHB.
  - `test_early_stop_split_has_both_classes_and_is_disjoint`.
  - `test_groups_never_split`: `groups` verildiğinde aynı grubun üyeleri aynı fold'da.
- [ ] **Step 2:** Düşmesini doğrula, uygula, geçir.
- [ ] **Step 3:** `uv run cdt splits` ile `manifests/splits_v1.csv` üret (490 satır). Dosya bundan sonra değişmez; yeniden üretim gerekirse `splits_v2` adıyla ve günlüğe gerekçesiyle.
- [ ] **Step 4:** Commit: `feat: tekrarlı tabakalı bölme manifesti`.

### Task 3: Saat bölgesi — kör etiketleme, kırpma, klasik bulucu

**Files:**
- Create: `src/cdt/roi.py`, `configs/roi.yaml`, `tests/synthetic.py`
- Test: `tests/test_roi.py`

**Interfaces:**
- Produces:
  - `Box = tuple[float, float, float, float]` — `(xc, yc, w, h)`, 0–1 arası normalize.
  - `export_blind(manifest, out_dir: Path, seed=42, max_side=1600) -> pd.DataFrame` — karıştırılmış sırayla `0001.jpg…` yazar (EXIF'siz, yönlendirilmiş piksel), `annotations/blind_map.csv` (`blind_id`, `image_id`) üretir. Çıktıda etiket ya da özgün dosya adı bulunmaz.
  - `read_yolo_boxes(txt: Path) -> list[tuple[int, Box]]`; `load_roi_table(labels_dir: Path, blind_map: pd.DataFrame) -> pd.DataFrame` — `image_id, xc, yc, w, h`; görüntü başına tam bir kutu yoksa `ValueError` (hangi `blind_id` olduğu mesajda).
  - `crop_clock(img: np.ndarray, box: Box, margin=0.10, pad_value=255) -> np.ndarray` — kenar paylı, kareye doldurulmuş kırpma.
  - `detect_clock_classic(img_bgr: np.ndarray, cfg: dict) -> Box | None` (R1).
  - `iou(a: Box, b: Box) -> float`.
  - CLI: `cdt blind-export`, `cdt annotate` (`cv2.selectROI` ile her kör görüntüde tek kutu; `annotations/labels/<blind_id>.txt` yazar; LabelImg çıktısıyla aynı biçim), `cdt roi-eval`.

- [ ] **Step 1: Testler:**
  - `test_blind_export_hides_labels`: çıktı adları `^\d{4}\.jpg$`; `blind_map` dışında hiçbir çıktıda `dehb`/`saglam`/`IMG_` geçmez; sıra manifest sırasıyla aynı değil.
  - `test_crop_is_square_and_contains_box`: 400×300'lük kutuda kırpma kare, kenarı `max(w, h) × 1.2`'ye eşit (±2 piksel), dolgu 255.
  - `test_crop_at_image_border_pads`: kutu görüntü kenarına taşınca hata yok, dolgu uygulanır.
  - `test_iou_known_values`: özdeş kutular 1.0; ayrık kutular 0.0; yarı örtüşen iki eşit kutu 1/3.
  - `test_classic_detector_finds_clock_among_clutter`: `make_page(clutter=True)` üzerinde bulunan kutunun gerçek kutuyla IoU'su ≥ 0,7 (5 tohum).
  - `test_classic_detector_returns_none_on_blank_page`.
  - `test_load_roi_table_rejects_zero_or_two_boxes`.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir. R1 eşikleri (`density_max: 0.6`, `aspect_min: 0.6`, `aspect_max: 1.6`, `close_frac: 0.015`) `configs/roi.yaml`'da.
- [ ] **Step 3 (kullanıcı):** `uv run cdt blind-export && uv run cdt annotate` — 49 görüntüde saate birer kutu çizilir (yaklaşık 15 dakika). İstenirse aynı klasörde LabelImg kullanılabilir.
- [ ] **Step 4:** `uv run cdt roi-eval`: R1'in R0'a karşı IoU ortalaması ve IoU ≥ 0,7 oranı `runs/<tarih>_roi_R1/roi_eval.json`'a yazılır. (R2 Görev 10'da eklenir.)
- [ ] **Step 5:** Kırpılmış saatlerde algısal hash ile yakın kopya taraması; eşleşme varsa `manifests/groups_v1.csv` yaz ve Görev 2'yi `groups` ile `splits_v2` olarak yeniden üret (günlüğe not).
- [ ] **Step 6:** Commit: `feat: saat bölgesi etiketleme, kırpma ve klasik bulucu`.

### Task 4: Ön işleme P0–P3

**Files:**
- Create: `src/cdt/preprocess.py`, `configs/preprocess.yaml`
- Test: `tests/test_preprocess.py`

**Interfaces:**
- Consumes: `crop_clock`.
- Produces: `@dataclass PreResult(image: np.ndarray, valid: bool, reason: str | None, ink_ratio: float)`; `preprocess(crop_bgr: np.ndarray, variant: str, size: int, cfg: dict) -> PreResult`. P0/P1: `uint8` gri `(size, size)`; P2: `uint8` ikili, mürekkep 0, zemin 255; P3: `uint8` `(size, size, 3)`. `reason ∈ {None, "bos", "cok_koyu", "cok_kucuk"}`.

- [ ] **Step 1: Testler:**
  - `test_shapes_and_dtypes` (dört varyant, size 224).
  - `test_p2_is_binary`: değerler yalnızca {0, 255}.
  - `test_p1_removes_illumination_gradient`: sentetik saate soldan sağa 0,5→1,0 parlaklık gradyanı uygulanınca P1 çıktısının sol ve sağ yarı zemin ortalaması farkı < 10 (P0'da > 40).
  - `test_p2_invariant_to_global_brightness`: aynı saatin 0,7× ve 1,0× parlaklıktaki P2 çıktıları piksellerin ≥ %98'inde aynı.
  - `test_blank_is_invalid` (`reason == "bos"`), `test_black_is_invalid` (`"cok_koyu"`), `test_tiny_crop_is_invalid` (40×40 → `"cok_kucuk"`).
- [ ] **Step 2:** Düşmesini doğrula; uygula (spec Bölüm 4 parametreleri `configs/preprocess.yaml`'da); geçir.
- [ ] **Step 3:** Gerçek veride her varyant için geçerlilik sayımı ve `ink_ratio` özetini `runs/<tarih>_preprocess_qc/qc.json`'a yaz. Geçersiz çıkan gerçek görüntü varsa eşikleri değiştirme; günlüğe yaz ve kullanıcıya bildir.
- [ ] **Step 4:** Commit: `feat: ön işleme varyantları`.

### Task 5: Metrikler, istatistik, deney koşucusu

**Files:**
- Create: `src/cdt/metrics.py`, `src/cdt/evaluate.py`
- Test: `tests/test_metrics.py`, `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `compute_metrics(y_true, y_prob, threshold=0.5) -> dict` — anahtarlar: `auc`, `bal_acc`, `mcc`, `sensitivity`, `specificity`, `precision`, `fpr`, `accuracy`, `f1_dehb`, `f1_macro`, `pr_auc_dehb`, `pr_auc_saglam`, `brier`, `tn`, `fp`, `fn`, `tp`.
  - `summarize_repeats(pred: pd.DataFrame) -> dict` — her tekrar için birleşik fold dışı metrikler, sonra `*_mean`, `*_sd`.
  - `bootstrap_ci(y_true, y_prob, metric: str, n_boot=2000, seed=42) -> tuple[float, float]` (tabakalı).
  - `wilson_ci(k: int, n: int, alpha=0.05) -> tuple[float, float]`.
  - `paired_bootstrap_delta(y_true, p_a, p_b, metric="auc", n_boot=2000, seed=42) -> tuple[float, float, float]`.
  - `permutation_pvalue(score_fn: Callable[[np.ndarray], float], y: np.ndarray, n_perm=1000, seed=42) -> float`.
  - Kol sözleşmesi: `ArmFn = Callable[[Experiment, pd.DataFrame, list[str], int], pd.DataFrame]` — `(exp, train, test_ids, seed) -> DataFrame[image_id, y_prob, status]`. `train` yalnızca eğitim kısmının `image_id` ve `label` sütunlarını taşır; test etiketleri kola hiç verilmez. `status ∈ {"ok", "analiz_edilemedi"}`.
  - `register_arm(kol: str) -> decorator`; `run_experiment(exp_id: str, repeats: Iterable[int] | None = None) -> Path` — `predictions.csv` (`exp_id, image_id, repeat, fold, y_true, y_prob, status`), `config.snapshot.yaml`, `metrics.json` yazar.
  - `summary_table(run_dirs: list[Path]) -> pd.DataFrame`; CLI: `cdt run <id>`, `cdt summary`.

- [ ] **Step 1: Testler:**
  - `test_majority_baseline_values`: 39 pozitif / 10 negatif, hepsine 1,0 olasılık → `accuracy == 39/49`, `bal_acc == 0.5`, `mcc == 0`, `f1_dehb ≈ 0.886`.
  - `test_metrics_match_sklearn` (rastgele 200 örnek).
  - `test_wilson_9_of_10`: `(0.596, 0.982)` ± 0,002.
  - `test_bootstrap_ci_contains_point_estimate_and_is_seeded`.
  - `test_paired_delta_zero_for_identical_predictions`: delta 0 ve aralık 0'ı içerir.
  - `test_permutation_pvalue_small_for_separable_large_for_random`.
  - `test_runner_writes_contract`: sahte kol ile `predictions.csv` sütunları tam; her (repeat, image_id) bir kez; `y_true` manifestle aynı.
  - `test_runner_never_passes_test_labels`: sahte kol aldığı `train` tablosunu kaydeder; tabloda hiçbir test `image_id`'si yoktur ve `test_ids` düz bir kimlik listesidir (etiket içermez).
  - `test_unavailable_predictions_counted`: `status == "analiz_edilemedi"` satırları `metrics.json` içinde `n_unavailable` olarak sayılır ve `y_prob == 0.5` ile metriklere girer.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir.
- [ ] **Step 3:** Commit: `feat: metrikler ve deney koşucusu`.

### Task 6: El yapımı öznitelikler, K0/K1 ve H kolları

**Files:**
- Create: `src/cdt/features_handcrafted.py`, `src/cdt/models_classic.py`
- Test: `tests/test_features_handcrafted.py`, `tests/test_models_classic.py`

**Interfaces:**
- Consumes: `preprocess` (P2 ve P1), `load_roi_table`, `blind_features.csv`, koşucu sözleşmesi.
- Produces:
  - `geo_features(binary: np.ndarray) -> dict[str, float]` — anahtarlar: `ink_ratio`, `outer_circularity`, `outer_ellipse_ratio`, `center_offset`, `quad_q1`…`quad_q4`, `quad_imbalance`, `n_components`, `max_angular_gap`, `comp_radius_mean`, `comp_radius_std`, `n_hand_lines`, `hand_angle_diff`, `hand_length_ratio`, `stroke_mean`, `stroke_std`, `skel_endpoints`, `skel_branchpoints`, `sym_lr`, `sym_ud`.
  - `tex_features(gray: np.ndarray) -> dict[str, float]` — `lbp_0..9`, `glcm_*` (6), `hu_1..7`, `entropy`, `gabor_*` (16), `hog_*` (ham; PCA hat içinde).
  - `feature_table(image_ids: list[str], groups: tuple[str, ...]) -> pd.DataFrame` — `image_id` indeksli; `runs/cache/` altında önbellek.
  - `make_pipeline(model: str, imbalance: str = "class_weight", hog_pca: int = 10) -> sklearn.pipeline.Pipeline` — `model ∈ {"lr", "svm_linear", "svm_rbf", "rf"}`; `imbalance ∈ {"class_weight", "smote"}`.
  - `fit_predict_nested(X_tr, y_tr, X_te, model, grid, inner, seed) -> tuple[np.ndarray, dict]`.
  - Kayıtlı kollar: `"K"` (K0, K1, K1s), `"H"` (H1–H7).

- [ ] **Step 1: Testler:**
  - `test_perfect_clock_geometry`: `make_clock()` için `outer_circularity > 0.85`, `n_components` 12–14 arası, `quad_imbalance < 0.15`, `max_angular_gap < 45`.
  - `test_missing_digits_increase_angular_gap`: 6 rakamı tek yarıya çizilmiş saatte `max_angular_gap > 150`.
  - `test_no_hands_gives_nan_not_error`: `hands=False` → `hand_angle_diff` `NaN`, istisna yok.
  - `test_features_finite_or_nan` ve `test_feature_keys_stable` (iki farklı girdide aynı anahtar kümesi).
  - `test_pipeline_fits_scaler_on_train_only`: test kısmına aşırı uç değer eklenince eğitim kısmından öğrenilen ölçekleyici ortalaması değişmez.
  - `test_nested_cv_selects_from_grid_and_is_seeded`.
  - `test_k0_predicts_train_prevalence`.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir.
- [ ] **Step 3:** Koş: `uv run cdt run K0 K1 K1s H1 H2 H3 H4 H5 H6` (H7 Görev 8'de). Sonra `uv run cdt summary` → `runs/summary.csv`.
- [ ] **Step 4:** İlk okuma (günlüğe yaz): K1 ve K1s AUC'si 0,5'ten belirgin yüksekse kısayol riski doğrulanmıştır; bu bulgu 3. raporda açıkça yer alır ve K2 (Görev 12) önceliklendirilir.
- [ ] **Step 5:** Commit: `feat: el yapımı öznitelikler, kontrol ve klasik kollar`.

### Task 7: 3. rapor (19.11.2026)

**Files:**
- Create: `docs/raporlar/rapor3.md`

- [ ] **Step 1:** Bölümler: veri ve denetim bulguları (oturum karışıklığı dahil), literatür özeti (K1 boşluğu, danışmanın çalışması V00), yöntem kararları (spec'ten), bölme ve metrik protokolü, ROI sonuçları, ilk sonuç tablosu (K0, K1, K1s, H1–H6; ortalama ± SD, güven aralığı), riskler, kalan iş planı.
- [ ] **Step 2:** Tablodaki her sayı `runs/summary.csv`'den üretilir. Dil kontrolü: "tanı", "klinik olarak başarılı" iddiası yok; komşu alan sonuçları "komşu" etiketiyle.
- [ ] **Step 3:** Rapor şablonu (ders duyurusundaki ek) kullanıcıdan alınır; yoksa düz PDF. 19.11 23:50'den önce yükleme kullanıcı tarafından yapılır.

---

## Faz 2 — Derin kollar ve ablasyonlar

### Task 8: Veri artırma ve dengesizlik seçenekleri

**Files:**
- Create: `src/cdt/augment.py`, `configs/augment.yaml`
- Modify: `src/cdt/models_classic.py` (artırılmış kopyaları eğitim kısmına ekleme)
- Test: `tests/test_augment.py`

**Interfaces:**
- Produces: `get_augmenter(name: str, seed: int) -> Callable[[np.ndarray], np.ndarray]` (`A0`–`A3`); `augment_n(img, name, n, seed) -> list[np.ndarray]`; `tta_views(img, angles=(-2, -1, 0, 1, 2)) -> list[np.ndarray]`; `copies_per_class(label: int) -> int` (DEHB 4, sağlam 16; `configs/augment.yaml`).

- [ ] **Step 1: Testler:**
  - `test_a0_is_identity`.
  - `test_no_flip_or_large_rotation`: sağ üst köşesine tek işaret konmuş saatte 200 artırmanın hepsinde işaretin ağırlık merkezi sağ üst çeyrekte kalır (A1, A2, A3).
  - `test_clock_stays_in_frame`: 200 artırmada mürekkep piksellerinin ≥ %95'i çerçeve içinde.
  - `test_seeded`: aynı tohum aynı çıktı.
  - `test_tta_views_count_and_identity_center`: 5 görünüm, ortadaki girdiyle aynı.
  - `test_augmented_copies_only_from_train_ids`: klasik hatta eklenen kopyaların kaynak kimlikleri test kimlikleriyle kesişmez.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir.
- [ ] **Step 3:** Koş: H7 ve H1'in `dengesizlik: smote` varyantı (ablasyon satırı olarak `runs/` altında `H1@smote`).
- [ ] **Step 4:** Commit: `feat: veri artırma setleri ve dengesizlik seçenekleri`.

### Task 9: Donmuş CNN öznitelikleri (F kolları)

**Files:**
- Create: `src/cdt/features_deep.py`
- Test: `tests/test_features_deep.py`

**Interfaces:**
- Produces: `BACKBONES = {"resnet50": 2048, "mobilenet_v2": 1280, "densenet121": 1024, "efficientnet_b0": 1280, "googlenet": 1024, "vit_b_16": 768}`; `embed(images: list[np.ndarray], backbone: str, device: str | None = None) -> np.ndarray` — `(n, d)`, `eval()` kipinde, ImageNet normalizasyonu, gri girdiler üç kanala çoğaltılır; `embedding_table(image_ids, backbone, pre_variant, size=224) -> pd.DataFrame` (önbellek: `runs/cache/emb_<backbone>_<pre>_<size>.parquet`). Kayıtlı kol: `"F"` (F1–F13).

- [ ] **Step 1: Testler:**
  - `test_embedding_dims` (her gövde için `BACKBONES` boyutu; ağırlık indirme gerektirdiği için `@pytest.mark.slow`).
  - `test_embed_is_deterministic_in_eval_mode`.
  - `test_cache_keyed_by_backbone_and_preprocess`: P1 ve P2 önbellek dosyaları ayrı.
  - `test_f13_concatenates_handcrafted`: sütun sayısı 2048 + el yapımı öznitelik sayısı.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir.
- [ ] **Step 3:** Koş: `uv run cdt run F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12 F13`. F9'da artırılmış kopyaların öznitelikleri yalnızca eğitim kimliklerinden üretilir; F10'da test görüntüsünün 5 TTA görünümünün olasılıkları ortalanır.
- [ ] **Step 4:** Commit: `feat: donmuş CNN öznitelik kolları`.

### Task 10: YOLO11 kolları (Y0–Y5)

**Files:**
- Create: `src/cdt/yolo_arms.py`
- Test: `tests/test_yolo_arms.py`

**Interfaces:**
- Consumes: `load_roi_table`, `crop_clock`, `preprocess` (P1), `early_stop_split`, `augment_n`.
- Produces:
  - `write_detect_dataset(fit_ids, val_ids, out_dir, class_mode: Literal["saat", "tani"]) -> Path` — Ultralytics `data.yaml`; görüntüler `load_image` çıktısından EXIF'siz yazılır; `class_mode="tani"` iken `names: ['kontrol', 'dehb']` (danışmanın sırası).
  - `write_cls_dataset(fit_ids, val_ids, out_dir, source: Literal["crop", "page"], aug: str | None) -> Path`.
  - `image_score_from_boxes(boxes: list[tuple[int, float]]) -> tuple[float, str]` — spec Bölüm 6-Y kuralı.
  - `YOLO_OVERRIDES: dict[str, dict]` — Y1a `{}` (yalnızca `epochs=100, batch=16, imgsz=640`); Y1b, Y2, Y3, Y4, Y5 için spec'teki açık ayarlar.
  - Kayıtlı kol: `"Y"`; `detect_clock_yolo(img_bgr, weights: Path) -> Box | None` (R2).

- [ ] **Step 1: Testler:**
  - `test_image_score_rules`: `[(1, 0.8), (0, 0.2)] → (0.8, "ok")`; `[(1, 0.6)] → (1.0, "ok")`; `[(0, 0.7)] → (0.0, "ok")`; `[] → (0.5, "analiz_edilemedi")`.
  - `test_detect_dataset_layout_and_names`: klasör düzeni Ultralytics biçiminde; `tani` kipinde etiket dosyasındaki sınıf kimliği manifest etiketiyle aynı; `val` kimlikleri `fit` ile ayrık.
  - `test_no_test_ids_in_written_dataset`.
  - `test_overrides_disable_flips_except_y1a`: Y1a dışındaki her girdide `fliplr == 0` ve `flipud == 0`.
  - `test_batch_fallback_recorded`: `torch.cuda.OutOfMemoryError` taklit edilince batch 8 ile yeniden denenir ve `config.snapshot.yaml`'da `batch_fallback: true`.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir. Kurulu Ultralytics sürümünün `cfg/default.yaml` dosyasında `YOLO_OVERRIDES` anahtarlarının hepsinin bulunduğunu bir testle doğrula (`test_override_keys_exist_in_ultralytics_defaults`); bulunmayan anahtar varsa spec'i güncelle.
- [ ] **Step 3:** Y0: her dış fold için dedektör eğit, fold dışı kutuları `runs/<tarih>_Y0_splits_v1/boxes.csv`'ye yaz; `cdt roi-eval` ile R2'yi R0'a karşı raporla.
- [ ] **Step 4:** Koş (3 tekrar): `uv run cdt run Y1a Y1b Y2 Y3 Y4 Y5`. Her koşuda `n_unavailable` günlüğe yazılır.
- [ ] **Step 5:** Commit: `feat: YOLO11 kolları ve YOLO tabanlı saat bulucu`.

### Task 11: İnce ayar kolları (T1–T4)

**Files:**
- Create: `src/cdt/models_finetune.py`
- Test: `tests/test_models_finetune.py`

**Interfaces:**
- Produces: `build_model(arch: Literal["mobilenet_v2", "googlenet"], head: str = "gap_dense128_do05") -> torch.nn.Module`; `FinetuneCfg(arch, lr, batch, max_epochs, patience, loss: Literal["wbce", "focal"], stage2: bool, stage2_lr, stage2_epochs, augment)`; `fit_finetune(cfg, fit_ids, val_ids, seed) -> torch.nn.Module`; `predict_finetune(model, ids) -> np.ndarray`. Kayıtlı kol: `"T"`.

- [ ] **Step 1: Testler:**
  - `test_backbone_frozen_in_stage1`: gövde parametrelerinde `requires_grad == False`, başta `True`.
  - `test_stage2_unfreezes_only_last_blocks`.
  - `test_focal_equals_bce_when_gamma_zero`.
  - `test_pos_weight_from_fit_ids_only`.
  - `test_smoke_two_epochs_on_synthetic` (CPU, 16 sentetik görüntü; çıktı olasılıkları [0, 1] aralığında).
  - `test_early_stopping_uses_val_ids_not_test`.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir.
- [ ] **Step 3:** Koş (3 tekrar): `uv run cdt run T1 T2 T3 T4`. Eğitim ve iç doğrulama kaybı eğrileri `runs/.../curves.csv`'ye yazılır; aşırı öğrenme farkı özetlenir.
- [ ] **Step 4:** Commit: `feat: ince ayar kolları`.

### Task 12: Kontroller, ablasyonlar, topluluk, kazanan

**Files:**
- Modify: `src/cdt/evaluate.py` (varyant koşuları: `cdt run <id> --set roi=R2`), `src/cdt/models_classic.py` (K2, K3)
- Create: `docs/raporlar/sonuc_tablolari.md`
- Test: `tests/test_ablation.py`

**Interfaces:**
- Produces: `run_variant(exp_id: str, overrides: dict[str, str]) -> Path` — koşu adı `<id>@<anahtar>=<değer>`; `mask_clock(img_bgr, box) -> np.ndarray` (kutu içi yerel medyanla doldurulur; K2); `ensemble_predictions(run_dirs: list[Path]) -> pd.DataFrame` (ortak tekrarlar üzerinde ortalama; E1, E2); `comparison_table(reference: str, others: list[str]) -> pd.DataFrame` (eşli ΔAUC ve aralık).

- [ ] **Step 1: Testler:**
  - `test_mask_clock_removes_all_ink_inside_box` (sentetik sayfa).
  - `test_variant_changes_only_one_field`.
  - `test_ensemble_uses_common_repeats_only`.
  - `test_comparison_table_is_antisymmetric`: A–B deltası, B–A deltasının eksi işaretlisi.
- [ ] **Step 2:** Düşmesini doğrula; uygula; geçir.
- [ ] **Step 3:** Koş: K2; K3 (H1 ve F1, 1000 permütasyon); E1, E2; LOOCV (H1, F1); yalnızca 03.01.2022 oturumu duyarlılık koşusu (H1, F1).
- [ ] **Step 4:** Tek değişkenli ablasyonlar, ana kollar üzerinde:
  - ROI: H1, F1, Y2 × {R0, R1, R2}; ayrıca F1 `roi=yok` (tam sayfa).
  - Ön işleme: H1 × {P1, P2}; F1 × {P0, P1, P2, P3}.
  - Artırma: F1 × {A0, A1, A2, A3}; Y2 ↔ Y5.
  - TTA: F1 ↔ F10. Dengesizlik: H1, F1 × {class_weight, artırma ile dengeleme, smote}.
- [ ] **Step 5:** `docs/raporlar/sonuc_tablolari.md`: ana tablo (tüm kollar), kontrol karşılaştırması (her ana kol − K1, − K2 eşli ΔAUC), ablasyon tabloları (`teknik | kaynak | ΔAUC | ΔMCC | tekrar SD | karar`; fark SD içindeyse "kanıtlanmadı"). Kazananı spec Bölüm 10 kuralıyla belirle ve gerekçesini yaz.
- [ ] **Step 6:** Commit: `feat: kontroller, ablasyonlar ve topluluk`.

---

## Faz 3 — Açıklama, uygulama, final

### Task 13: Açıklanabilirlik ve hata analizi

**Files:**
- Create: `src/cdt/explain.py`, `docs/raporlar/hata_analizi.md`
- Test: `tests/test_explain.py`

**Interfaces:**
- Produces: `gradcam(model, image: np.ndarray, target_layer) -> np.ndarray` ([0, 1], girdi boyutunda); `energy_inside_box(heatmap, box: Box) -> float`; `feature_importance(run_dir: Path) -> pd.DataFrame` (LR katsayısı ve permütasyon önemi; fold'lar üzerinden ortalama ± SD).

- [ ] **Step 1: Testler:** `test_gradcam_shape_range_deterministic`; `test_energy_inside_box_bounds` (tümü içeride → 1.0, tümü dışarıda → 0.0); `test_importance_table_has_all_features`.
- [ ] **Step 2:** Uygula; geçir.
- [ ] **Step 3:** H1 için en etkili 10 özniteliği çıkar ve 01/03/11'deki klinik bulgularla (rakam yerleşimi, akrep-yelkovan) karşılaştır. Y3 ve F1 `roi=yok` için saat kutusu içindeki ısı enerjisi oranını raporla.
- [ ] **Step 4:** Hata analizi: en az 3 tekrarda yanlış sınıflanan görüntülerin `image_id` listesi, oturuma ve `ink_ratio`'ya göre dağılımı. Görüntüleri kullanıcı kendi ekranında inceler; ajan açmaz.
- [ ] **Step 5:** Commit: `feat: açıklanabilirlik ve hata analizi`.

### Task 14: Streamlit uygulaması

**Files:**
- Create: `src/cdt/predict.py`, `app/main.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Produces: `@dataclass AnalysisResult(status: Literal["ok", "analiz_edilemedi"], reason: str | None, prob: float | None, band: Literal["dusuk", "belirsiz", "yuksek"] | None, features: dict[str, float], crop: np.ndarray | None, heatmap: np.ndarray | None, disclaimer: str)`; `analyze(image_path: Path, model_dir: Path) -> AnalysisResult`; `export_final_model(exp_id: str, out_dir: Path) -> None` (kazanan hattı 49 görüntünün tamamıyla, CV'de seçilen ayarlarla yeniden eğitir ve kaydeder).

- [ ] **Step 1: Testler:**
  - `test_blank_page_returns_analiz_edilemedi` (`reason == "saat_bulunamadi"` ya da `"bos"`), çökme yok.
  - `test_black_image_returns_analiz_edilemedi`.
  - `test_valid_synthetic_page_returns_prob_in_unit_interval`.
  - `test_band_thresholds`: 0,45 → `"belirsiz"`, 0,2 → `"dusuk"`, 0,8 → `"yuksek"`.
  - `test_disclaimer_always_present_and_non_diagnostic`: metin "tanı koymaz" içerir.
  - `test_detector_fallback_to_classic`: YOLO bulucu `None` dönerse R1 denenir.
- [ ] **Step 2:** Düşmesini doğrula; `predict.py` ve `app/main.py`'yi yaz (ekranlar: yükle, bulunan saat, öznitelik tablosu, olasılık ve bant, ısı haritası, uyarı); geçir.
- [ ] **Step 3:** Çevrimdışı duman testi: internet kapalıyken `uv run streamlit run app/main.py`; 3 geçerli sentetik sayfa + boş + siyah görüntü. Model dosyaları yerel `models/` altında.
- [ ] **Step 4:** Commit: `feat: karar destek arayüzü`.

### Task 15: 4. rapor ve sunum (10.12.2026)

**Files:**
- Create: `docs/raporlar/rapor4.md`

- [ ] **Step 1:** Bölümler: yöntem, tüm kolların ana tablosu, kontrol karşılaştırmaları, ablasyonlar, danışmanın yöntemiyle (Y1a/Y1b ve V00'ın %72 / AUC 0,75 değerleri, farklı görev olduğu belirtilerek) karşılaştırma, açıklanabilirlik, uygulama ekranları, sınırlılıklar (n = 49, 10 sağlam, oturum karışıklığı, kimlik/yaş yok, harici doğrulama yok), gelecek çalışma.
- [ ] **Step 2:** Her sayının `runs/` altındaki kaynağı dipnotla belirtilir; 3. rapordaki sayılardan farklılık varsa nedeni yazılır.
- [ ] **Step 3:** Sunum öncesi laptop kontrolü: uygulama çevrimdışı açılıyor, örnek görüntü hazır, rapor PDF'i yedekli.

---

## Öz-denetim

- **Spec kapsamı:** Bölüm 2 → Görev 1; 3 → Görev 3 ve 10; 4 → Görev 4; 5 → Görev 8; 6-K → Görev 6 ve 12; 6-H → Görev 6; 6-F → Görev 9; 6-T → Görev 11; 6-Y → Görev 10; 6-E, 7, 10 → Görev 12; 8 → Görev 2 ve 5; 9 → Görev 5; 11 → Görev 13; 12 → Görev 14. Bölüm 13'teki sorular kullanıcı üzerinden danışmana gider; yanıt gelirse spec ve bu plan güncellenir.
- **Review Focus:** beş maddenin her biri ilgili görevde adıyla bir teste bağlı.
- **Orantı:** kod gövdeleri yazılmadı; imzalar, test adları ve spec'in sabit değerleri verildi.

## Günlük

- 03.12.2026 (4. dalga — F1/karışıklık matrisi raporu, anti-overfit `bag_lr` + `f1macro` ve hafif Mobil PWA): `yontem_kararlari.md` v5'e güncellendi (`bag_lr` rastgele altuzay torbalı L2-norm LR, %25 büzüştürülmüş iç-CV `f1macro_threshold`, `H15`, `F31–F33`, `E7`). `scripts/f1_report_and_audit.py` → `docs/raporlar/f1_ve_karisiklik_matrisi.md` üretildi: en yüksek `F1-Makro`/`F1 (DEHB)` `E4` (`0,790 / 0,917`, 49-g CM `7/3/2/37`) ve `E5` (`0,779 / 0,910`, 49-g CM `6/4/4/35`); yeni `F33` (`nc_cosine + A4 + f1macro`) `AUC 0,804`, `F1 (DEHB) 0,894`, `ECE 0,063`, `null=0,488 (p=0,0196)` ve `E7` `F1 (DEHB) 0,900` (`F1-Makro 0,623`) verdi; `models/final` altında `E5` korundu. Kurulabilir hafif Mobil PWA (`src/cdt/mobile_ui.py`: `/manifest.webmanifest`, `/sw.js`, `/icon.svg`, istemci tarafı 1600px JPEG küçültme, dokunmatik manuel kutu seçimi, cihaz içi geçmiş) eklendi.
- 03.12.2026 (3. dalga — aşırı öğrenmeyi önleme ve 6'lı anti-overfitting denetimi): `yontem_kararlari.md` v4'e güncellendi; düşük kapasiteli `pca_lr` (`SafePCA`, `k<=12`), `nc_cosine` (`CosinePrototypeClassifier`, 0 hiperparametre) ve `rf_reg` (`max_depth<=3`, `min_samples_leaf>=3`, `max_samples=0.7`) modelleri ile `H14`, `F28–F30`, `E6` kolları ve `expected_calibration_error` eklendi (`H14` AUC `0,801 ± 0,037` MCC `0,460`; `F29` `0,797 ± 0,020` özgüllük `0,76`; `F28` `0,770 ± 0,025`; `F30` `0,638 ± 0,054`; `E6` `0,795 ± 0,024`). `scripts/anti_overfit_audit.py` (`docs/raporlar/overfit_denetimi.md`) ile 6'lı denetim tamamlandı: (1) En düşük Train–OOF açığı `F28` (`+0,097`), `F17` (`+0,099`, Brier `0,109`, ECE `0,087`) ve `F29` (`+0,102`) kollarında; (2) LPOCV'de `F17` `0,910`, `H13` `0,875`, `F26` `0,840`, `F29` (390 çift) `0,813`; (3) Cross-Session `20220103 ↔ 20220309`'da `K1` Yön B'de `0/5`'e düşerken `F28/F29/F30` Yön A'da `4–5/5`, Yön B'de `1–3/5` ile en dayanıklı kollar oldu; (4) 3 taze tohumda (`777/1337/2027`) `F17` `0,885`, `E5` `0,873`, `E4` `0,862` ve Double-Nested Seçici `0,788` (seçim iyimserliği `+0,113`); (5) `1176` çiftte gerçek kopya yok (`max cosine = 0,967 < 0,97`); (6) Tam boru hattı permütasyon testinde (`null=0,471–0,501`) sıfır veri sızıntısı doğrulandı. `models/final` altında `E5` korundu.
- 01.12.2026 (2. dalga — sızıntı/hata denetimi ve kamera dayanıklılığı): `yontem_kararlari.md` v3'e güncellendi (`P4` kenar koruyucu + kağıt zemin beyazlatma, `blur_lap_min: 8.0`, `A6` kamera bulanıklığı/JPEG artırması, `H13`, `F25–F27`, `E5`). `youden_threshold` içindeki `np.inf`/aşırı eşik hatası (`[0.15, 0.92]`) düzeltildi; `R1` klasik saat bulucu kenar gölge temizliği ve halka/konveks zarf skoruyla güncellendi (`49/49` tespit, ortalama IoU `0,853`, IoU ≥ 0,70 başarı `%93,9`). Koşular: `H13` AUC `0,817` (BA `0,754`, MCC `0,454`), `F26` AUC `0,815`, `F25` AUC `0,750`, `E5` AUC `0,890 ± 0,045` (BA `0,776`, MCC `0,561`); `@roi=R1` uçtan uca `H13@roi=R1` `0,765`. Kamera pertürbasyon stres testinde (`scripts/stress_test_model.py` → `docs/raporlar/stres_ve_sizinti_denetimi.md`) `E5`, `jpeg_q25` ve `blur_s2` altında `E4`'ten belirgin biçimde daha kararlı çıktığı için (`jpeg_q25`: `0,155` & `2/10` dönme → `0,034` & `0/10` dönme; 49/49 tam sayfa `ok`) `models/final` paketi `E5` olarak güncellendi (`cdt benchmark-cpu`: ort `731,5 ms`). `api.py` içine `lifespan` warmup, manuel `box` desteği ve `cok_bulanik` reddi eklendi.
- 01.12.2026: Literatür sentezi genişletildi (`docs/literatur/ileri_literatur_ve_yontemler.md`, `yontem_kararlari.md` v2). Açık saat çemberleri için konveks zarf iç-maske düzeltmesi + 8 yeni klinik geometrik öznitelik (`n_components==0`: 22/49 → 0/49), `A4`/`A5` ileri veri artırmaları, gruplu sızıntısız iç-CV, `Shrinkage LDA` / `L1` / `ElasticNet` / `SelectKBest` / `ExtraTrees` ve iç-CV Youden $J$ eşiği eklendi. Yeni deneyler koşuldu (`H8–H12`, `F14–F24`, `E3–E4`): **E4 (`H9|F17|F18|F22`) AUC 0,909 ± 0,029 (BA 0,790, MCC 0,587, özgüllük 0,66)**, **F17 (`DenseNet121+A4`) AUC 0,906 ± 0,036 (BA 0,776, MCC 0,532)**, **F24 (Sauvola ikili `P2`) AUC 0,797 ± 0,044**, **H10 (`A5+RF`) AUC 0,794 ± 0,056**. `E4` `models/final/` altına dışa aktarıldı; GPU'suz CPU sunucu API (`src/cdt/api.py`, `/mobile` PWA), `deploy/Dockerfile.cpu`, Flutter/RN istemci modülleri eklendi (`cdt benchmark-cpu`: ort 690,5 ms, status=ok).

- 18.11.2026: Bütün kollar koşuldu (R0). En iyi saat kolları F5 0,79, Y3 (tam sayfa) 0,78, F6 0,74, H4/H7 0,73; ana kollar H1/F1/Y2 0,63. **K1 0,945 ve K2 (saat maskeli sayfa) 0,74: hiçbir kol K1'i geçmiyor, hiçbiri K2'den anlamlı iyi değil → karar kuralı: "kısayol riski ayrıştırılamadı".** Yalnız 03.01.2022 oturumunda K1 0,913 (kısayol yalnız çekim günü değil). Danışman yönteminin tekrarı Y1a AUC 0,48; conf=0,25'te tümüne DEHB diyor. Permütasyon (basitleştirilmiş): H1 p=0,028, F5 p=0,003, F1 p=0,097. GPU kuyruğu bir kez sistem belleği azaldığı için durduruldu, yeniden başlatılıp tamamlandı. 3. rapor .docx/.pdf olarak üretildi.

- 17.11.2026 (uygulama): Görev 0–14'ün kodu yazıldı, 100'e yakın test geçiyor (`uv run pytest`). Gerçek veri: manifest 49 (39/10), bölmeler `splits_v1.csv` (sha256 f164dd5f…), her test fold'unda 2 sağlam.
  - **Bulgu (kısayol):** K1 (yalnızca sayfa parlaklık/renk/keskinlik istatistikleri, saati görmez) AUC 0,945 ± 0,035, dengeli doğruluk 0,88; K1s 0,949. Sayfa parlaklığının SD'si DEHB 57,5 ± 4,6, sağlam 68,6 ± 3,5. Saat kolları K1/K2'yi geçmeden "saatten öğreniyor" denemez.
  - Geçici R1 kutularıyla (doğruluğu ölçülmedi): H1 AUC 0,57, H4 0,63, H5 0,60, F1 0,78, F2 0,82, F3 0,75 — hepsi K1'in altında.
  - R1 ilk sürümde tüm sayfayı seçiyordu; `max_side_frac: 0.7` eklendi. Kalan koşular kullanıcının R0 kutularını bekliyor.
- 17.11.2026: Plan yazıldı. `2026-10-29-saat-cizimi-analizi.md` planının yerini alır (o planın Görev 1–3'ü, yani literatür ve yöntem seçimi tamamlandı).

- 03.12.2026: 4. ara rapor (`docs/raporlar/rapor4.md/.docx/.pdf`, 20 sayfa) tamamlandı. Abartılı ifadeler düzeltildi: hiçbir saat kolu K1'i geçmiyor, K2 farklarının %95 GA'sı sıfırı içeriyor, E4/E5 sonuçlar görülerek seçildi, E5 üyeleri oturumlar arası testte zayıf. `E5` paketi CPU Docker konteyneri olarak VPS'e (`degel-vps:/opt/cdt`, yalnız 127.0.0.1:8000) kuruldu; sentetik saatle sunucu ve yerel skor aynı (0,6752). Sunucuya veri fotoğrafı gönderilmedi. Dış erişim (HTTPS + kimlik doğrulama) açık iş. 141 test geçti.
- 03.12.2026 (açık işler, teslim 10.12): (1) rapor4'ü ~10-12 sayfaya indir ve okuyup düzelt; (2) telefondan dış erişim: alan adı + HTTPS + parola (onay bekliyor); (3) `runs/` ve `models/` yedeği; (4) danışmandan aynı koşullarda yeni veri, kimlik, yaş iste; (5) sunum ve soru hazırlığı. Özel depo: `tariktoplu/dehb-saat-cizimi`; VPS konteyneri API boyut sınırı düzeltmesiyle güncellendi.
