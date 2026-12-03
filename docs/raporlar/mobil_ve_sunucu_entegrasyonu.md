# GPU'suz Sunucu Kurulumu ve Mobil Uygulama Entegrasyonu Rehberi

**Tarih:** 01.12.2026  
**Aktif İhraç Paketi (`models/final`):** `E5` (`H13|F17|F25|F26` kamera/JPEG dayanıklı yumuşak oylama topluluğu; CPU çıkarım ort. **731,5 ms**, `min=724,6 ms`, `maks=741,3 ms`, 5 tekrar, `status=ok`).
**Kapsam:** Ekran kartsız (yalnızca CPU, RAM ve depolama içeren) sunucuda karar destek servisinin çalıştırılması ve mobil uygulama (PWA / Flutter / React Native) ile entegrasyon.

> **Önemli Uyarı:** Bu sistem tanı koymaz. Üretilen skor ve bantlar yalnızca uzman değerlendirmesini destekleyen karar destek çıktısıdır. Ham çocuk çizimi fotoğrafları sunucu diskinde saklanmaz; bellekte işlenip yanıt döndürülür.

---

## 1. Mimari Özet (GPU'suz Sunucu Optimizasyonu)

```
Mobil Kamera / Uygulama (Flutter, React Native veya Mobil PWA)
        │  POST /api/v1/analyze (multipart/form-data veya JSON base64)
        ▼
FastAPI + Uvicorn (CPU-Only Sunucu, 2 vCPU / ≥1.5 GB RAM; `lifespan` açılışında `warmup_model` ile soğuk başlangıç önlenir)
  ├── 1. Bellek içi EXIF yön düzeltme (PIL.ImageOps.exif_transpose)
  ├── 2. Klasik Saat Bulucu (R1, ortalama IoU=0,853, başarı %93,9) veya istemciden isteğe bağlı manuel `box`
  ├── 3. Kalite reddi (`cok_koyu`, `cok_kucuk`, `bos`, `cok_bulanik` / `blur_lap_min: 8.0`) + ön işleme (`P1`, `P2`, `P4` zemin beyazlatma)
  ├── 4. Paralel / Paylaşımlı Öznitelik Çıkarımı:
  │      ├── Donmuş CNN gövdesi (torch.inference_mode, paylaşımlı önbellek)
  │      └── 30 Geometrik + Doku (GLCM/LBP/Gabor/HOG) el yapımı öznitelik
  ├── 5. Scikit-learn Sınıflandırıcı / Yumuşak Oylama Topluluğu (<1 ms)
  └── 6. JSON Yanıt (olasılık, risk bandı, kırpılmış saat base64, öznitelikler, uyarı)
```

---

## 2. Sunucu Kurulumu ve Çalıştırma

### Seçenek A: Doğrudan `uv` / `systemd` ile Linux Sunucu
1. Bağımlılıkları kurun ve modeli dışa aktarın:
   ```bash
   uv sync
   uv run cdt export <KAZANAN_DENEY_ID>
   uv run cdt benchmark-cpu
   ```
2. API sunucusunu başlatın:
   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 uv run cdt serve 0.0.0.0 8000 1
   ```
3. Kalıcı servis için `deploy/cdt-api.service` dosyasını `/etc/systemd/system/cdt-api.service` konumuna kopyalayıp etkinleştirin:
   ```bash
   sudo cp deploy/cdt-api.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now cdt-api
   ```

### Seçenek B: Docker (CPU-Only İmaj)
CUDA bağımlılıkları olmadan yalnızca CPU PyTorch ile çalışır:
```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

---

## 3. REST API Uç Noktaları

### `GET /api/v1/health`
Sunucu durumunu, CPU iş parçacığı sayısını ve yüklü model kimliğini döndürür.

### `GET /api/v1/model-info`
Model metadata bilgilerini, risk bandı eşiklerini (`<0.40` düşük, `0.40–0.60` belirsiz, `>0.60` yüksek) ve tanı koymama uyarısını döndürür.

### `POST /api/v1/analyze`
- **Girdi 1 (`multipart/form-data`):** `file` (JPEG/PNG), `detector` (`classic` | `auto`), `tta` (`true` | `false`), `return_images` (`true` | `false`), isteğe bağlı `box` (`"xc,yc,w,h"` normalize saat kutusu; verilirse `detector_used: "user_box"`).
- **Girdi 2 (`application/json`):** `{"image_base64": "...", "detector": "classic", "tta": false, "return_images": true, "box": [0.5, 0.5, 0.4, 0.4]}`.
- **Hata/Ret Nedenleri (`status: "analiz_edilemedi"`):** `saat_bulunamadi`, `cok_koyu`, `cok_kucuk`, `bos`, `cok_bulanik`.
- **Çıktı (JSON):**
  ```json
  {
    "status": "ok",
    "reason": null,
    "prob": 0.42,
    "threshold": 0.5,
    "band": "belirsiz",
    "band_text": "Belirsiz — uzman incelemesi önerilir",
    "detector_used": "classic",
    "box": [0.51, 0.48, 0.36, 0.34],
    "feature_summary": [
      {"key": "outer_circularity", "label": "Dış çember daireselliği", "value": 0.84},
      {"key": "n_components", "label": "İç bileşen sayısı (rakam vekili)", "value": 12.0}
    ],
    "crop_base64": "<base64-jpeg>",
    "inference_ms": 145.2,
    "disclaimer": "Bu araç tanı koymaz..."
  }
  ```

### `GET /mobile` (Hafif Kurulabilir Mobil PWA — `src/cdt/mobile_ui.py`)
Herhangi bir mağaza/derleme adımı gerektirmeden telefon tarayıcısından (`http://<sunucu-ip>:8000/mobile`) açılıp **"Ana Ekrana Ekle"** ile uygulama gibi kurulabilen, harici JS/CSS bağımlılığı olmayan (~13 KB) mobil arayüz:
- **PWA Uç Noktaları:** `GET /manifest.webmanifest`, `GET /sw.js` (yalnızca kabuk önbelleği; `/api/` ve fotoğraflar önbelleklenmez), `GET /icon.svg`.
- **İstemci Tarafı 1600 px JPEG Küçültme:** 4–5 MB telefon fotoğraflarını gönderim öncesi `<canvas>` ile ~200 KB'a küçültür.
- **Basit Akış:** Ayrı **Kamera** ve **Galeri** düğmeleri, canlı sunucu/model durumu (`/api/v1/health`), isteğe bağlı parmakla manuel saat kutusu seçimi (`box`), renkli risk bandı, kırpılmış saat önizlemesi, geometrik özet ve fotoğraf saklamayan cihaz içi son 10 analiz geçmişi (`localStorage`).

---

## 4. Mobil İstemci Entegrasyonu

- **Flutter:** `mobile/flutter_client/cdt_api_client.dart` içindeki `CdtApiClient.analyzeImage(file)` sınıfını kullanın.
- **React Native / Expo:** `mobile/react_native_client/cdtApiClient.ts` içindeki `analyzeClockPhoto(baseUrl, uri)` fonksiyonunu kullanın.
- **Güvenlik Notu:** Üretim ortamında sunucu önüne HTTPS sonlandırmalı bir reverse proxy (Nginx / Caddy) konulması ve API erişiminin kurum içi ağ veya token doğrulamasıyla sınırlandırılması önerilir.
