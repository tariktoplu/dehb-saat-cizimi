"""GPU'suz sunucu için FastAPI REST API ve mobil uyumlu PWA arayüzü.

Sistem tanı koymaz; uzman değerlendirmesini destekleyen karar destek skorunu üretir.
Fotoğraflar yalnızca bellekte işlenir, sunucu diskine kaydedilmez.
"""
from __future__ import annotations

import asyncio
import hmac
from contextlib import asynccontextmanager
import base64
import io
import os
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from cdt.config import ROOT
from cdt.mobile_ui import ICON_SVG, MANIFEST_JSON, MOBILE_HTML, SW_JS, icon_png
from cdt.predict import DISCLAIMER, analyze, warmup_model

BAND_TEXT = {
    "dusuk": "Düşük risk örüntüsü",
    "belirsiz": "Belirsiz — uzman incelemesi önerilir",
    "yuksek": "Yüksek risk örüntüsü",
}
REASONS = {
    "saat_bulunamadi": "Fotoğrafta saat çizimi bulunamadı.",
    "bos": "Kırpılan bölgede çizim izi yetersiz.",
    "cok_koyu": "Görüntü çok koyu veya aşırı karalanmış.",
    "cok_kucuk": "Tespit edilen saat bölgesi çok küçük.",
    "cok_bulanik": "Fotoğraf çok bulanık; lütfen netleştirerek tekrar çekin.",
}


# Kaynak tüketme sınırları: veri setindeki fotoğraflar ~5 MB ve 13 MP'dir.
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_BODY_BYTES = MAX_UPLOAD_BYTES * 4 // 3 + 64 * 1024  # base64 payı
MAX_PIXELS = 40_000_000


def _too_large() -> HTTPException:
    return HTTPException(status_code=413, detail="Görüntü çok büyük (en fazla 12 MB ve 40 megapiksel).")


def get_model_dir() -> Path:
    return Path(os.environ.get("CDT_MODEL_DIR", str(ROOT / "models" / "final")))


def decode_image_bytes(raw: bytes) -> np.ndarray:
    """Ham JPEG/PNG baytlarını EXIF yönünü uygulayarak BGR NumPy dizisine çevirir (diske yazmaz)."""
    try:
        pil_img = Image.open(io.BytesIO(raw))  # yalnız başlığı okur
        if pil_img.width * pil_img.height > MAX_PIXELS:
            raise _too_large()
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise _too_large() from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz görüntü dosyası: {exc}") from exc


def encode_jpeg_base64(bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def create_app() -> FastAPI:
    threads = int(os.environ.get("CDT_CPU_THREADS", "2"))
    try:
        torch.set_num_threads(max(1, threads))
    except RuntimeError:
        pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        warmup_model(get_model_dir())
        yield

    app = FastAPI(
        title="CDT Saat Çizimi Karar Destek API",
        version="2.1.0",
        description="Ekran kartsız (CPU) sunucu ve mobil istemciler için saat çizimi analiz servisi. Tanı koymaz.",
        lifespan=lifespan,
    )
    analyze_slot = asyncio.Semaphore(1)  # aynı anda tek çözme + çıkarım (bellek sınırı)

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        length = request.headers.get("content-length")
        tok = os.environ.get("CDT_ACCESS_TOKEN")
        if tok and request.url.path == "/api/v1/analyze":
            sent = request.headers.get("x-access-token", "")
            if not hmac.compare_digest(sent.encode(), tok.encode()):
                return JSONResponse({"detail": "Erişim kodu gerekli veya hatalı."}, status_code=401)
        if request.method == "POST":
            if length is None or not length.isdigit():
                return JSONResponse({"detail": "Content-Length gerekli."}, status_code=411)
            if int(length) > MAX_BODY_BYTES:
                return JSONResponse({"detail": _too_large().detail}, status_code=413)
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health")
    def health():
        mdir = get_model_dir()
        meta_path = mdir / "meta.yaml"
        loaded = meta_path.exists() and (mdir / "pipeline.joblib").exists()
        exp_id = None
        if loaded:
            exp_id = yaml.safe_load(meta_path.read_text(encoding="utf-8")).get("exp_id")
        return {
            "status": "ok",
            "device": "cpu",
            "cpu_threads": torch.get_num_threads(),
            "model_loaded": loaded,
            "exp_id": exp_id,
        }

    @app.get("/api/v1/model-info")
    def model_info():
        mdir = get_model_dir()
        meta_path = mdir / "meta.yaml"
        if not meta_path.exists():
            raise HTTPException(status_code=503, detail="Dışa aktarılmış model bulunamadı (cdt export çalıştırın).")
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        return {
            "model": meta,
            "band_thresholds": {"dusuk_lt": 0.4, "belirsiz": [0.4, 0.6], "yuksek_gt": 0.6},
            "disclaimer": DISCLAIMER,
        }

    @app.post("/api/v1/analyze")
    async def analyze_endpoint(
        request: Request,
        file: UploadFile | None = File(default=None),
        detector: Literal["classic", "auto"] = Form(default="classic"),
        tta: bool = Form(default=False),
        return_images: bool = Form(default=True),
        box: str | None = Form(default=None),
    ):
        mdir = get_model_dir()
        if not (mdir / "meta.yaml").exists() or not (mdir / "pipeline.joblib").exists():
            raise HTTPException(status_code=503, detail="Model hazır değil (models/final eksik).")

        raw: bytes | None = None
        user_box = None
        ct = request.headers.get("content-type", "")
        if "application/json" in ct:
            body = await request.json()
            b64 = body.get("image_base64", "")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            if not b64:
                raise HTTPException(status_code=400, detail="image_base64 alanı boş.")
            try:
                raw = base64.b64decode(b64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Base64 çözülemedi: {exc}") from exc
            detector = body.get("detector", detector)
            tta = bool(body.get("tta", tta))
            return_images = bool(body.get("return_images", return_images))
            if body.get("box") is not None:
                user_box = tuple(float(v) for v in body["box"])
        elif file is not None:
            raw = await file.read(MAX_UPLOAD_BYTES + 1)
            if box:
                try:
                    user_box = tuple(float(v) for v in box.split(","))
                except Exception as exc:
                    raise HTTPException(status_code=400, detail="box biçimi 'xc,yc,w,h' olmalı.") from exc
        else:
            raise HTTPException(status_code=400, detail="file (multipart) veya image_base64 (JSON) gönderilmelidir.")

        if user_box is not None and (len(user_box) != 4 or any(not (0.0 <= v <= 1.0) for v in user_box)):
            raise HTTPException(status_code=400, detail="box değerleri 0–1 arasında 4 sayı olmalıdır.")

        if not raw:
            raise HTTPException(status_code=400, detail="Boş görüntü verisi.")

        if len(raw) > MAX_UPLOAD_BYTES:
            raise _too_large()

        async with analyze_slot:
            bgr = await run_in_threadpool(decode_image_bytes, raw)
            res = await run_in_threadpool(analyze, bgr, mdir, detector_mode=detector, use_tta=tta,
                                          user_box=user_box)
        clean_feats = {
            k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 4))
            for k, v in res.features.items()
        }
        crop_b64 = encode_jpeg_base64(res.crop) if (return_images and res.crop is not None) else None
        return {
            "status": res.status,
            "reason": res.reason,
            "reason_text": REASONS.get(res.reason, res.reason) if res.reason else None,
            "prob": None if res.prob is None else round(float(res.prob), 4),
            "threshold": res.threshold,
            "band": res.band,
            "band_text": BAND_TEXT.get(res.band) if res.band else None,
            "detector_used": res.detector_used,
            "box": list(res.box) if res.box is not None else None,
            "features": clean_feats,
            "feature_summary": res.feature_summary,
            "crop_base64": crop_b64,
            "inference_ms": res.inference_ms,
            "disclaimer": res.disclaimer,
        }

    @app.get("/", response_class=HTMLResponse)
    @app.get("/mobile", response_class=HTMLResponse)
    def mobile_pwa():
        return MOBILE_HTML

    @app.get("/manifest.webmanifest")
    def webmanifest():
        return JSONResponse(MANIFEST_JSON, media_type="application/manifest+json")

    @app.get("/sw.js")
    def service_worker():
        return Response(SW_JS, media_type="application/javascript")

    @app.get("/icon-192.png")
    def pwa_icon_192():
        return Response(icon_png(192), media_type="image/png")

    @app.get("/icon-512.png")
    def pwa_icon_512():
        return Response(icon_png(512), media_type="image/png")

    @app.get("/icon.svg")
    def pwa_icon():
        return Response(ICON_SVG, media_type="image/svg+xml")

    return app


app = create_app()
