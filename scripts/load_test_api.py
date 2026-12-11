"""Yerel FastAPI sunucusuna sentetik sayfayla yük testi (gerçek veri fotoğrafı kullanılmaz).

Önce sunucuyu başlatın:  uv run uvicorn --factory cdt.api:create_app --port 8765
Sonra: uv run python scripts/load_test_api.py http://127.0.0.1:8765
Çıktı: docs/raporlar/yuk_testi.json
"""
from __future__ import annotations

import json
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.synthetic import make_clock, make_page  # noqa: E402

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
page, _ = make_page(make_clock(480, seed=3), seed=5, page_hw=(1600, 1200))
ok, buf = cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 85])
raw = buf.tobytes()


def one(_=None) -> tuple[float, int]:
    t = time.perf_counter()
    r = httpx.post(f"{base}/api/v1/analyze", files={"file": ("sayfa.jpg", raw, "image/jpeg")}, timeout=60)
    return (time.perf_counter() - t) * 1000, r.status_code


one()  # ısınma
seq = [one() for _ in range(30)]
res = {"payload_kb": round(len(raw) / 1024, 1), "sequential_ms": [round(x[0], 1) for x in seq],
       "sequential_status": sorted({x[1] for x in seq}), "concurrent": []}
for c in (1, 2, 4, 8):
    n = 8 * c
    t0 = time.perf_counter()
    with ThreadPoolExecutor(c) as ex:
        out = list(ex.map(one, range(n)))
    wall = time.perf_counter() - t0
    lat = sorted(x[0] for x in out)
    res["concurrent"].append({"concurrency": c, "n": n, "rps": round(n / wall, 2), "p50_ms": round(st.median(lat), 1),
                              "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 1),
                              "errors": sum(1 for x in out if x[1] != 200)})
import base64
import numpy as np


def enc(img, q=85):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def post(name, content, **kw):
    r = httpx.post(f"{base}/api/v1/analyze", files={"file": (name, content, "image/jpeg")}, timeout=60, **kw)
    try:
        j = r.json()
    except Exception:
        j = {}
    return {"http": r.status_code, "status": j.get("status"), "reason": j.get("reason"), "prob": j.get("prob"),
            "band": j.get("band"), "detail": j.get("detail")}


blank = np.full((1600, 1200, 3), 245, np.uint8)
dark = (page * 0.08).astype(np.uint8)
blur = cv2.GaussianBlur(page, (0, 0), 18)
sc = {
    "Geçerli sentetik sayfa": post("a.jpg", raw),
    "Boş beyaz sayfa": post("b.jpg", enc(blank)),
    "Karanlık görüntü": post("c.jpg", enc(dark)),
    "Aşırı odak kaybı (σ=18)": post("d.jpg", enc(blur)),
    "Görüntü olmayan dosya": post("e.jpg", b"bu bir resim degil"),
    "Boş dosya": post("f.jpg", b""),
    "12 MB üstü dosya": post("g.jpg", b"\0" * (12 * 1024 * 1024 + 10)),
}
r = httpx.post(f"{base}/api/v1/analyze", data={"box": "2,0.5,0.2,0.2"}, files={"file": ("h.jpg", raw, "image/jpeg")}, timeout=60)
sc["Geçersiz kutu parametresi"] = {"http": r.status_code, "status": None, "reason": None, "prob": None, "band": None, "detail": r.json().get("detail")}
r = httpx.post(f"{base}/api/v1/analyze", json={"image_base64": base64.b64encode(raw).decode(), "return_images": False}, timeout=60)
j = r.json(); sc["JSON (base64) gövdesi"] = {"http": r.status_code, "status": j.get("status"), "reason": j.get("reason"), "prob": j.get("prob"), "band": j.get("band"), "detail": None}
res["scenarios"] = sc
(ROOT / "docs/raporlar/yuk_testi.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res["concurrent"], indent=1), "seq median", st.median(res["sequential_ms"]))
