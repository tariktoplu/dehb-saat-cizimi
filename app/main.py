"""Saat çizimi karar destek arayüzü (Streamlit). Çalıştırma: uv run streamlit run app/main.py

Sistem tanı koymaz. Fotoğraf yalnızca bu bilgisayarda işlenir; hiçbir servise gönderilmez.
"""
from pathlib import Path
import sys
import tempfile

import cv2
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cdt.predict import DISCLAIMER, analyze  # noqa: E402

MODEL_DIR = ROOT / "models" / "final"
BAND_TEXT = {"dusuk": "Düşük", "belirsiz": "Belirsiz — uzman incelemesi önerilir", "yuksek": "Yüksek"}
REASONS = {"saat_bulunamadi": "Fotoğrafta saat çizimi bulunamadı.", "bos": "Kırpılan bölgede çizim yok.",
           "cok_koyu": "Görüntü çok koyu.", "cok_kucuk": "Saat bölgesi çok küçük."}

st.set_page_config(page_title="Saat Çizimi Karar Destek", layout="wide")
st.title("Saat Çizimi Analizi — Karar Destek Aracı")
st.warning(DISCLAIMER)

if not (MODEL_DIR / "meta.yaml").exists():
    st.error(f"Model bulunamadı: {MODEL_DIR}. Önce kazanan hat dışa aktarılmalı (cdt export).")
    st.stop()

up = st.file_uploader("Saat çizimi fotoğrafı yükleyin", type=["jpg", "jpeg", "png"])
demo = st.query_params.get("demo")
if demo and not up:  # sentetik test sayfası (gerçek çocuk verisi değil); ekran görüntüleri için
    sys.path.insert(0, str(ROOT))
    from tests.synthetic import make_clock, make_page
    import numpy as np
    st.info("Demo kipi: kodla üretilmiş sentetik bir test sayfası kullanılıyor.")
    img = np.full((1600, 1200, 3), 245, np.uint8) if demo == "bos" else make_page(make_clock(420, seed=5), seed=5)[0]
    path = Path(tempfile.mkstemp(suffix=".jpg")[1])
    cv2.imwrite(str(path), img)
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Yüklenen (sentetik) sayfa", width=300)
if up:
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
        f.write(up.getbuffer())
        path = Path(f.name)
if up or demo:
    with st.spinner("Analiz ediliyor…"):
        r = analyze(path, MODEL_DIR)
    path.unlink(missing_ok=True)
    c1, c2 = st.columns(2)
    if r.status != "ok":
        st.error("Analiz edilemedi: " + REASONS.get(r.reason, str(r.reason)))
        if r.crop is not None:
            c1.image(cv2.cvtColor(r.crop, cv2.COLOR_BGR2RGB), caption="Bulunan bölge")
    else:
        c1.image(cv2.cvtColor(r.crop, cv2.COLOR_BGR2RGB), caption="Bulunan saat bölgesi")
        c2.metric("Karar destek skoru", f"{r.prob:.2f}")
        c2.write(f"**Bant:** {BAND_TEXT[r.band]}")
        c2.caption("Skor, eğitim verisindeki DEHB tanılı çocukların çizimlerine benzerliği ifade eder; tanı değildir.")
        feats = pd.DataFrame({"öznitelik": [k.replace("geo_", "") for k in r.features],
                              "değer": [round(v, 3) for v in r.features.values()]})
        st.subheader("Çizim öznitelikleri")
        st.dataframe(feats, hide_index=True)
