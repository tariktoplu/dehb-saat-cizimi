"""Streamlit arayüzünün sentetik demo ekran görüntüleri (sistem Chrome'u ile)."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
port = sys.argv[1] if len(sys.argv) > 1 else "8599"
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/sbin/google-chrome-stable", headless=True)
    pg = b.new_page(viewport={"width": 1280, "height": 1500})
    for mode, wait_text in [("1", "Çizim öznitelikleri"), ("bos", "Analiz edilemedi")]:
        pg.goto(f"http://localhost:{port}/?demo={mode}")
        pg.get_by_text(wait_text).first.wait_for(state="visible", timeout=180000)
        pg.locator("text=Analiz ediliyor").first.wait_for(state="detached", timeout=180000)
        pg.wait_for_timeout(3000)
        pg.screenshot(path=str(ROOT / "docs/raporlar/fig" / f"arayuz_{mode}.png"), full_page=True)
        print("ok", mode)
    b.close()
