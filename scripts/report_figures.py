"""Rapor şekilleri: mimari, akış, Gantt, denetim ve sonuç grafikleri. Çıktı: docs/raporlar/fig/*.png

Yalnızca toplu istatistik ve şema çizer; veri setindeki görüntüleri kullanmaz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "raporlar" / "fig"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
C = {"veri": "#dbe9f6", "islem": "#e6f2e1", "model": "#fdebd0", "kontrol": "#f6dada", "cikti": "#ece4f5"}


def box(ax, x, y, w, h, text, color, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1))


def mimari():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10), ax.set_ylim(0, 5.6), ax.axis("off")
    box(ax, 0.1, 4.3, 1.8, 0.9, "Telefon fotoğrafı\n(dataset/, değişmez)", C["veri"])
    box(ax, 2.2, 4.3, 1.8, 0.9, "Veri manifesti\nSHA-256 doğrulama", C["veri"])
    box(ax, 4.3, 4.3, 1.8, 0.9, "Bölme manifesti\n5-kat × 10 tekrar", C["veri"])
    box(ax, 0.1, 2.9, 1.8, 0.9, "Saat bölgesi\nR0 elle / R1 klasik\n/ R2 YOLO11", C["islem"])
    box(ax, 2.2, 2.9, 1.8, 0.9, "Ön işleme P0–P3\naydınlatma, CLAHE,\nSauvola, Canny", C["islem"])
    box(ax, 4.3, 2.9, 1.8, 0.9, "Veri artırma A0–A3\n(yalnız eğitim katı)", C["islem"])
    box(ax, 6.5, 4.3, 1.6, 0.9, "K: kontroller\n(kör sayfa, maske,\npermütasyon)", C["kontrol"])
    for k, (t, y) in enumerate([("H: el yapımı öznitelik\n+ LR/SVM/RF", 3.45), ("F: donmuş CNN\n+ LR/SVM/RF", 2.75),
                                ("T: ince ayar CNN", 2.05), ("Y: YOLO11\n(danışman yöntemi)", 1.35)]):
        box(ax, 6.5, y - 0.05, 1.6, 0.6, t, C["model"], 8)
    box(ax, 8.35, 2.4, 1.55, 1.0, "E: topluluk\n+ metrikler\n+ bootstrap GA", C["cikti"])
    box(ax, 8.35, 0.6, 1.55, 1.0, "Streamlit arayüzü\n(tanı koymaz)", C["cikti"])
    box(ax, 2.2, 0.6, 3.9, 1.0, "Deney koşucusu: configs/experiments.yaml → runs/<tarih>_<id>/\npredictions.csv, metrics.json, config.snapshot.yaml", C["cikti"], 8)
    for a in [(1.9, 4.75, 2.2, 4.75), (4.0, 4.75, 4.3, 4.75), (1.0, 4.3, 1.0, 3.8), (1.9, 3.35, 2.2, 3.35),
              (4.0, 3.35, 4.3, 3.35), (6.1, 3.35, 6.5, 3.4), (6.1, 3.2, 6.5, 2.7), (6.1, 3.1, 6.5, 2.0),
              (6.1, 3.0, 6.5, 1.3), (8.1, 2.9, 8.35, 2.9), (8.1, 4.75, 8.35, 3.4), (9.1, 2.4, 9.1, 1.6),
              (5.2, 4.3, 5.2, 3.8), (4.15, 1.6, 4.15, 2.9)]:
        arrow(ax, *a)
    ax.set_title("Şekil 1. Sistem mimarisi", fontsize=11)
    fig.savefig(FIG / "mimari.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def akis():
    fig, ax = plt.subplots(figsize=(6.2, 7.2))
    ax.set_xlim(0, 6), ax.set_ylim(0, 9.4), ax.axis("off")
    steps = [("Fotoğraf yüklenir (EXIF yönü uygulanır)", C["veri"]),
             ("Saat bulunur: YOLO11 → yoksa klasik bulucu", C["islem"]),
             ("Saat bulundu mu?", "#fff6d6"),
             ("Kare kırpma (%10 pay) + ön işleme", C["islem"]),
             ("Geçerli mi? (boş / çok koyu / çok küçük)", "#fff6d6"),
             ("Öznitelik çıkarımı (geo + doku / CNN)", C["model"]),
             ("Seçilen hat → olasılık + bant", C["model"]),
             ("Sonuç + uyarı metni gösterilir", C["cikti"])]
    y = 8.6
    ys = []
    for t, c in steps:
        box(ax, 0.6, y - 0.32, 3.8, 0.64, t, c, 8.5)
        ys.append(y)
        y -= 1.08
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(ax, 2.5, a - 0.32, 2.5, b + 0.32)
    for yy in (ys[2], ys[4]):
        box(ax, 4.75, yy - 0.3, 1.15, 0.6, "Hayır → \"analiz\nedilemedi\"", C["kontrol"], 7.5)
        arrow(ax, 4.4, yy, 4.75, yy)
    ax.set_title("Şekil 2. Tek fotoğraf analiz akışı", fontsize=11)
    fig.savefig(FIG / "akis.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def gantt():
    tasks = [("Literatür taraması (3 tur)", "2026-10-29", "2026-11-17", "tamam"),
             ("Yöntem kararları + plan", "2026-11-16", "2026-11-17", "tamam"),
             ("Altyapı, veri, bölme, ROI, ön işleme", "2026-11-17", "2026-11-17", "tamam"),
             ("Kontrol + H + F + Y + T kolları", "2026-11-17", "2026-11-18", "tamam"),
             ("3. rapor + sunum", "2026-11-18", "2026-11-20", "sürüyor"),
             ("Kısayol azaltma deneyleri", "2026-11-20", "2026-11-24", "planlı"),
             ("Ablasyon, topluluk, permütasyon", "2026-11-21", "2026-12-03", "planlı"),
             ("Açıklanabilirlik + hata analizi", "2026-12-01", "2026-12-05", "planlı"),
             ("Arayüz dışa aktarım + testler", "2026-12-03", "2026-12-07", "planlı"),
             ("4. rapor + sunum", "2026-12-06", "2026-12-11", "planlı")]
    col = {"tamam": "#7fb77e", "sürüyor": "#f2b84b", "planlı": "#9db8d9"}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (t, a, b, s) in enumerate(tasks[::-1]):
        a, b = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1)
        ax.barh(i, (b - a).days, left=a, color=col[s], edgecolor="#555", lw=0.5)
    for d, lab in [("2026-11-19", "3. rapor"), ("2026-12-10", "4. rapor")]:
        ax.axvline(pd.Timestamp(d), color="#c0392b", ls="--", lw=1)
        ax.text(pd.Timestamp(d), len(tasks) - 0.4, lab, color="#c0392b", fontsize=8, ha="center")
    ax.set_yticks(range(len(tasks)), [t[0] for t in tasks[::-1]], fontsize=8)
    ax.set_xlim(pd.Timestamp("2026-10-27"), pd.Timestamp("2026-12-13"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k) for k, v in col.items()], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    ax.set_title("Şekil 3. Güncellenmiş zaman çizelgesi", fontsize=11)
    fig.savefig(FIG / "gantt.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def denetim():
    runs = sorted((ROOT / "runs").glob("*_audit/blind_features.csv"))
    if not runs:
        return
    b = pd.read_csv(runs[-1]).merge(pd.read_csv(ROOT / "manifests/data_v1.csv")[["image_id", "label_name"]])
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
    for ax, (c, t) in zip(axs, [("bright_std", "Parlaklık SD"), ("bright_mean", "Parlaklık ort."), ("file_kb", "Dosya boyutu (KB)")]):
        data = [b.loc[b.label_name == k, c] for k in ("dehb", "saglam")]
        ax.boxplot(data, tick_labels=["DEHB (39)", "Sağlam (10)"], widths=0.5)
        ax.set_title(t, fontsize=9)
    fig.suptitle("Şekil 4. Sınıflara göre fotoğraf istatistikleri (saat içeriği değil)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "denetim.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def sonuc():
    p = ROOT / "runs" / "summary.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    t["ad"] = t["run"].str.split("_", n=1).str[1].str.replace("_splits_v1", "", regex=False)
    t = t[~t.ad.str.contains("@")].sort_values("auc")
    colors = [{"K": "#d98880", "H": "#82b366", "F": "#6c8ebf", "T": "#b85450", "Y": "#d6b656", "E": "#9673a6"}[k]
              for k in t.kol]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(t) + 1.2))
    ax.barh(t.ad, t.auc, xerr=t.auc_sd, color=colors, edgecolor="#444", lw=0.5, capsize=2)
    ax.axvline(0.5, color="#777", ls=":", lw=1)
    k1 = t.loc[t.ad == "K1", "auc"]
    if len(k1):
        ax.axvline(float(k1.iloc[0]), color="#c0392b", ls="--", lw=1)
        ax.text(float(k1.iloc[0]), len(t) - 0.5, " K1 (kör sayfa)", color="#c0392b", fontsize=7.5)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("ROC-AUC (tekrar ortalaması ± SD)")
    ax.set_title("Şekil 5. Kolların AUC karşılaştırması (R0 kırpma)", fontsize=10)
    fig.savefig(FIG / "sonuc_auc.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["mimari", "akis", "gantt", "denetim", "sonuc"]):
        globals()[f]()
    print(sorted(p.name for p in FIG.glob("*.png")))
