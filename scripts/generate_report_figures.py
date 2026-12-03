"""Rapor için birleşik yerel metrik CSV'si ve 300 DPI Türkçe görselleştirmeler üretir.

Tüm sayılar doğrudan runs/*_splits_v1/predictions.csv ve docs/raporlar/*.md dosyalarından okunur;
ham görüntüler açılmaz.
"""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from cdt.config import ROOT
from cdt.metrics import compute_metrics, expected_calibration_error

FIG_DIR = ROOT / "docs" / "raporlar" / "fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _latest_pred(exp_id: str) -> pd.DataFrame | None:
    cands = sorted((ROOT / "runs").glob(f"*_{exp_id}_splits_v1"))
    if not cands:
        return None
    p = cands[-1] / "predictions.csv"
    return pd.read_csv(p) if p.exists() else None


def _export_consolidated_csv() -> pd.DataFrame:
    arms = [
        "K0", "K1", "K1s", "K2",
        "H1", "H4", "H5", "H7", "H9", "H10", "H11", "H13", "H14", "H15",
        "F1", "F2", "F5", "F6", "F14", "F17", "F18", "F22", "F24", "F25", "F26", "F28", "F29", "F30", "F31", "F32", "F33",
        "Y1a", "Y1b", "Y2", "Y3", "T1",
        "E1", "E2", "E3", "E4", "E5", "E6", "E7",
    ]
    rows = []
    for eid in arms:
        pred = _latest_pred(eid)
        if pred is None:
            continue
        ms = [compute_metrics(g["y_true"], g["y_prob"]) for _, g in pred.groupby("repeat")]
        ece = float(np.mean([expected_calibration_error(g["y_true"], g["y_prob"], n_bins=5) for _, g in pred.groupby("repeat")]))
        avg = lambda k: float(np.mean([m[k] for m in ms]))
        sd = lambda k: float(np.std([m[k] for m in ms], ddof=1)) if len(ms) > 1 else 0.0
        mp = pred.groupby("image_id").agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
        m49 = compute_metrics(mp["y_true"], mp["y_prob"])
        rows.append({
            "kol": eid,
            "tekrar": len(ms),
            "auc": round(avg("auc"), 4),
            "auc_sd": round(sd("auc"), 4),
            "bal_acc": round(avg("bal_acc"), 4),
            "mcc": round(avg("mcc"), 4),
            "f1_dehb": round(avg("f1_dehb"), 4),
            "f1_macro": round(avg("f1_macro"), 4),
            "sensitivity": round(avg("sensitivity"), 4),
            "specificity": round(avg("specificity"), 4),
            "brier": round(avg("brier"), 4),
            "ece_5bin": round(ece, 4),
            "ort_tn": round(avg("tn"), 2),
            "ort_fp": round(avg("fp"), 2),
            "ort_fn": round(avg("fn"), 2),
            "ort_tp": round(avg("tp"), 2),
            "top49_tn": m49["tn"],
            "top49_fp": m49["fp"],
            "top49_fn": m49["fn"],
            "top49_tp": m49["tp"],
            "top49_f1_dehb": round(m49["f1_dehb"], 4),
            "top49_f1_macro": round(m49["f1_macro"], 4),
        })
    df = pd.DataFrame(rows)
    out_csv = ROOT / "docs" / "raporlar" / "tum_metrikler_ozeti.csv"
    df.to_csv(out_csv, index=False)
    print(f"→ {out_csv} ({len(df)} kol)")
    return df


def _fig1_model_comparison(df: pd.DataFrame) -> Path:
    order = ["K0", "Y1a", "F1", "Y2", "H1", "K2", "F28", "E7", "E6", "F24", "F29", "H14", "H13", "F26", "E5", "F17", "E4", "K1"]
    sub = df.set_index("kol").loc[[c for c in order if c in set(df["kol"])]].reset_index()

    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=300)
    y = np.arange(len(sub))
    h = 0.27
    ax.barh(y + h, sub["auc"], height=h, xerr=sub["auc_sd"], color="#2563eb", alpha=0.92,
            label="ROC-AUC (ort ± SS)", capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "#1e3a8a"})
    ax.barh(y, sub["f1_macro"], height=h, color="#0ea5e9", alpha=0.90, label="F1-Makro")
    ax.barh(y - h, sub["mcc"], height=h, color="#10b981", alpha=0.88, label="MCC")

    # E5 satırını hafifçe vurgula
    if "E5" in list(sub["kol"]):
        idx_e5 = list(sub["kol"]).index("E5")
        ax.axhspan(idx_e5 - 0.45, idx_e5 + 0.45, color="#fef3c7", alpha=0.55, zorder=0)

    ax.axvline(0.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    for i, r in sub.iterrows():
        ax.text(min(r["auc"] + r["auc_sd"] + 0.015, 1.01), i + h, f"{r['auc']:.3f}", va="center", fontsize=7.5, color="#1e3a8a")
        ax.text(max(r["f1_macro"], 0.0) + 0.012, i, f"{r['f1_macro']:.3f}", va="center", fontsize=7.2, color="#0369a1")

    labels = [f"{k} ★" if k == "E5" else k for k in sub["kol"]]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, fontweight="medium")
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Skor (tekrarlı 5-katlı dış CV ortalaması)", fontsize=10)
    ax.set_title("Model Kollarının Karşılaştırması: ROC-AUC, F1-Makro ve MCC\n(★ E5: GPU'suz sunucu ve mobil PWA için seçilen üretim paketi)", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "fig_model_karsilastirma_auc_f1.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig2_roc_curves(df: pd.DataFrame) -> Path:
    specs = [
        ("E4", "E4 (H9|F17|F18|F22)", "#1d4ed8", "-", 2.3),
        ("E5", "E5 — Üretim Paketi (H13|F17|F25|F26)", "#ea580c", "-", 2.5),
        ("F17", "F17 (DenseNet121 + A4)", "#0284c7", "--", 1.8),
        ("H14", "H14 (El yapımı rf_reg + A6)", "#059669", "-", 1.8),
        ("F24", "F24 (Sauvola ikili P2, parlaklıksız)", "#7c3aed", "-.", 1.7),
        ("F29", "F29 (0-parametre nc_cosine)", "#0d9488", ":", 1.8),
        ("H1", "H1 (İlk temel el yapımı)", "#64748b", "--", 1.4),
        ("F1", "F1 (İlk temel ResNet50)", "#94a3b8", ":", 1.4),
        ("K1", "K1 (Kör sayfa istatistiği — kısayol)", "#dc2626", "--", 1.5),
    ]
    auc_map = dict(zip(df["kol"], df["auc"]))
    fig, ax = plt.subplots(figsize=(7.8, 6.4), dpi=300)
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", linewidth=1.1, label="Şans çizgisi (AUC = 0.500)")

    for eid, name, col, ls, lw in specs:
        pred = _latest_pred(eid)
        if pred is None:
            continue
        mp = pred.groupby("image_id").agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
        fpr, tpr, _ = roc_curve(mp["y_true"], mp["y_prob"])
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{name} (AUC={auc_map.get(eid, 0):.3f})")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Yanlış Pozitif Oranı (1 − Özgüllük)", fontsize=10)
    ax.set_ylabel("Doğru Pozitif Oranı (Duyarlılık)", fontsize=10)
    ax.set_title("ROC Eğrileri (49 Görüntü Tekrar-Ortalaması OOF Olasılıkları)", fontsize=11.5, fontweight="bold")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)
    fig.tight_layout()
    out = FIG_DIR / "fig_roc_egrileri.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig3_confusion_matrices(df: pd.DataFrame) -> Path:
    panels = [
        ("K0", "K0 (Çoğunluk Sınıfı Referansı)"),
        ("F17", "F17 (En Güçlü Tekil Kol)"),
        ("E4", "E4 (En Yüksek OOF Skoru)"),
        ("E5", "E5 (Seçilen Mobil/Sunucu Paketi ★)"),
    ]
    row_map = df.set_index("kol").to_dict(orient="index")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.8), dpi=300)
    for ax, (eid, title) in zip(axes.ravel(), panels):
        r = row_map[eid]
        cm49 = np.array([[int(r["top49_tn"]), int(r["top49_fp"])],
                         [int(r["top49_fn"]), int(r["top49_tp"])]])
        cm_avg = np.array([[r["ort_tn"], r["ort_fp"]],
                           [r["ort_fn"], r["ort_tp"]]])
        ax.imshow(cm49, cmap="Blues", vmin=0, vmax=39)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Tahmin: Sağlam", "Tahmin: DEHB"], fontsize=9)
        ax.set_yticklabels(["Gerçek: Sağlam", "Gerçek: DEHB"], fontsize=9)
        for i in range(2):
            for j in range(2):
                val = cm49[i, j]
                color = "white" if val > 22 else "#0f172a"
                ax.text(j, i, f"{val}\n(ort. {cm_avg[i, j]:.1f})", ha="center", va="center",
                        fontsize=10.5, fontweight="bold", color=color)
        ax.set_title(
            f"{title}\nF1(DEHB)={r['f1_dehb']:.3f} · F1-Makro={r['f1_macro']:.3f} · MCC={r['mcc']:.3f}",
            fontsize=9.5, fontweight="bold", pad=8,
        )
    fig.suptitle("Karışıklık Matrisleri (Üst: 49-Görüntü OOF · Parantez: 10 Tekrar Ortalaması)",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "fig_karisiklik_matrisleri.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _parse_md_table(md_text: str, heading_substr: str) -> list[list[str]]:
    pos = md_text.find(heading_substr)
    if pos == -1:
        return []
    lines = md_text[pos:].splitlines()
    rows = []
    in_tbl = False
    for ln in lines[1:]:
        if ln.startswith("|"):
            in_tbl = True
            parts = [c.strip().strip("`*") for c in ln.strip().strip("|").split("|")]
            if all(set(p) <= {"-", ":"} for p in parts):
                continue
            rows.append(parts)
        elif in_tbl:
            break
    return rows[1:] if len(rows) > 1 else []


def _fig4_train_vs_test() -> Path:
    md = (ROOT / "docs" / "raporlar" / "overfit_denetimi.md").read_text(encoding="utf-8")
    rows = _parse_md_table(md, "## 1. Genelleme Açığı")
    data = []
    for r in rows:
        if r[1] == "—":
            continue
        data.append((r[0], float(r[1]), float(r[2]), float(r[3])))
    data.sort(key=lambda x: x[3], reverse=True)

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=300)
    y = np.arange(len(data))
    names = [d[0] for d in data]
    tr = [d[1] for d in data]
    te = [d[2] for d in data]
    gaps = [d[3] for d in data]

    for i in range(len(data)):
        ax.plot([te[i], tr[i]], [i, i], color="#94a3b8", linewidth=2.2, zorder=1)
        ax.text(tr[i] + 0.012, i, f"Açık: {gaps[i]:+.3f}", va="center", fontsize=8.5,
                color="#b91c1c" if gaps[i] > 0.25 else ("#15803d" if gaps[i] <= 0.11 else "#334155"),
                fontweight="bold" if gaps[i] <= 0.11 else "normal")
    ax.scatter(tr, y, color="#ef4444", s=70, zorder=3, label="Train AUC (orijinal eğitim katı)")
    ax.scatter(te, y, color="#2563eb", s=70, zorder=3, label="OOF Test AUC (dış doğrulama)")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="medium")
    ax.set_xlim(0.55, 1.15)
    ax.set_xlabel("ROC-AUC", fontsize=10)
    ax.set_title("Aşırı Öğrenme Analizi: Train AUC vs. Dış OOF Test AUC Açığı", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    fig.tight_layout()
    out = FIG_DIR / "fig_train_vs_test_overfit.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig5_camera_robustness() -> Path:
    md = (ROOT / "docs" / "raporlar" / "stres_ve_sizinti_denetimi.md").read_text(encoding="utf-8")
    rows = _parse_md_table(md, "## 1. Kamera Pertürbasyon Dayanıklılığı")
    labels_tr = {
        "dark_0.55x": "Karanlık\n(0.55×)",
        "bright_1.35x": "Parlak\n(1.35×)",
        "blur_s2": "Odak Bulanıklığı\n(σ=2)",
        "rot_8deg": "Döndürme\n(+8°)",
        "jpeg_q25": "JPEG Sıkıştırma\n(Q=25)",
    }
    names = [labels_tr.get(r[0], r[0]) for r in rows]
    e4_m = [float(r[1]) for r in rows]
    e4_fl = [r[3] for r in rows]
    e5_m = [float(r[4]) for r in rows]
    e5_fl = [r[6] for r in rows]

    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=300)
    x = np.arange(len(names))
    w = 0.35
    b1 = ax.bar(x - w / 2, e4_m, width=w, color="#64748b", label="E4 (A4/A5 topluluğu)")
    b2 = ax.bar(x + w / 2, e5_m, width=w, color="#ea580c", label="E5 ★ (P4 + A6 kamera dayanıklı)")

    for rect, fl in zip(b1, e4_fl):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.004,
                f"{rect.get_height():.3f}\n({fl})", ha="center", va="bottom", fontsize=7.8,
                color="#b91c1c" if not fl.startswith("0/") else "#334155", fontweight="bold" if not fl.startswith("0/") else "normal")
    for rect, fl in zip(b2, e5_fl):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.004,
                f"{rect.get_height():.3f}\n({fl})", ha="center", va="bottom", fontsize=7.8, color="#9a3412", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, max(e4_m + e5_m) * 1.28)
    ax.set_ylabel("Ortalama Olasılık Kayması |Δp| (düşük = daha kararlı)", fontsize=9.5)
    ax.set_title("Kamera Pertürbasyon Stres Testi: E4 vs. E5 (Parantez: Etiket Dönmesi / 10)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    fig.tight_layout()
    out = FIG_DIR / "fig_kamera_dayaniklilik_e4_vs_e5.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig6_cross_session_and_fresh_seeds(df: pd.DataFrame) -> Path:
    md = (ROOT / "docs" / "raporlar" / "overfit_denetimi.md").read_text(encoding="utf-8")
    cs_rows = _parse_md_table(md, "## 3. Oturumlar Arası")
    fs_rows = _parse_md_table(md, "### 4a. 3 Taze Tohum")

    def _pct(txt: str) -> float:
        m = re.search(r"%(\d+)", txt)
        return float(m.group(1)) if m else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)

    # Sol panel: Cross-Session
    cs_names = [r[0] for r in cs_rows]
    ya = [_pct(r[1]) for r in cs_rows]
    yb = [_pct(r[3]) for r in cs_rows]
    x1 = np.arange(len(cs_names))
    w = 0.36
    ax1.bar(x1 - w / 2, ya, width=w, color="#2563eb", label="Yön A: 20220103 → 20220309")
    ax1.bar(x1 + w / 2, yb, width=w, color="#10b981", label="Yön B: 20220309 → 20220103")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cs_names, fontsize=8.5)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Görünmemiş Oturum Özgüllüğü (%)", fontsize=9.5)
    ax1.set_title("Oturumlar Arası (Cross-Session) Özgüllük", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)

    # Sağ panel: splits_v1 vs 3 Taze Tohum
    auc_v1 = dict(zip(df["kol"], df["auc"]))
    fs_names, v1_vals, fs_vals, fs_sds = [], [], [], []
    for r in fs_rows:
        cid = r[0].split()[0]
        if cid in auc_v1:
            parts = r[1].split("±")
            fs_names.append(cid)
            v1_vals.append(auc_v1[cid])
            fs_vals.append(float(parts[0].strip()))
            fs_sds.append(float(parts[1].strip()))

    x2 = np.arange(len(fs_names))
    ax2.bar(x2 - w / 2, v1_vals, width=w, color="#94a3b8", label="splits_v1 (tohum 42, 10 tek.)")
    ax2.bar(x2 + w / 2, fs_vals, width=w, yerr=fs_sds, color="#ea580c", capsize=2.5,
            label="3 Taze Tohum (777, 1337, 2027)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(fs_names, fontsize=8.5)
    ax2.set_ylim(0.50, 1.03)
    ax2.set_ylabel("ROC-AUC", fontsize=9.5)
    ax2.set_title("Bölme Tohumuna Aşırı Uyum Kontrolü (splits_v1 vs. Taze Tohumlar)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig_oturumlar_arasi_ve_taze_tohum.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _draw_box(ax, x: float, y: float, w: float, h: float, text: str, fc: str, fs: float = 8.2, bold: bool = False) -> None:
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#475569", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#0f172a")


def _draw_arrow(ax, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.1))


def _fig7_mimari_v2() -> Path:
    c_veri, c_isl, c_mod, c_knt, c_out = "#dbeafe", "#dcfce7", "#ffedd5", "#fee2e2", "#ede9fe"
    fig, ax = plt.subplots(figsize=(10.6, 5.8), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    _draw_box(ax, 0.15, 4.45, 1.9, 0.9, "Telefon Fotoğrafı\n(dataset/, 49 JPEG,\ndeğişmez)", c_veri, 8.2, True)
    _draw_box(ax, 2.35, 4.45, 1.9, 0.9, "Veri Manifesti\nSHA-256 + Denetim\n(data_v1.csv)", c_veri, 8.0)
    _draw_box(ax, 4.55, 4.45, 1.95, 0.9, "Değişmez Bölme\n5-kat × 10 tekrar\n(splits_v1.csv)", c_veri, 8.0)
    _draw_box(ax, 6.85, 4.45, 1.85, 0.9, "K: Kontroller\nK0 çoğunluk, K1 sayfa,\nK2 maske, permütasyon", c_knt, 7.8)

    _draw_box(ax, 0.15, 3.00, 1.9, 0.95, "Saat Bölgesi (ROI)\nR0 kör elle kutu\nR1 klasik (IoU 0,85)\nR2 YOLO11s", c_isl, 7.8)
    _draw_box(ax, 2.35, 3.00, 1.9, 0.95, "Ön İşleme P0–P4\nCLAHE, Sauvola (P2),\nZemin beyazlatma (P4)\n+ Kalite Reddi", c_isl, 7.8)
    _draw_box(ax, 4.55, 3.00, 1.95, 0.95, "Veri Artırma A0–A6\n(yalnız eğitim katı:\nbükülme, gölge, JPEG)", c_isl, 7.8)

    arms = [
        ("H: 30 El Yapımı Öznitelik\n+ LR / SVM / RF / rf_reg", 3.55),
        ("F: Donmuş CNN Gövdeleri\n+ LR / pca_lr / nc_cosine", 2.80),
        ("T: İnce Ayar CNN\n(MobileNetV2, GoogLeNet)", 2.05),
        ("Y: YOLO11 Tespit & Sınıfl.\n(danışman yöntemi karşılaşt.)", 1.30),
    ]
    for txt, yy in arms:
        _draw_box(ax, 6.85, yy - 0.05, 1.85, 0.62, txt, c_mod, 7.4)

    _draw_box(ax, 8.95, 2.85, 1.50, 1.25, "E: Topluluklar\nE4 / E5 ★ / E6 / E7\n+ Youden Eşikleri\n+ 6'lı Overfit Denetimi", c_out, 7.6, True)
    _draw_box(ax, 8.95, 0.70, 1.50, 1.65, "Üretim Dağıtımı\nmodels/final (E5)\n• FastAPI CPU Sunucu\n• Kurulabilir Mobil PWA\n• Streamlit Arayüzü", "#fef3c7", 7.4, True)
    _draw_box(ax, 1.20, 0.65, 5.30, 0.90, "İzlenebilir Deney Koşucusu (configs/experiments.yaml → runs/<tarih>_<id>/)\npredictions.csv · metrics.json · config.snapshot.yaml · tum_metrikler_ozeti.csv", c_out, 7.8)

    for a in [
        (2.05, 4.90, 2.35, 4.90), (4.25, 4.90, 4.55, 4.90), (1.10, 4.45, 1.10, 3.95),
        (2.05, 3.48, 2.35, 3.48), (4.25, 3.48, 4.55, 3.48), (5.52, 4.45, 5.52, 3.95),
        (6.50, 3.60, 6.85, 3.80), (6.50, 3.45, 6.85, 3.05), (6.50, 3.30, 6.85, 2.30),
        (6.50, 3.15, 6.85, 1.55), (8.70, 3.80, 8.95, 3.60), (8.70, 3.05, 8.95, 3.45),
        (8.70, 4.90, 9.70, 4.10), (9.70, 2.85, 9.70, 2.35), (3.85, 1.55, 3.85, 3.00),
    ]:
        _draw_arrow(ax, *a)

    ax.set_title("Uçtan Uca Karar Destek Sistemi ve Deney Mimarisi", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "mimari_v2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig8_akis_v2() -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 7.4), dpi=300)
    ax.set_xlim(0, 6.8)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    steps = [
        ("1. Mobil PWA / Web'den fotoğraf alınır\n(1600 px JPEG küçültme + EXIF yön düzeltme)", "#dbeafe"),
        ("2. Saat bölgesi: Manuel kutu varsa kullan,\nyoksa R1 klasik bulucu (IoU 0,853) / YOLO11s", "#dcfce7"),
        ("3. Saat bölgesi bulundu mu?", "#fef9c3"),
        ("4. Kare kırpma (%10 pay) + ön işleme\n(P1 CLAHE, P2 Sauvola, P4 zemin beyazlatma)", "#dcfce7"),
        ("5. Kalite kapısı geçerli mi?\n(boş / çok koyu / çok küçük / bulanık σ_Lap < 8)", "#fef9c3"),
        ("6. Öznitelik çıkarımı (CPU inference_mode):\nDenseNet121 + 30 geometrik ve doku özniteliği", "#ffedd5"),
        ("7. E5 topluluğu (H13|F17|F25|F26) olasılık\nortalaması + risk bandı (Düşük/Belirsiz/Yüksek)", "#ffedd5"),
        ("8. Karar destek çıktısı + kırpılmış saat +\ngeometrik özet + tanı koymama uyarısı (~732 ms)", "#ede9fe"),
    ]
    y = 8.85
    ys = []
    for txt, col in steps:
        _draw_box(ax, 0.35, y - 0.36, 4.35, 0.72, txt, col, 8.0)
        ys.append(y)
        y -= 1.12
    for a, b in zip(ys[:-1], ys[1:]):
        _draw_arrow(ax, 2.52, a - 0.36, 2.52, b + 0.36)
    for yy in (ys[2], ys[4]):
        _draw_box(ax, 5.05, yy - 0.32, 1.55, 0.64, "Hayır → Skor üretme:\n\"analiz edilemedi\"", "#fee2e2", 7.6, True)
        _draw_arrow(ax, 4.70, yy, 5.05, yy)
    ax.set_title("Tek Fotoğraf Karar Destek Analiz ve Kalite Reddi Akışı", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "akis_v2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig9_gantt_v2() -> Path:
    tasks = [
        ("Literatür taraması (3 tur) ve karar kaydı", "2026-10-29", "2026-11-17", "Tamamlandı"),
        ("Veri sözleşmesi, bölme (splits_v1) ve kör kutular", "2026-11-16", "2026-11-17", "Tamamlandı"),
        ("Temel kollar (K, H, F, T, Y, E1–E2) ve 3. Ara Rapor", "2026-11-17", "2026-11-20", "Tamamlandı"),
        ("Açık kontur düzeltmesi, A4/A5 ve Youden kalibrasyonu", "2026-11-24", "2026-11-30", "Tamamlandı"),
        ("P4 zemin beyazlatma, A6 kamera artırması ve R1 iyileştirme", "2026-11-30", "2026-12-01", "Tamamlandı"),
        ("Kamera pertürbasyon stres testi ve E5 model ihracı", "2026-12-01", "2026-12-02", "Tamamlandı"),
        ("Anti-overfit kollar (pca_lr, nc_cosine, rf_reg) ve 6'lı denetim", "2026-12-02", "2026-12-03", "Tamamlandı"),
        ("FastAPI CPU sunucusu, kurulabilir Mobil PWA ve 141 test", "2026-12-02", "2026-12-03", "Tamamlandı"),
        ("4. Ara Rapor (Sonuçlandırma) ve final sunum hazırlığı", "2026-12-03", "2026-12-11", "Sürüyor"),
    ]
    col = {"Tamamlandı": "#16a34a", "Sürüyor": "#ea580c"}
    fig, ax = plt.subplots(figsize=(9.6, 4.1), dpi=300)
    for i, (t, a, b, s) in enumerate(tasks[::-1]):
        ta, tb = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1)
        ax.barh(i, (tb - ta).days, left=ta, color=col[s], edgecolor="#334155", lw=0.6, height=0.62)
    for d, lab in [("2026-11-19", "3. Rapor (19.11)"), ("2026-12-10", "4. Rapor (10.12)")]:
        ax.axvline(pd.Timestamp(d), color="#b91c1c", ls="--", lw=1.1)
        ax.text(pd.Timestamp(d), len(tasks) - 0.35, lab, color="#b91c1c", fontsize=8, fontweight="bold", ha="center")
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([t[0] for t in tasks[::-1]], fontsize=8.3)
    ax.set_xlim(pd.Timestamp("2026-10-27"), pd.Timestamp("2026-12-13"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k) for k, v in col.items()], loc="lower left", fontsize=8.5, frameon=True)
    ax.set_title("Proje Gerçekleşme Zaman Çizelgesi (BSM 401)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "gantt_v2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _fig10_denetim_v2() -> Path:
    runs = sorted((ROOT / "runs").glob("*_audit/blind_features.csv"))
    b = pd.read_csv(runs[-1]).merge(pd.read_csv(ROOT / "manifests/data_v1.csv")[["image_id", "label_name"]])
    fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.1), dpi=300)
    specs = [
        ("bright_std", "Sayfa Parlaklık SS"),
        ("bright_mean", "Sayfa Parlaklık Ortalaması"),
        ("file_kb", "Dosya Boyutu (KB)"),
    ]
    for ax, (c, t) in zip(axs, specs):
        data = [b.loc[b.label_name == k, c] for k in ("dehb", "saglam")]
        bp = ax.boxplot(data, tick_labels=["DEHB (39)", "Sağlam (10)"], widths=0.48, patch_artist=True)
        for patch, fc in zip(bp["boxes"], ["#bfdbfe", "#bbf7d0"]):
            patch.set_facecolor(fc)
            patch.set_edgecolor("#334155")
        ax.set_title(t, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Sınıflara Göre Ham Sayfa Fotoğraf İstatistikleri (Saat İçeriğinden Bağımsız)", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "denetim_v2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    df = _export_consolidated_csv()
    outs = [
        _fig1_model_comparison(df),
        _fig2_roc_curves(df),
        _fig3_confusion_matrices(df),
        _fig4_train_vs_test(),
        _fig5_camera_robustness(),
        _fig6_cross_session_and_fresh_seeds(df),
        _fig7_mimari_v2(),
        _fig8_akis_v2(),
        _fig9_gantt_v2(),
        _fig10_denetim_v2(),
    ]
    for p in outs:
        print(f"→ {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
