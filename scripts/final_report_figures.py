"""Final raporu (rapor4) için ek görseller ve tablolar. Tüm sayılar runs/*/predictions.csv dosyalarından gelir;
gerçek çocuk çizimi gösterilmez, işleme/artırma panelleri tests/synthetic.py sentetik saatinden üretilir.

Kullanım: uv run python scripts/final_report_figures.py [adım ...]
Çıktı: docs/raporlar/fig/f_*.png ve docs/raporlar/ek_*.md
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from cdt.config import ROOT, load_yaml
from scipy.stats import rankdata

from cdt.metrics import compute_metrics


def _auc(y, p):
    r = rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _strat_idx(y, rng):
    a, b = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(a, len(a)), rng.choice(b, len(b))])


def bootstrap_ci(y, p, metric="auc", n=2000, seed=42):
    y = np.asarray(y).astype(int); p = np.asarray(p, float); rng = np.random.default_rng(seed)
    v = [_auc(y[i], p[i]) for i in (_strat_idx(y, rng) for _ in range(n))]
    return tuple(np.percentile(v, [2.5, 97.5]))


def paired_bootstrap_delta(y, a, b, metric="auc", n=2000, seed=42):
    y = np.asarray(y).astype(int); a = np.asarray(a, float); b = np.asarray(b, float); rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = _strat_idx(y, rng); d.append(_auc(y[i], a[i]) - _auc(y[i], b[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return _auc(y, a) - _auc(y, b), lo, hi

sys.path.insert(0, str(ROOT))
FIG = ROOT / "docs" / "raporlar" / "fig"
DOC = ROOT / "docs" / "raporlar"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0", "grid.linestyle": "--", "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})
FAM_COL = {"K": "#64748b", "H": "#2563eb", "F": "#0d9488", "T": "#d97706", "Y": "#9333ea", "E": "#dc2626"}
FAM_AD = {"K": "Kontrol", "H": "El yapımı", "F": "Donmuş CNN", "T": "İnce ayar", "Y": "YOLO11", "E": "Topluluk"}
SES_COL = {"20220103": "#2563eb", "20220309": "#f59e0b"}


def latest(exp: str) -> pd.DataFrame | None:
    c = sorted((ROOT / "runs").glob(f"*_{exp}_splits_v1"))
    return pd.read_csv(c[-1] / "predictions.csv") if c and (c[-1] / "predictions.csv").exists() else None


def per_image(exp: str) -> pd.DataFrame:
    p = latest(exp)
    return p.groupby("image_id").agg(y=("y_true", "first"), p=("y_prob", "mean")).reset_index()


def save(fig, name):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("→", name)


ALL = pd.read_csv(DOC / "tum_metrikler_ozeti.csv")
fam = lambda k: k[0]
MAN = pd.read_csv(ROOT / "manifests" / "data_v1.csv")
SES = dict(zip(MAN.image_id, MAN.session.astype(str)))


def fig_cm_grid():
    arms = ["K0", "K1", "K2", "H1", "H13", "H14", "F1", "F5", "F17", "F25", "F26", "F29",
            "T2", "Y1a", "Y2", "E1", "E3", "E4", "E5", "E6", "E7", "F33", "F28", "F24"]
    arms = [a for a in arms if a in set(ALL.kol)]
    cols = 6; rows = int(np.ceil(len(arms) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.15, rows * 2.45))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, a in zip(axs.ravel(), arms):
        r = ALL[ALL.kol == a].iloc[0]
        cm = np.array([[r.top49_tn, r.top49_fp], [r.top49_fn, r.top49_tp]])
        rown = cm / cm.sum(1, keepdims=True)
        ax.axis("on")
        ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=12, fontweight="bold",
                        color="white" if rown[i, j] > 0.55 else "#0f172a")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Sağ.", "DEHB"], fontsize=7); ax.set_yticklabels(["Sağ.", "DEHB"], fontsize=7)
        ax.set_title(f"{a}  AUC {r.auc:.2f}\nF1-DEHB {r.top49_f1_dehb:.2f} · F1-Mak. {r.top49_f1_macro:.2f}",
                     fontsize=7.8, color=FAM_COL[fam(a)], fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(True)
    fig.supxlabel("Tahmin", fontsize=9); fig.supylabel("Gerçek", fontsize=9)
    fig.tight_layout()
    save(fig, "f_cm_izgara.png")


def fig_heat():
    d = ALL.set_index("kol")
    order = d.sort_values("auc", ascending=False).index.tolist()
    cols = [("auc", "ROC-AUC"), ("bal_acc", "Dengeli doğr."), ("mcc", "MCC"), ("f1_dehb", "F1 DEHB"),
            ("f1_macro", "F1 makro"), ("sensitivity", "Duyarlılık"), ("specificity", "Özgüllük")]
    M = d.loc[order, [c for c, _ in cols]].values
    fig, ax = plt.subplots(figsize=(7.4, 0.2 * len(order) + 1.4))
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.2,
                    color="white" if M[i, j] > 0.62 else "#0f172a")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([n for _, n in cols], fontsize=7.5, rotation=30, ha="left")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6.8)
    for t, k in zip(ax.get_yticklabels(), order):
        t.set_color(FAM_COL[fam(k)])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7)
    save(fig, "f_metrik_isi_haritasi.png")


def fig_auc_ci():
    rows = []
    for a in ALL.kol:
        pi = per_image(a)
        lo, hi = bootstrap_ci(pi.y.values, pi.p.values, "auc")
        rows.append((a, ALL[ALL.kol == a].auc.iloc[0], lo, hi))
    df = pd.DataFrame(rows, columns=["kol", "auc", "lo", "hi"]).sort_values("auc")
    df.to_csv(DOC / "auc_bootstrap_ga.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 0.2 * len(df) + 1.2))
    for i, r in enumerate(df.itertuples()):
        c = FAM_COL[fam(r.kol)]
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=1.6, alpha=0.8, solid_capstyle="round")
        ax.plot(r.auc, i, "o", color=c, ms=5.5, mec="white", mew=1)
    ax.axvline(0.5, color="#94a3b8", ls=":", lw=1)
    k1 = float(ALL[ALL.kol == "K1"].auc.iloc[0])
    ax.axvline(k1, color=FAM_COL["K"], ls="--", lw=0.9)
    ax.set_yticks(range(len(df))); ax.set_yticklabels(df.kol, fontsize=6.8)
    ax.set_xlim(0.1, 1.03)
    ax.set_xlabel("ROC-AUC (nokta: 10 tekrar ortalaması · çizgi: tabakalı bootstrap %95 GA; kesikli çizgi: K1)", fontsize=7.5)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=c, lw=1.6, label=FAM_AD[k]) for k, c in FAM_COL.items()],
              fontsize=7.5, loc="lower right", frameon=False)
    save(fig, "f_auc_ga.png")


def fig_pr():
    arms = [("K1", "K1 sayfa istatistiği"), ("E4", "E4"), ("E5", "E5 (üretim)"), ("F17", "F17"), ("H13", "H13"), ("H1", "H1 (temel)")]
    cols = {"K1": "#64748b", "E4": "#dc2626", "E5": "#ea580c", "F17": "#0d9488", "H13": "#2563eb", "H1": "#94a3b8"}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for pos, ax in zip((1, 0), axs):
        for a, lab in arms:
            d = per_image(a)
            yt = (d.y == pos).astype(int); sc = d.p if pos == 1 else 1 - d.p
            pr, rc, _ = precision_recall_curve(yt, sc)
            ax.plot(rc, pr, color=cols[a], lw=2 if a in ("E5", "E4") else 1.4,
                    label=f"{lab} (AP {average_precision_score(yt, sc):.2f})")
        base = (d.y == pos).mean()
        ax.axhline(base, color="#94a3b8", ls=":", lw=1)
        ax.set_xlabel("Duyarlılık (recall)", fontsize=9); ax.set_ylabel("Kesinlik (precision)", fontsize=9)
        ax.set_title("Pozitif sınıf: DEHB" if pos else "Pozitif sınıf: sağlam", fontsize=10, fontweight="bold")
        ax.text(0.99, base + 0.015, f"şans düzeyi {base:.2f}", fontsize=7, color="#64748b", ha="right")
        ax.set_ylim(0, 1.03); ax.grid(True); ax.legend(fontsize=7, loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout(); save(fig, "f_pr_egrileri.png")


def fig_calib():
    arms = ["K1", "F17", "E4", "E5"]
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.6), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    for k, a in enumerate(arms):
        d = per_image(a)
        bins = np.linspace(0, 1, 6)
        idx = np.clip(np.digitize(d.p, bins) - 1, 0, 4)
        xs, ys, ns = [], [], []
        for b in range(5):
            m = idx == b
            if m.sum():
                xs.append(d.p[m].mean()); ys.append(d.y[m].mean()); ns.append(int(m.sum()))
        ax = axs[0, k]
        ax.plot([0, 1], [0, 1], color="#94a3b8", ls=":", lw=1)
        ax.plot(xs, ys, "-o", color=FAM_COL[fam(a)], lw=1.8, ms=5.5, mec="white")
        for x, y_, n in zip(xs, ys, ns):
            ax.text(x, y_ + 0.05, f"n={n}", fontsize=6.5, ha="center", color="#475569")
        r = ALL[ALL.kol == a].iloc[0]
        ax.set_title(f"{a}  (ECE {r.ece_5bin:.3f} · Brier {r.brier:.3f})", fontsize=8.5, fontweight="bold")
        ax.set_ylim(-0.03, 1.12); ax.grid(True)
        if k == 0:
            ax.set_ylabel("Gözlenen DEHB oranı", fontsize=8)
        ax2 = axs[1, k]
        ax2.hist(d.p[d.y == 1], bins=bins, color="#2563eb", alpha=0.75, label="DEHB")
        ax2.hist(d.p[d.y == 0], bins=bins, color="#f59e0b", alpha=0.85, label="Sağlam")
        ax2.set_xlabel("Tahmin edilen p(DEHB)", fontsize=8)
        if k == 0:
            ax2.set_ylabel("Görüntü sayısı", fontsize=8); ax2.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); save(fig, "f_kalibrasyon.png")


def fig_strip():
    arms = ["K1", "K2", "H13", "F17", "E4", "E5"]
    fig, axs = plt.subplots(1, len(arms), figsize=(11.2, 3.8), sharey=True)
    rng = np.random.default_rng(1)
    for ax, a in zip(axs, arms):
        d = per_image(a)
        for cls, x0 in ((1, 1), (0, 0)):
            s = d[d.y == cls]
            for ses, mk in (("20220103", "o"), ("20220309", "D")):
                t = s[[SES[i] == ses for i in s.image_id]]
                ax.scatter(x0 + rng.uniform(-0.22, 0.22, len(t)), t.p, s=26, marker=mk,
                           color=SES_COL[ses], alpha=0.85, edgecolor="white", linewidth=0.6, zorder=3)
        ax.axhline(0.5, color="#94a3b8", ls=":", lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Sağlam\n(n=10)", "DEHB\n(n=39)"], fontsize=8)
        ax.set_title(a, fontsize=10, fontweight="bold", color=FAM_COL[fam(a)]); ax.set_xlim(-0.6, 1.6)
        ax.grid(axis="y")
    axs[0].set_ylabel("Tekrar-ortalamalı p(DEHB)", fontsize=9)
    from matplotlib.lines import Line2D
    axs[-1].legend(handles=[Line2D([], [], marker="o", ls="", color=SES_COL["20220103"], label="03.01.2022"),
                            Line2D([], [], marker="D", ls="", color=SES_COL["20220309"], label="09.03.2022")],
                   fontsize=7, loc="lower left", frameon=True)
    fig.tight_layout(); save(fig, "f_olasilik_dagilimi.png")


def fig_forest():
    arms = ["H1", "F1", "Y2", "H13", "F24", "F17", "E5", "E4"]
    out = []
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    for ax, ref in zip(axs, ("K1", "K2")):
        pr = per_image(ref).set_index("image_id")
        for i, a in enumerate(arms):
            d = per_image(a).set_index("image_id").loc[pr.index]
            delta, lo, hi = paired_bootstrap_delta(d.y.values, d.p.values, pr.p.values, "auc")
            out.append((a, ref, delta, lo, hi))
            sig = lo > 0 or hi < 0
            c = FAM_COL[fam(a)]
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
            ax.plot(delta, i, "o", color=c, ms=7, mec=c, mfc=c if sig else "white", mew=1.6)
        ax.axvline(0, color="#475569", lw=1)
        ax.set_title(f"ΔAUC = model − {ref}", fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(arms))); ax.set_yticklabels(arms); ax.grid(axis="x")
        ax.set_xlabel("Eşli bootstrap %95 GA (dolu nokta: GA sıfırı dışlıyor)", fontsize=8)
    fig.tight_layout(); save(fig, "f_delta_auc.png")
    pd.DataFrame(out, columns=["kol", "ref", "delta", "lo", "hi"]).to_csv(DOC / "delta_auc.csv", index=False)


def fig_threshold():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    ts = np.linspace(0.05, 0.95, 91)
    for ax, a in zip(axs, ("E4", "E5")):
        p = latest(a)
        sens, spec, f1m = [], [], []
        for t in ts:
            ms = [compute_metrics(g.y_true, g.y_prob, threshold=t) for _, g in p.groupby("repeat")]
            sens.append(np.mean([m["sensitivity"] for m in ms])); spec.append(np.mean([m["specificity"] for m in ms]))
            f1m.append(np.mean([m["f1_macro"] for m in ms]))
        ax.plot(ts, sens, color="#2563eb", lw=2, label="Duyarlılık")
        ax.plot(ts, spec, color="#f59e0b", lw=2, label="Özgüllük")
        ax.plot(ts, f1m, color="#0f172a", lw=1.5, ls="--", label="F1 makro")
        ax.axvline(0.5, color="#94a3b8", ls=":", lw=1)
        ax.set_title(f"{a}: karar eşiğine duyarlılık", fontsize=10, fontweight="bold")
        ax.set_xlabel("Eşik", fontsize=9); ax.grid(True); ax.set_ylim(0, 1.03)
    axs[0].legend(fontsize=8, frameon=False, loc="lower left"); axs[0].set_ylabel("Değer (10 tekrar ort.)")
    fig.tight_layout(); save(fig, "f_esik_analizi.png")


def fig_family():
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    rng = np.random.default_rng(3)
    for i, f in enumerate("KHFTYE"):
        s = ALL[ALL.kol.str[0] == f]
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(s)), s.auc, s=30, color=FAM_COL[f], alpha=0.85, edgecolor="white", zorder=3)
        ax.plot([i - 0.3, i + 0.3], [s.auc.median()] * 2, color="#0f172a", lw=1.6, zorder=4)
        ax.text(i, 0.28, f"n={len(s)}\nmaks {s.auc.max():.2f}", ha="center", fontsize=7, color="#475569")
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1)
    ax.set_xticks(range(6)); ax.set_xticklabels([FAM_AD[f] for f in "KHFTYE"], fontsize=9)
    ax.set_ylabel("ROC-AUC (kol başına; siyah çizgi: medyan)"); ax.set_ylim(0.25, 1.0); ax.grid(axis="y"); ax.set_axisbelow(True)
    save(fig, "f_aile_dagilimi.png")


def auc_of(runname: str):
    c = sorted((ROOT / "runs").glob(f"*_{runname}_splits_v1"))
    if not c:
        return None
    p = pd.read_csv(c[-1] / "predictions.csv")
    return float(np.mean([roc_auc_score(g.y_true, g.y_prob) for _, g in p.groupby("repeat")]))


def fig_ablation():
    pairs = []
    for a in ["H1", "H2", "H3", "H4", "H5", "H13", "F1", "F2", "F3", "F25", "F26"]:
        r0, r1 = auc_of(a), auc_of(a + "@roi=R1")
        if r0 is not None and r1 is not None:
            pairs.append((a, r0, r1))
    ses = []
    for a in ["K1", "F1", "F5", "H1", "H4"]:
        r0, r1 = auc_of(a), auc_of(a + "@session=20220103")
        if r0 is not None and r1 is not None:
            ses.append((a, r0, r1))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, data, t, l0, l1 in ((axs[0], pairs, "Saat bölgesi: elle kutu ve klasik bulucu", "R0 elle kutu", "R1 klasik bulucu"),
                                (axs[1], ses, "Oturum duyarlılığı", "Tüm 49 görüntü", "Yalnız 03.01.2022 (44)")):
        x = np.arange(len(data)); w = 0.38
        ax.bar(x - w / 2, [d[1] for d in data], w, color="#2563eb", label=l0)
        ax.bar(x + w / 2, [d[2] for d in data], w, color="#f59e0b", label=l1)
        for i, d in enumerate(data):
            ax.text(i - w / 2, d[1] + 0.01, f"{d[1]:.2f}", ha="center", fontsize=6.5)
            ax.text(i + w / 2, d[2] + 0.01, f"{d[2]:.2f}", ha="center", fontsize=6.5)
        ax.axhline(0.5, color="#94a3b8", ls=":", lw=1)
        ax.set_xticks(x); ax.set_xticklabels([d[0] for d in data], fontsize=8); ax.set_ylim(0, 1.15)
        ax.set_title(t, fontsize=9.5, fontweight="bold"); ax.set_ylabel("ROC-AUC", fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, loc="upper right"); ax.grid(axis="y"); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, "f_ablasyon.png")
    rows = ["| Kol | R0 (elle) | R1 (klasik) | Fark |", "|---|---|---|---|"]
    rows += [f"| `{a}` | {x:.3f} | {y:.3f} | {y - x:+.3f} |" for a, x, y in pairs]
    (DOC / "ek_roi_ablasyon.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = ["| Kol | Tüm veri | Yalnız 03.01.2022 | Fark |", "|---|---|---|---|"]
    rows += [f"| `{a}` | {x:.3f} | {y:.3f} | {y - x:+.3f} |" for a, x, y in ses]
    (DOC / "ek_oturum_ablasyon.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def fig_data():
    m = MAN.assign(s=MAN.session.astype(str))
    ct = m.groupby(["label_name", "s"]).size().unstack(fill_value=0)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axs[0]
    bottom = np.zeros(2)
    for s in ["20220103", "20220309"]:
        v = np.array([ct.loc["saglam", s] if s in ct.columns else 0, ct.loc["dehb", s] if s in ct.columns else 0])
        ax.bar(["Sağlam", "DEHB"], v, bottom=bottom, color=SES_COL[s], width=0.55, edgecolor="white", linewidth=2,
               label={"20220103": "03.01.2022", "20220309": "09.03.2022"}[s])
        for i, (b, x) in enumerate(zip(bottom, v)):
            if x:
                ax.text(i, b + x / 2, str(int(x)), ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        bottom += v
    ax.set_title("Sınıf × çekim oturumu", fontsize=10, fontweight="bold"); ax.legend(fontsize=8, frameon=False); ax.set_ylabel("Görüntü")
    ax = axs[1]
    ct_s = m.capture_time.astype(str).str.zfill(6)
    h = ct_s.str[:2].astype(int) + ct_s.str[2:4].astype(int) / 60
    rng = np.random.default_rng(0)
    for lab, col, name in ((1, "#2563eb", "DEHB"), (0, "#f59e0b", "Sağlam")):
        mk = (m.label == lab).values
        ax.scatter(h[mk], lab + rng.uniform(-0.12, 0.12, mk.sum()), s=22, color=col, edgecolor="white", linewidth=0.5, label=name)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Sağlam", "DEHB"]); ax.set_xlabel("Çekim saati (gün içi, saat)", fontsize=8)
    ax.set_title("Çekim saati dağılımı (03.01 ve 09.03 birlikte)", fontsize=9.5, fontweight="bold"); ax.grid(axis="x")
    fig.tight_layout(); save(fig, "f_veri_ozeti.png")


def fig_pipeline():
    import cv2
    from tests.synthetic import make_clock, make_page
    from cdt.augment import get_augmenter
    from cdt.preprocess import preprocess
    from cdt.roi import box_to_pixels, crop_clock, detect_clock_classic
    roi_cfg = load_yaml(ROOT / "configs" / "roi.yaml")
    pre_cfg = load_yaml(ROOT / "configs" / "preprocess.yaml")
    clock = make_clock(480, seed=3)
    page, gt = make_page(clock, seed=5)
    box = detect_clock_classic(page, roi_cfg)
    H, W = page.shape[:2]
    vis = page.copy()
    used = box if box is not None else gt
    x0, y0, x1, y1 = box_to_pixels(used, W, H)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (60, 60, 220), 6)
    crop = crop_clock(page, used, 0.10)
    panels = [("Sentetik sayfa + R1 kutusu", cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)), ("Kare kırpma", cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))]
    for v, nm in (("P0", "P0 gri"), ("P1", "P1 aydınlatma+CLAHE"), ("P2", "P2 Sauvola ikili"), ("P3", "P3 gri·CLAHE·Canny"), ("P4", "P4 zemin beyazlatma")):
        r = preprocess(crop, v, 256, pre_cfg)
        im = r.image if r.image is not None else np.full((256, 256), 255, np.uint8)
        panels.append((nm, im))
    fig, axs = plt.subplots(1, len(panels), figsize=(14, 2.4))
    for ax, (t, im) in zip(axs, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.set_title(t, fontsize=7.5); ax.axis("off")
    fig.tight_layout(); save(fig, "f_onisleme_paneli.png")
    base = cv2.resize(crop, (256, 256))
    names = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
    fig, axs = plt.subplots(1, len(names), figsize=(13, 2.1))
    for ax, n in zip(axs, names):
        ax.imshow(cv2.cvtColor(get_augmenter(n, 7)(base), cv2.COLOR_BGR2RGB)); ax.set_title(n, fontsize=9, fontweight="bold"); ax.axis("off")
    fig.tight_layout(); save(fig, "f_artirma_paneli.png")


def fig_load():
    p = DOC / "yuk_testi.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax = axs[0]
    lat = np.array(d["sequential_ms"])
    ax.plot(np.arange(1, len(lat) + 1), lat, "-o", color="#2563eb", ms=3.5, lw=1.2)
    ax.axhline(np.median(lat), color="#dc2626", ls="--", lw=1)
    ax.text(len(lat), np.median(lat), f" medyan {np.median(lat):.0f} ms", color="#dc2626", fontsize=7.5, va="bottom", ha="right")
    ax.set_xlabel("İstek sırası (tek istemci)"); ax.set_ylabel("Yanıt süresi (ms)"); ax.grid(True)
    ax.set_title("Ardışık istekler", fontsize=10, fontweight="bold")
    ax = axs[1]
    cs = [f"{r['concurrency']}\n({r['rps']:.1f} istek/sn)" for r in d["concurrent"]]
    ax.bar(cs, [r["p50_ms"] for r in d["concurrent"]], color="#0d9488", width=0.5, label="p50")
    ax.plot(cs, [r["p95_ms"] for r in d["concurrent"]], "o-", color="#d97706", label="p95")
    ax.set_xlabel("Eşzamanlı istemci sayısı"); ax.set_ylabel("Yanıt süresi (ms)"); ax.grid(axis="y"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Eşzamanlı yük", fontsize=10, fontweight="bold")
    fig.tight_layout(); save(fig, "f_yuk_testi.png")


def tables():
    ci = pd.read_csv(DOC / "auc_bootstrap_ga.csv").set_index("kol")
    L = ["| Kol | AUC | AUC %95 GA | Dengeli doğr. | MCC | F1 DEHB | F1 makro | Duy. | Özg. | Brier | ECE | TN/FP/FN/TP |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    KEEP = {"K0","K1","K1s","K2","H1","H13","H14","F1","F5","F17","F18","F22","F24","F25","F26","F28","F29","T2","Y1a","Y2","E1","E3","E4","E5","E6","E7"}
    for r in ALL.itertuples():
        if r.kol not in KEEP:
            continue
        c = ci.loc[r.kol]
        L.append(f"| `{r.kol}` | {r.auc:.3f} | {c.lo:.2f}–{c.hi:.2f} | {r.bal_acc:.3f} | {r.mcc:.3f} | {r.f1_dehb:.3f} | {r.f1_macro:.3f} | "
                 f"{r.sensitivity:.2f} | {r.specificity:.2f} | {r.brier:.3f} | {r.ece_5bin:.3f} | "
                 f"{r.top49_tn}/{r.top49_fp}/{r.top49_fn}/{r.top49_tp} |")
    (DOC / "ek_tum_kollar.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    dl = pd.read_csv(DOC / "delta_auc.csv")
    L = ["| Model | ΔAUC − K1 | %95 GA | ΔAUC − K2 | %95 GA |", "|---|---|---|---|---|"]
    for a in dl.kol.unique():
        r1 = dl[(dl.kol == a) & (dl.ref == "K1")].iloc[0]; r2 = dl[(dl.kol == a) & (dl.ref == "K2")].iloc[0]
        L.append(f"| `{a}` | {r1.delta:+.3f} | {r1.lo:+.2f} … {r1.hi:+.2f} | {r2.delta:+.3f} | {r2.lo:+.2f} … {r2.hi:+.2f} |")
    (DOC / "ek_delta_auc.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # sınıf bazlı kesinlik / duyarlılık / F1 (49-görüntü, tekrar-ortalama olasılık, eşik 0,5)
    L = ["| Kol | DEHB kesinlik | DEHB duyarlılık | DEHB F1 | Sağlam kesinlik | Sağlam duyarlılık | Sağlam F1 | F1 makro |",
         "|---|---|---|---|---|---|---|---|"]
    f = lambda a, b: a / b if b else float("nan")
    for r in ALL.itertuples():
        if r.kol not in ("K0", "K1", "K2", "H1", "H13", "F1", "F17", "F29", "Y2", "E1", "E4", "E5", "E6", "E7"):
            continue
        tn, fp, fn, tp = r.top49_tn, r.top49_fp, r.top49_fn, r.top49_tp
        pd_, rd = f(tp, tp + fp), f(tp, tp + fn); ps, rs = f(tn, tn + fn), f(tn, tn + fp)
        f1d = f(2 * pd_ * rd, pd_ + rd) if tp else 0.0; f1s = f(2 * ps * rs, ps + rs) if tn else 0.0
        L.append(f"| `{r.kol}` | {pd_:.2f} | {rd:.2f} | {f1d:.3f} | {ps:.2f} | {rs:.2f} | {f1s:.3f} | {(f1d + f1s) / 2:.3f} |")
    (DOC / "ek_sinif_bazli.md").write_text("\n".join(L).replace("nan", "—") + "\n", encoding="utf-8")
    # hata analizi: aynı görüntüleri hangi kollar yanlış sınıflıyor
    wrong = {}
    for a in ("F17", "E4", "E5", "K1"):
        d = per_image(a)
        d["yanlis"] = ((d.p >= 0.5).astype(int) != d.y)
        d["ses"] = d.image_id.map(SES)
        wrong[a] = d.set_index("image_id")
    L = ["| Kol | Yanlış (49) | Yanlış sağlam (FP) 03.01 / 09.03 | Yanlış DEHB (FN) |", "|---|---|---|---|"]
    for a, d in wrong.items():
        w = d[d.yanlis]
        fp = w[w.y == 0]; fn = w[w.y == 1]
        L.append(f"| `{a}` | {len(w)} | {(fp.ses == '20220103').sum()} / {(fp.ses == '20220309').sum()} | {len(fn)} |")
    both = set.intersection(*[set(d[d.yanlis].index) for a, d in wrong.items() if a in ("F17", "E4", "E5")])
    L += ["", f"F17, E4 ve E5'in üçü tarafından da yanlış sınıflanan görüntü sayısı: **{len(both)}** "
              f"(sağlam: {sum(wrong['E5'].loc[list(both)].y == 0) if both else 0}, DEHB: {sum(wrong['E5'].loc[list(both)].y == 1) if both else 0})."]
    (DOC / "ek_hata_analizi.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    only = set(sys.argv[1:])
    steps = [("cm", fig_cm_grid), ("heat", fig_heat), ("auc", fig_auc_ci), ("pr", fig_pr), ("calib", fig_calib),
             ("strip", fig_strip), ("forest", fig_forest), ("thr", fig_threshold), ("fam", fig_family),
             ("abl", fig_ablation), ("data", fig_data), ("pipe", fig_pipeline), ("load", fig_load), ("tables", tables)]
    for k, f in steps:
        if not only or k in only:
            f()
