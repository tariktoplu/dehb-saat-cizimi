"""Komut satırı: cdt <komut>."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

from cdt.config import ROOT, load_yaml


def run_dir(name: str):
    d = ROOT / "runs" / f"{dt.date.today():%Y%m%d}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_manifest(args):
    from cdt.data import build_manifest
    cfg = load_yaml("configs/data.yaml")
    out = ROOT / cfg["manifest"]
    if out.exists() and not args.force:
        sys.exit(f"{out} zaten var; değiştirmek için --force (veri değiştiyse yeni sürüm adı tercih edin)")
    df = build_manifest(ROOT / cfg["data_dir"])
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} görüntü → {out}")
    print(df.groupby(["label_name", "session"]).size().to_string())


def cmd_audit(args):
    from cdt.audit import run_audit
    from cdt.data import load_manifest
    rep = run_audit(load_manifest(), run_dir("audit"))
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))


def cmd_splits(args):
    import pandas as pd

    from cdt.data import load_manifest
    from cdt.splits import make_outer_splits
    cfg, ev = load_yaml("configs/data.yaml"), load_yaml("configs/eval.yaml")
    name = args.rest[0] if args.rest else cfg["splits"]
    out = ROOT / name
    if out.exists() and not args.force:
        sys.exit(f"{out} zaten var ve değişmez; yeni sürüm için farklı ad verin (ör. manifests/splits_v2.csv)")
    m = load_manifest()
    groups = None
    gpath = ROOT / "manifests/groups_v1.csv"
    if "v2" in name and gpath.exists():
        groups = pd.read_csv(gpath).set_index("image_id")["group"]
    sp = make_outer_splits(m, ev["n_splits"], ev["n_repeats"], ev["seed"], groups)
    sp.to_csv(out, index=False)
    chk = sp.merge(m, on="image_id").groupby(["repeat", "fold"])["label"].agg(["size", lambda s: (s == 0).sum()])
    print(f"{len(sp)} satır → {out}; fold başına sağlam sayıları: {sorted(set(chk.iloc[:, 1]))}")


def cmd_blind_export(args):
    from cdt.data import load_manifest
    from cdt.roi import export_blind
    cfg = load_yaml("configs/data.yaml")
    out, mp = ROOT / cfg["blind_dir"], ROOT / cfg["blind_map"]
    if mp.exists() and not args.force:
        sys.exit(f"{mp} zaten var (etiketler buna bağlı); yeniden üretmek için --force")
    bm = export_blind(load_manifest(), out, mp, seed=load_yaml("configs/eval.yaml")["seed"])
    print(f"{len(bm)} görüntü → {out} (etiket ve özgün ad içermez)")


def cmd_annotate(args):
    from cdt.annotate import run_annotator
    cfg = load_yaml("configs/data.yaml")
    run_annotator(ROOT / cfg["blind_dir"], ROOT / cfg["roi_labels"])


def cmd_roi_eval(args):
    import pandas as pd

    from cdt.data import load_image, load_manifest, resolve
    from cdt.roi import detect_clock_classic, iou, load_roi_table
    cfg, rcfg = load_yaml("configs/data.yaml"), load_yaml("configs/roi.yaml")
    m = load_manifest()
    rows = []
    for r in m.itertuples():
        b = detect_clock_classic(load_image(resolve(r.path)), rcfg)
        rows.append({"image_id": r.image_id, "found": b is not None,
                     **dict(zip(["xc", "yc", "w", "h"], b or (None,) * 4))})
    r1 = pd.DataFrame(rows)
    d = run_dir("roi_R1")
    r1.to_csv(d / "boxes.csv", index=False)
    rep = {"n": len(r1), "found": int(r1.found.sum())}
    lab = ROOT / cfg["roi_labels"]
    if lab.exists() and any(lab.glob("*.txt")):
        r0 = load_roi_table(lab, pd.read_csv(ROOT / cfg["blind_map"], dtype={"blind_id": str}))
        j = r0.merge(r1, on="image_id", suffixes=("_r0", "_r1"))
        ious = [iou(tuple(x[f"{k}_r0"] for k in "xc yc w h".split()),
                    tuple(x[f"{k}_r1"] for k in "xc yc w h".split())) if x.found else 0.0
                for _, x in j.iterrows()]
        j["iou"] = ious
        j[["image_id", "iou"]].to_csv(d / "iou.csv", index=False)
        rep.update(iou_mean=float(pd.Series(ious).mean()),
                   success_rate=float((pd.Series(ious) >= rcfg["iou_success"]).mean()))
    (d / "roi_eval.json").write_text(json.dumps(rep, indent=2))
    print(rep)


def cmd_preprocess_qc(args):
    import pandas as pd

    from cdt.data import load_image, load_manifest, resolve
    from cdt.preprocess import preprocess
    from cdt.roi import crop_clock
    source = args.rest[0] if args.rest else "R0"
    pcfg, rcfg = load_yaml("configs/preprocess.yaml"), load_yaml("configs/roi.yaml")
    boxes = roi_boxes(source)
    m = load_manifest()
    rows = []
    for r in m.itertuples():
        b = boxes.get(r.image_id)
        if b is None:
            rows.append({"image_id": r.image_id, "variant": "-", "valid": False, "reason": "saat_bulunamadi"})
            continue
        crop = crop_clock(load_image(resolve(r.path)), b, rcfg["crop_margin"])
        for v in ["P0", "P1", "P2", "P3"]:
            res = preprocess(crop, v, pcfg["sizes"]["cnn"], pcfg)
            rows.append({"image_id": r.image_id, "variant": v, "valid": res.valid, "reason": res.reason,
                         "ink_ratio": res.ink_ratio, "crop_side": crop.shape[0]})
    df = pd.DataFrame(rows)
    d = run_dir(f"preprocess_qc_{source}")
    df.to_csv(d / "qc.csv", index=False)
    p1 = df[df.variant == "P1"]
    rep = {"source": source, "n_invalid": int((~df.valid).sum()),
           "reasons": df.loc[~df.valid, "reason"].value_counts().to_dict(),
           "ink_ratio": p1["ink_ratio"].describe().round(4).to_dict(),
           "crop_side": p1["crop_side"].describe().round(0).to_dict()}
    (d / "qc.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(rep)


def roi_boxes(source: str) -> dict:
    """image_id → Box. R0: kullanıcı kutuları; R1: son roi_R1 koşusu; R2: son Y0 koşusu."""
    import pandas as pd

    from cdt.roi import load_roi_table
    cfg = load_yaml("configs/data.yaml")
    if source == "R0":
        t = load_roi_table(ROOT / cfg["roi_labels"], pd.read_csv(ROOT / cfg["blind_map"], dtype={"blind_id": str}))
    else:
        pattern = {"R1": "*_roi_R1/boxes.csv", "R2": "*_Y0_*/boxes.csv"}[source]
        runs = sorted((ROOT / "runs").glob(pattern))
        if not runs:
            raise FileNotFoundError(f"{source} kutuları yok ({pattern})")
        t = pd.read_csv(runs[-1])
        if "found" in t:
            t = t[t.found.astype(bool)]
    return {r.image_id: (r.xc, r.yc, r.w, r.h) for r in t.itertuples()}


def cmd_run(args):
    """cdt run H1 F1 ...  [--set anahtar=değer ...] [--repeats 0,1,2]"""
    from cdt.evaluate import run_experiment
    ids = [a for a in args.rest if "=" not in a and not a.startswith("@")]
    overrides = dict(a.split("=", 1) for a in args.rest if "=" in a)
    repeats = [int(x) for x in args.repeats.split(",")] if args.repeats else None
    for i in ids:
        import os
        parts = [f"{k}={v}" for k, v in overrides.items()]
        if os.environ.get("CDT_SUBSET"):
            parts.append(os.environ["CDT_SUBSET"])
        tag = i + ("@" + ",".join(parts) if parts else "")
        d = run_experiment(i, repeats=repeats, tag=tag, overrides=overrides or None)
        m = json.loads((d / "metrics.json").read_text())
        print(f"{tag:28s} AUC {m['auc_mean']:.3f}±{m['auc_sd']:.3f}  BA {m['bal_acc_mean']:.3f}  "
              f"MCC {m['mcc_mean']:.3f}  sens {m['sensitivity_mean']:.2f} spec {m['specificity_mean']:.2f}  "
              f"n_unavail {m['n_unavailable']}  → {d.name}", flush=True)


def cmd_summary(args):
    from cdt.evaluate import summary_table
    dirs = sorted(d for d in (ROOT / "runs").glob("*_splits_v1") if d.is_dir())
    latest = {}
    for d in dirs:  # aynı adlı koşuların en yenisi
        latest[d.name.split("_", 1)[1]] = d
    t = summary_table(list(latest.values()))
    out = ROOT / "runs" / "summary.csv"
    t.to_csv(out, index=False)
    cols = ["exp_id", "rol", "tekrar", "auc", "auc_sd", "auc_ci95_lo", "auc_ci95_hi", "bal_acc", "mcc",
            "sensitivity", "specificity", "n_unavailable"]
    print(t[cols].round(3).to_string(index=False) if len(t) else "koşu yok")
    print(f"→ {out}")


def cmd_y0(args):
    from cdt.yolo_arms import run_y0
    print(run_y0(int(args.rest[0]) if args.rest else 0))


def cmd_ensemble(args):
    from cdt.ensemble import run_ensemble
    for e in args.rest:
        d = run_ensemble(e)
        m = json.loads((d / "metrics.json").read_text())
        print(f"{e}: AUC {m['auc_mean']:.3f}±{m['auc_sd']:.3f} BA {m['bal_acc_mean']:.3f} MCC {m['mcc_mean']:.3f} → {d.name}")


def cmd_perm(args):
    """cdt perm H1 F1 [roi=R1]"""
    import dataclasses

    from cdt import ensemble
    from cdt.config import get_experiment
    ov = dict(a.split("=", 1) for a in args.rest if "=" in a)
    for e in [a for a in args.rest if "=" not in a]:
        if ov:
            orig = get_experiment
            exp = dataclasses.replace(orig(e), **ov)
            ensemble.get_experiment = lambda _id, exp=exp: exp
        print(ensemble.run_permutation(e))


def cmd_compare(args):
    """cdt compare REF_RUN_ADI DIGER1 DIGER2 ...  (ad: tarih ve _splits_v1 olmadan, ör. F1@roi=R1)"""
    from cdt.ensemble import comparison_table, latest_run
    ref, others = args.rest[0], args.rest[1:]
    t = comparison_table(latest_run(ref), [latest_run(o) for o in others])
    print(t.round(3).to_string(index=False))


def cmd_export(args):
    from cdt.predict import export_final_model
    export_final_model(args.rest[0], ROOT / "models" / "final")
    print(f"{args.rest[0]} → models/final")


def cmd_tables(args):
    """runs/summary.csv'den rapor tablolarını üretir → docs/raporlar/tablolar.md"""
    import pandas as pd
    cmd_summary(args)
    t = pd.read_csv(ROOT / "runs" / "summary.csv")
    t["ana_ad"] = t["run"].str.split("_", n=1).str[1].str.replace("_splits_v1", "", regex=False)
    f = lambda r, k: f"{r[k]:.3f} ± {r[k + '_sd']:.3f}"
    head = ["| Deney | Rol | Tekrar | AUC | AUC %95 GA | Dengeli doğruluk | MCC | Duyarlılık | Özgüllük | Özgüllük GA |",
            "|---|---|---|---|---|---|---|---|---|---|"]

    def rows(df):
        return [f"| {r.ana_ad} | {r.rol} | {r.tekrar} | {f(r, 'auc')} | {r.auc_ci95_lo:.2f}–{r.auc_ci95_hi:.2f} | "
                f"{f(r, 'bal_acc')} | {f(r, 'mcc')} | {r.sensitivity:.2f} | {r.specificity:.2f} | "
                f"{r.spec_wilson_lo:.2f}–{r.spec_wilson_hi:.2f} |" for _, r in df.sort_values(["kol", "ana_ad"]).iterrows()]
    main, var = t[~t.ana_ad.str.contains("@")], t[t.ana_ad.str.contains("@")]
    lines = ["Değerler: tekrarlı tabakalı 5-katlı CV (klasik kollarda 10, derin kollarda 3 tekrar); tekrar ortalaması ± SD. "
             "AUC %95 GA: tekrar-ortalaması görüntü olasılıkları üzerinde tabakalı bootstrap. Özgüllük GA: Wilson "
             "(n = 10 sağlam). Saat bölgesi: elle çizilen kutu (R0). Tablolar `uv run cdt tables` ile otomatik üretilir.", "",
             "**Tablo 1. Ana sonuçlar**", ""] + head + rows(main)
    if len(var):
        lines += ["", "**Tablo 2. Varyant ve duyarlılık koşuları** (`@roi=R1`: otomatik bulucu kutuları; "
                  "`@session=20220103`: yalnızca tek çekim oturumu, 39 DEHB + 5 sağlam; `@dengesizlik=smote`)", ""] + head + rows(var)
    out = ROOT / "docs" / "raporlar" / "tablolar.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {out}")


def cmd_controls(args):
    """Her kolu K1 ve K2 kontrollerine karşı eşli bootstrap ile karşılaştırır → docs/raporlar/kontroller.md"""
    from cdt.ensemble import comparison_table, latest_run
    arms = args.rest or ["H1", "H4", "H7", "H9", "H10", "H11", "H13", "H14", "H15", "F1", "F2", "F5", "F6", "F12",
                         "F14", "F16", "F17", "F18", "F19", "F21", "F22", "F23", "F24", "F25", "F26", "F27",
                         "F28", "F29", "F30", "F31", "F32", "F33", "E2", "E3", "E4", "E5", "E6", "E7", "Y1a", "Y1b", "Y2", "T1"]
    lines = ["**Tablo 3. Kolların kontrol modellerine karşı farkı** (ΔAUC = kol − kontrol; eşli tabakalı bootstrap "
             "%95 GA, ortak tekrarlar üzerinde)", "",
             "| Kol | ΔAUC (kol − K1) | %95 GA | ΔAUC (kol − K2) | %95 GA | K1 ve K2'yi geçiyor mu? |",
             "|---|---|---|---|---|---|"]
    for a in arms:
        try:
            run = latest_run(a)
        except FileNotFoundError:
            continue
        r1 = comparison_table(run, [latest_run("K1")]).iloc[0]
        r2 = comparison_table(run, [latest_run("K2")]).iloc[0]
        ok = r1.delta_auc_lo > 0 and r2.delta_auc_lo > 0
        lines.append(f"| {a} | {r1.delta_auc:+.3f} | {r1.delta_auc_lo:+.2f} – {r1.delta_auc_hi:+.2f} | {r2.delta_auc:+.3f} | "
                     f"{r2.delta_auc_lo:+.2f} – {r2.delta_auc_hi:+.2f} | {'Evet' if ok else 'Hayır'} |")
    out = ROOT / "docs" / "raporlar" / "kontroller.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


COMMANDS = {"tables": cmd_tables, "controls": cmd_controls, "export": cmd_export, "y0": cmd_y0, "ensemble": cmd_ensemble, "perm": cmd_perm, "compare": cmd_compare, "manifest": cmd_manifest, "audit": cmd_audit, "splits": cmd_splits, "preprocess-qc": cmd_preprocess_qc,
            "run": cmd_run, "summary": cmd_summary,
            "blind-export": cmd_blind_export, "annotate": cmd_annotate, "roi-eval": cmd_roi_eval}


def cmd_serve(args):
    """GPU'suz CPU sunucuda FastAPI REST API ve mobil PWA arayüzünü başlatır."""
    import os
    import uvicorn
    host = args.rest[0] if len(args.rest) > 0 else "0.0.0.0"
    port = int(args.rest[1]) if len(args.rest) > 1 else 8000
    workers = int(args.rest[2]) if len(args.rest) > 2 else 1
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    uvicorn.run("cdt.api:app", host=host, port=port, workers=workers)


def cmd_benchmark_cpu(args):
    """Dışa aktarılan modelin GPU'suz CPU çıkarım süresini (ms) sentetik sayfa üzerinde ölçer."""
    from pathlib import Path
    import tempfile
    import time
    import cv2
    from cdt.predict import analyze
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.synthetic import make_clock, make_page

    mdir = ROOT / "models" / "final"
    if not (mdir / "meta.yaml").exists():
        sys.exit(f"{mdir} yok; önce 'cdt export <DENEY_ID>' çalıştırın")
    page, _ = make_page(make_clock(420, seed=5), seed=5)
    with tempfile.NamedTemporaryFile(suffix=".jpg") as f:
        cv2.imwrite(f.name, page)
        analyze(Path(f.name), mdir, detector_mode="classic")  # ısınma
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            r = analyze(page, mdir, detector_mode="classic")
            times.append((time.perf_counter() - t0) * 1000.0)
    print(f"CPU çıkarım (detector=classic, 5 tekrar): ort={sum(times)/len(times):.1f} ms "
          f"min={min(times):.1f} ms max={max(times):.1f} ms status={r.status}")


COMMANDS["serve"] = cmd_serve
COMMANDS["benchmark-cpu"] = cmd_benchmark_cpu


def main(argv=None):
    p = argparse.ArgumentParser(prog="cdt")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("--force", action="store_true")
        sp.add_argument("--repeats", default=None)
        sp.add_argument("rest", nargs="*")
    _register_more(sub)
    args = p.parse_args(argv)
    COMMANDS[args.cmd](args)


def _register_more(sub):  # sonraki görevler komut ekler
    pass


if __name__ == "__main__":
    main()
