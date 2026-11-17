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


COMMANDS = {"manifest": cmd_manifest, "audit": cmd_audit, "splits": cmd_splits,
            "blind-export": cmd_blind_export, "annotate": cmd_annotate, "roi-eval": cmd_roi_eval}


def main(argv=None):
    p = argparse.ArgumentParser(prog="cdt")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in COMMANDS:
        sp = sub.add_parser(name)
        sp.add_argument("--force", action="store_true")
        sp.add_argument("rest", nargs="*")
    _register_more(sub)
    args = p.parse_args(argv)
    COMMANDS[args.cmd](args)


def _register_more(sub):  # sonraki görevler komut ekler
    pass


if __name__ == "__main__":
    main()
