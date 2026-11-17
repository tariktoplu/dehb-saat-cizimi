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


COMMANDS = {"manifest": cmd_manifest, "audit": cmd_audit, "splits": cmd_splits}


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
