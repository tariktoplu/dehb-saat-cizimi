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


COMMANDS = {"manifest": cmd_manifest, "audit": cmd_audit}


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
