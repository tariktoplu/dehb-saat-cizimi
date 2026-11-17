#!/usr/bin/env bash
# CPU kuyruğu: el yapımı öznitelik kolları (R0)
cd "$(dirname "$0")/.." && uv run cdt run H1 H2 H3 H4 H5 H6 H7
uv run cdt run H1 dengesizlik=smote
