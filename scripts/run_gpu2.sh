#!/usr/bin/env bash
# GPU kuyruğu (devam): YOLO saat dedektörü, YOLO11 kolları, ince ayar. Tek başına çalıştırın (bellek).
cd "$(dirname "$0")/.." && uv run cdt y0
uv run cdt run Y2 Y1a Y1b Y3 Y4 Y5 T1 T2 T3 T4
