"""rapor4_kaynak.md içindeki {{T:anahtar}} / {{F:anahtar}} etiketlerini, başlık satırlarının görünme sırasına göre
numaralandırıp rapor4.md üretir. Başlık: '**{{T:x}}.** ...' ya da '![{{F:x}}. ...]'. Kullanım: python scripts/resolve_refs.py"""
import re
from pathlib import Path

d = Path(__file__).resolve().parents[1] / "docs" / "raporlar"
s = (d / "rapor4_kaynak.md").read_text(encoding="utf-8")
num = {"T": {}, "F": {}}
for m in re.finditer(r"(?m)^(?:\*\*|!\[)\{\{([TF]):(\w+)\}\}\.", s):
    num[m[1]].setdefault(m[2], len(num[m[1]]) + 1)
miss = set()
def rep(m):
    k = num[m[1]].get(m[2])
    if k is None:
        miss.add(m[0]); return m[0]
    return f"{'Tablo' if m[1] == 'T' else 'Şekil'} {k}"
LOC = {1: "de", 2: "de", 3: "te", 4: "te", 5: "te", 6: "da", 7: "de", 8: "de", 9: "da", 10: "da", 11: "de", 12: "de", 13: "te", 14: "te", 15: "te"}
def rep2(m):
    k = num[m[1]].get(m[2])
    if k is None:
        miss.add(m[0]); return m[0]
    return f"{'Tablo' if m[1] == 'T' else 'Şekil'} {k}'{LOC.get(k, 'de')}{m[3] or ''}"
s = re.sub(r"\{\{([TF]):(\w+)\}\}'(?:de|da|te|ta)(n?)", rep2, s)
out = re.sub(r"\{\{([TF]):(\w+)\}\}", rep, s)
(d / "rapor4.md").write_text(out, encoding="utf-8")
print({k: len(v) for k, v in num.items()}, "eksik:", miss)
