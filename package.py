"""Pack out/ into the files the Uccharon app build expects: uccharon-audio-uk.zip and manifest.json."""
import json
import zipfile
from pathlib import Path

out, dist = Path("out"), Path("dist")
dist.mkdir(exist_ok=True)
rows = {}
for l in (out / "meta.jsonl").read_text(encoding="utf-8").splitlines():
    if l.strip():
        r = json.loads(l)
        if (out / r["file"]).exists():
            rows[r["id"] + ":uk"] = {**r, "mismatch": None, "flag": False, "expected": None, "heard": None}
with zipfile.ZipFile(dist / "uccharon-audio-uk.zip", "w", zipfile.ZIP_STORED) as z:
    for r in rows.values():
        z.write(out / r["file"], r["file"])
(dist / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
units = sum(1 for l in Path("units.jsonl").read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["role"] in ("main", "other", "x2"))
mins = sum(r["duration_ms"] for r in rows.values()) / 60000
(dist / "REPORT.md").write_text(f"# Azure audio\n\n- Clips: **{len(rows)}** of {units}\n- Audio: **{mins:.0f} minutes**\n"
                                f"- Voices: {', '.join(sorted({r['voice'] for r in rows.values()}))}\n", encoding="utf-8")
print(f"{len(rows)} of {units} clips packed")
