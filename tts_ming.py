"""Record the app's clips with Ming at its normal quality (10 steps), British voices.

Your choice from the listening test: Charlotte (E) as the main voice, George (B) for the other person in
conversations and as the second voice for ear training. Writes out/uk/<id>.ogg and out/meta-<shard>.jsonl.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24000
VOICES = {"main": "UK_Charlotte", "other": "UK_George", "x2": "UK_George"}


def trim(x, thr=0.01):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x
    return x[max(0, idx[0] - int(0.08 * SR)): min(len(x), idx[-1] + int(0.15 * SR))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    import torchaudio.functional as AF
    torch.set_num_threads(os.cpu_count())
    sys.path.insert(0, str(Path("ming").resolve()))
    from ming_tts import MingTTS
    mt = MingTTS("inclusionAI/Ming-3.0-tts-0.5B", device="cpu", text_normalization=False)

    units = [json.loads(l) for l in Path("units.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    units = [u for u in units if u["role"] in VOICES]  # x3/x4 (extra Kokoro voices) are no longer made
    todo = units[a.shard::a.shards]
    if a.limit:
        todo = todo[:a.limit]
    out = Path("out") / "uk"
    out.mkdir(parents=True, exist_ok=True)
    meta_p = Path("out") / f"meta-{a.shard:02d}.jsonl"
    print(f"shard {a.shard}/{a.shards}: {len(todo)} clips", flush=True)
    t0 = time.time()
    with meta_p.open("w", encoding="utf-8") as meta:
        for n, u in enumerate(todo, 1):
            voice = VOICES[u["role"]]
            try:
                wav = mt.synthesize(task="IP", text=u["text"], controls={"ip": voice}, use_zero_spk_emb=True)
                x = AF.resample(wav.float().reshape(-1).cpu(), mt.sample_rate, SR).numpy().astype(np.float32)
                x = trim(np.concatenate([np.zeros(int(0.1 * SR), np.float32), x]))
                tmp = out / f"{u['id']}.wav"
                sf.write(tmp, x, SR)
                ogg = out / f"{u['id']}.ogg"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-c:a", "libopus", "-b:a", "32k",
                                str(ogg)], check=True)
                tmp.unlink()
            except Exception as e:  # keep going; the clip is listed as missing in the report
                print(f"  failed {u['id']} ({u['text'][:40]}): {e}", flush=True)
                continue
            meta.write(json.dumps({"id": u["id"], "accent": "uk", "type": u["type"], "text": u["text"], "voice": voice,
                                   "engine": "ming10", "file": f"uk/{u['id']}.ogg",
                                   "duration_ms": int(len(x) / SR * 1000)}, ensure_ascii=False) + "\n")
            meta.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} ({(time.time() - t0) / n:.1f} s per clip)", flush=True)
    print(f"done in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
