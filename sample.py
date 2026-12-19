"""Listening sample: the same words and sentences in several voices, labelled A-E so you judge by ear only.
The key (which letter is which voice) is in key.txt - look at it after you have chosen."""
import functools
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24000
ITEMS = ["very", "west", "think", "this", "ship", "sheep", "full", "fool", "cat", "cut", "bird", "world",
         "three", "vegetable", "comfortable", "Wednesday", "thirteen", "thirty", "hospital", "university",
         "Could you say that again, please?", "I usually walk to work on Tuesdays.",
         "The weather in Melbourne changes very quickly.", "Thank you very much for coming today.",
         "Is the pool full?"]

VARIANTS = [  # (description, engine, voice, ming steps)
    ("Ming George, full quality", "ming", "UK_George", None),
    ("Ming George, fast (as in the app now)", "ming", "UK_George", 6),
    ("Ming Charlotte, full quality", "ming", "UK_Charlotte", None),
    ("Kokoro Emma", "kokoro", "bf_emma", None),
    ("Kokoro George", "kokoro", "bm_george", None),
]


def trim(x, thr=0.01):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x
    a, b = max(0, idx[0] - int(0.08 * SR)), min(len(x), idx[-1] + int(0.12 * SR))
    return x[a:b]


def main():
    import torch
    import torchaudio.functional as AF
    torch.set_num_threads(os.cpu_count())
    from kokoro import KPipeline
    kp = KPipeline(lang_code="b", repo_id="hexgrad/Kokoro-82M")
    sys.path.insert(0, str(Path("ming").resolve()))
    from ming_tts import MingTTS
    mt = MingTTS("inclusionAI/Ming-3.0-tts-0.5B", device="cpu", text_normalization=False)
    fl = mt.model.flowloss
    original_sample = fl.sample
    import inspect
    print("Ming default sampling settings:", inspect.signature(original_sample))

    def ming(text, voice, steps):
        fl.sample = functools.partial(original_sample, steps=steps) if steps else original_sample
        wav = mt.synthesize(task="IP", text=text, controls={"ip": voice}, use_zero_spk_emb=True)
        return AF.resample(wav.float().reshape(-1).cpu(), mt.sample_rate, SR).numpy()

    def kokoro(text, voice):
        parts = [r.audio.numpy() for r in kp(text, voice=voice, speed=1.0) if r.audio is not None]
        return np.concatenate(parts)

    letters = "ABCDE"
    order = list(range(len(VARIANTS)))
    random.Random(7).shuffle(order)  # so the letters don't follow the list above
    out = Path("sample")
    out.mkdir(exist_ok=True)
    key = []
    for letter, vi in zip(letters, order):
        name, engine, voice, steps = VARIANTS[vi]
        key.append(f"{letter} = {name}")
        d = out / letter
        d.mkdir(exist_ok=True)
        for i, t in enumerate(ITEMS, 1):
            x = ming(t, voice, steps) if engine == "ming" else kokoro(t, voice)
            x = trim(x.astype(np.float32))
            wav = d / f"{i:02d}.wav"
            sf.write(wav, x, SR)
            label = t if len(t) < 30 else t[:28]
            ogg = d / f"{letter}{i:02d} {label.replace('?', '').replace(',', '').replace('.', '')}.ogg"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-c:a", "libopus", "-b:a", "48k",
                            str(ogg)], check=True)
            wav.unlink()
            print(letter, i, t, flush=True)
    Path("key.txt").write_text("\n".join(key) + "\n")
    print("\n".join(key))


if __name__ == "__main__":
    main()
