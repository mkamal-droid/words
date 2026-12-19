"""Record the app's clips with Microsoft Azure's British neural voices.

Reads units.jsonl, writes out/uk/<id>.ogg and out/meta.jsonl. Skips clips already in out/ (so a run can
continue where the last one stopped) and stops cleanly after --minutes, leaving the rest for the next part.
The Azure key and region come from the AZURE_SPEECH_KEY and AZURE_SPEECH_REGION secrets; they are never printed.

Free tier (F0): 0.5 million characters a month and 20 requests a minute. It can't be charged: when the
free allowance is used up, Azure refuses further requests until the next month.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

import requests

# main voice, the other person in conversations, and three more voices for ear training
VOICES = {
    "main": "en-GB-RyanNeural",
    "other": "en-GB-SoniaNeural",
    "x2": "en-GB-SoniaNeural",
    "x3": "en-GB-ThomasNeural",
    "x4": "en-GB-LibbyNeural",
}
SAMPLE_VOICES = ["en-GB-RyanNeural", "en-GB-SoniaNeural", "en-GB-ThomasNeural", "en-GB-LibbyNeural",
                 "en-GB-OliviaNeural", "en-GB-AlfieNeural"]
SAMPLE_TEXT = ["very", "west", "think", "this", "ship", "sheep", "full", "fool", "cat", "cut", "bird", "world",
               "three", "vegetable", "comfortable", "Wednesday",
               "Could you say that again, please?", "I usually walk to work on Tuesdays.",
               "The weather in Melbourne changes very quickly.",
               "Thank you very much for coming today."]
FORMAT = "ogg-24khz-16bit-mono-opus"


def ssml(text: str, voice: str, letter: str | None = None) -> str:
    body = f'<say-as interpret-as="characters">{escape(letter)}</say-as>' if letter else escape(text)
    return (f"<speak version='1.0' xml:lang='en-GB'><voice name='{voice}'>"
            f"<prosody rate='-5%'>{body}</prosody></voice></speak>")


class Azure:
    def __init__(self):
        key, region = os.environ.get("AZURE_SPEECH_KEY"), os.environ.get("AZURE_SPEECH_REGION")
        if not key or not region:
            sys.exit("Add the AZURE_SPEECH_KEY and AZURE_SPEECH_REGION secrets to the repo first.")
        self.url = f"https://{region.strip()}.tts.speech.microsoft.com/cognitiveservices/v1"
        self.s = requests.Session()
        self.s.headers.update({"Ocp-Apim-Subscription-Key": key.strip(), "Content-Type": "application/ssml+xml",
                               "X-Microsoft-OutputFormat": FORMAT, "User-Agent": "uccharon-words"})
        self.last = 0.0

    def say(self, body: str) -> bytes:
        for attempt in range(8):
            wait = 3.1 - (time.time() - self.last)  # free tier: 20 requests per 60 seconds
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            r = self.s.post(self.url, data=body.encode("utf-8"), timeout=60)
            if r.status_code == 200 and r.content:
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
            if r.status_code in (401, 403):
                sys.exit(f"Azure refused the key ({r.status_code}). Check the secrets, or the free allowance "
                         f"for this month may be used up.")
            raise RuntimeError(f"Azure error {r.status_code}: {r.text[:200]}")
        raise RuntimeError("Azure kept refusing (too many requests)")


def duration_ms(path: Path) -> int:
    from mutagen.oggopus import OggOpus
    return int(OggOpus(path).info.length * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=330, help="stop after this long (GitHub jobs end at 6 h)")
    ap.add_argument("--sample", action="store_true", help="only make a short listening sample in 6 voices")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    az = Azure()
    out = Path("out")
    (out / "uk").mkdir(parents=True, exist_ok=True)

    if a.sample:
        sd = Path("sample")
        sd.mkdir(exist_ok=True)
        for v in SAMPLE_VOICES:
            for i, t in enumerate(SAMPLE_TEXT):
                (sd / f"{v.split('-')[2].replace('Neural', '')}_{i + 1:02d}.ogg").write_bytes(az.say(ssml(t, v)))
        print(f"Sample: {len(SAMPLE_VOICES)} voices x {len(SAMPLE_TEXT)} items")
        return

    units = [json.loads(l) for l in Path("units.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    meta_p = out / "meta.jsonl"
    done = set()
    if meta_p.exists():
        done = {json.loads(l)["id"] for l in meta_p.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [u for u in units if u["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(done)} clips already made, {len(todo)} to go")
    start = time.time()
    made = 0
    with meta_p.open("a", encoding="utf-8") as meta:
        for u in todo:
            if time.time() - start > a.minutes * 60:
                print(f"Time is up for this part: made {made}, {len(todo) - made} left for the next part")
                break
            voice = VOICES[u["role"]]
            f = out / "uk" / f"{u['id']}.ogg"
            try:
                f.write_bytes(az.say(ssml(u["text"], voice, u.get("letter"))))
            except RuntimeError as e:
                print(f"  skipped {u['id']} ({u['text'][:40]}): {e}")
                continue
            meta.write(json.dumps({"id": u["id"], "accent": "uk", "type": u["type"], "text": u["text"],
                                   "voice": voice, "engine": "azure", "file": f"uk/{u['id']}.ogg",
                                   "duration_ms": duration_ms(f)}, ensure_ascii=False) + "\n")
            meta.flush()
            made += 1
            if made % 200 == 0:
                print(f"  {made} made ({(time.time() - start) / 60:.0f} min)")
    left = len([u for u in units if u["id"] not in done]) - made
    Path("left.txt").write_text(str(max(0, left)))
    print(f"Made {made} clips. Left: {max(0, left)}")


if __name__ == "__main__":
    main()
