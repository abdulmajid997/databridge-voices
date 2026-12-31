"""Robot checker: the Databridge Pidgin voice says words, two Pidgin listeners write what they hear.

A word is flagged when it is usually not heard. A person must still listen and decide.
"""
import difflib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from transformers import pipeline

PACK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CLIPS = OUT / "clips"
CLIPS.mkdir(parents=True, exist_ok=True)

SENTENCES = ["Di word wey I talk na {} today.", "Abeg make you check {} well."]
LISTENERS = ["KhayaAI/w2v-bert-pcm", "asr-nigerian-pidgin/pidgin-wav2vec2-xlsr53"]
RESPELLED = {"tablet": "tab-let"}  # the same as Speech.kt


def tokenizer():
    """A copy of VoiceTokenizer.kt."""
    rows = [line.split("\t", 1) for line in (PACK / "vocab.tsv").read_text(encoding="utf-8").split("\n") if line]
    ids = {piece: i for i, (_, piece) in enumerate(rows)}
    scores = [float(s) for s, _ in rows]
    longest, unknown = max(map(len, ids)), min(scores) - 10

    def word(w):
        n = len(w)
        best, start, piece = [0.0] + [-1e30] * n, [0] * (n + 1), [-1] * (n + 1)

        def reach(a, b, score, i):
            if best[a] + score > best[b]:
                best[b], start[b], piece[b] = best[a] + score, a, i

        for i in range(n):
            for end in range(i + 1, min(n, i + longest) + 1):
                if w[i:end] in ids:
                    reach(i, end, scores[ids[w[i:end]]], ids[w[i:end]])
            if w[i] not in ids:
                reach(i, i + 1, unknown, -1)
        cuts, at = [], n
        while at > 0:
            cuts.append((start[at], at, piece[at]))
            at = start[at]
        out = []
        for a, b, i in reversed(cuts):
            out += [i] if i >= 0 else [ids.get("<0x%02X>" % x, 0) for x in w[a:b].encode()]
        return out

    return lambda text: [i for w in re.findall("▁[^▁]*", "▁" + text.replace(" ", "▁")) for i in word(w)]


encode = tokenizer()
read = lambda name: np.fromfile(PACK / name, dtype="<f4")
table = read("words.bin").reshape(-1, 1024)
before = np.concatenate([read("start.bin"), read("voice-pcm.bin")])
after = read("end.bin")
talk, flow, sound = (ort.InferenceSession(str(PACK / f"{n}.onnx")) for n in ("talk", "flow", "sound"))


def speak(text, seed):
    """A copy of VoiceEngine.java."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([before, table[encode(f"<pcm> {text}")].ravel(), after]).reshape(1, -1, 1024)
    shape = talk.get_inputs()[1].shape
    past = np.zeros((shape[0], 1, shape[2], 0, shape[4]), np.float32)
    latents = []
    for _ in range(375):
        z, past = talk.run(None, {"x": x.astype(np.float32), "past": past})
        noise = (rng.standard_normal((1, 32)) * 0.3 ** 0.5).astype(np.float32)
        latent, eos, nxt = flow.run(None, {"z": z, "noise": noise})
        if eos.ravel()[0] > -1.0:
            break
        latents.append(latent.ravel())
        x = nxt.reshape(1, 1, 1024)
    if len(latents) < 2:
        return np.zeros(2400, np.float32)
    audio = sound.run(None, {"latents": np.stack(latents)[None]})[0].ravel()
    peak = np.abs(audio).max()
    return audio * (0.9 / peak) if peak > 0.9 else audio


def plain(word):
    """Spelling differences that sound the same should not count."""
    w = re.sub(r"[^a-z]", "", word.lower())
    for a, b in (("tion", "shon"), ("ck", "k"), ("ph", "f"), ("th", "t"), ("ou", "ao"), ("c", "k"), ("ee", "i"), ("oo", "u")):
        w = w.replace(a, b)
    w = re.sub(r"ing$", "in", w)
    return re.sub(r"(.)\1", r"\1", w)


def closeness(word, heard):
    """How near the best one or two heard words come to the wanted word (1 = exact)."""
    tokens = heard.lower().split()
    tries = tokens + [a + b for a, b in zip(tokens, tokens[1:])]
    return max((difflib.SequenceMatcher(None, plain(word), plain(t)).ratio() for t in tries), default=0.0)


words = sorted(set((Path(__file__).parent / "words.txt").read_text().split()))
clips = []
for n, word in enumerate(words):
    for k, sentence in enumerate(SENTENCES):
        audio = speak(sentence.format(RESPELLED.get(word, word)), seed=1000 * n + k)
        name = f"{word}-{k + 1}.wav"
        sf.write(CLIPS / name, audio, 24000, subtype="PCM_16")
        clips.append({"word": word, "file": name, "said": sentence.format(word), "heard": [], "score": []})
    print("spoken", n + 1, "of", len(words), word, flush=True)

for model in LISTENERS:
    listen = pipeline("automatic-speech-recognition", model=model)
    for c in clips:
        audio, rate = sf.read(CLIPS / c["file"], dtype="float32")
        short = np.interp(np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio).astype(np.float32)
        heard = listen({"raw": short, "sampling_rate": 16000})["text"]
        c["heard"].append(heard)
        c["score"].append(round(closeness(c["word"], heard), 2))
    print("listened with", model, flush=True)

result = []
for word in words:
    mine = [c for c in clips if c["word"] == word]
    scores = [s for c in mine for s in c["score"]]
    result.append({"word": word, "heard_times": sum(s >= 0.75 for s in scores), "of": len(scores),
                   "average": round(sum(scores) / len(scores), 2), "clips": mine})
result.sort(key=lambda r: (r["heard_times"], r["average"]))
(OUT / "report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
bad = [r for r in result if r["heard_times"] <= 1]
print(f"FLAGGED {len(bad)} of {len(words)}:", " ".join(r["word"] for r in bad))
