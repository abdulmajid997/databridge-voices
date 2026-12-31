"""Turns MIST-TTS-Mini into the voice pack that the Databridge app downloads."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

import export

REPO = "olaverse/MIST-TTS-Mini-1.0"
VOICES = {"yor": "yetunde", "hau": "zainab", "ibo": "adaeze", "pcm": "blessing"}
CHECK = {"yor": "Ẹ káàárọ̀, ṣé dáadáa ni?", "hau": "Ina kwana? Yaya aiki?",
         "ibo": "Ụtụtụ ọma. Kedu ka ị mere?", "pcm": "Good morning. How you dey today?"}

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
src = {f: Path(hf_hub_download(REPO, f)) for f in
       ("config.yaml", "generate.py", "voices.safetensors", "tokenizer.json", "LICENSE", "NOTICE")}
sys.path.insert(0, str(src["generate.py"].parent))
import generate  # noqa: E402  the model author's own script

model = generate.load(str(src["config.yaml"]), "cpu")
fl = model.flow_lm
voices = load_file(src["voices.safetensors"])


def write(name, tensor):
    tensor.detach().float().numpy().astype("<f4").tofile(out / name)


with torch.no_grad():
    vocab = json.loads(src["tokenizer.json"].read_text(encoding="utf-8"))["model"]["vocab"]
    assert not any("\n" in t or "\t" in t for t, _ in vocab)
    (out / "vocab.tsv").write_text("".join(f"{score}\t{t}\n" for t, score in vocab), encoding="utf-8")
    words = fl.conditioner(torch.arange(len(vocab))[None])[0]
    start = fl.bos_before_voice[0]
    end = fl.input_linear(fl.bos_emb.view(1, -1))
    write("words.bin", words)
    write("start.bin", start)
    write("end.bin", end)
    for lang, who in VOICES.items():
        voice = F.linear(voices[who].to(fl.speaker_proj_weight), fl.speaker_proj_weight)
        write(f"voice-{lang}.bin", voice)
        # The app glues these pieces together itself: check that it gives what the model expects.
        ids = torch.tensor(fl.conditioner.tokenizer.encode(f"<{lang}> {CHECK[lang]}"))
        want = torch.cat([start, voice, fl.conditioner(ids[None])[0], end])
        got = torch.cat([start, voice, words[ids], end])
        assert want.shape == got.shape and float((want - got).abs().max()) < 1e-5, lang

export.export(fl, model.mimi, out)
export.check(fl, model.mimi, out)
export.shrink(out)
for name in ("LICENSE", "NOTICE"):
    shutil.copy(src[name], out / f"MIST-{name}.txt")

lines = []
for f in sorted(out.iterdir()):
    lines.append(f"{f.stat().st_size} {hashlib.sha256(f.read_bytes()).hexdigest()} {f.name}")
(out / "files.txt").write_text("\n".join(lines) + "\n")
print((out / "files.txt").read_text())
print("TOTAL", sum(f.stat().st_size for f in out.iterdir()))
