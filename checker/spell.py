"""Says each word with several spellings, so a person can pick the best one by ear."""
from pathlib import Path

source = (Path(__file__).parent / "check.py").read_text()
exec(source[:source.index("def plain")])  # the voice, exactly as the checker uses it

TRIES = [
    ("phone", "Abeg help me charge my {}.", ["fohn", "foh-n", "fo-wn", "fôn", "fawn", "foone"]),
    ("mobile", "I don buy {} data today.", ["mo-byle", "mobyl", "mo-bayl", "mobael", "mo bile"]),
]
for word, sentence, spellings in TRIES:
    for n, spelling in enumerate(spellings):
        for take in (1, 2):
            sf.write(CLIPS / f"{word}-{n}-{take}.wav", speak(sentence.format(spelling), seed=take), 24000, subtype="PCM_16")
    print("done", word, flush=True)
(OUT / "tries.json").write_text(json.dumps(TRIES))
