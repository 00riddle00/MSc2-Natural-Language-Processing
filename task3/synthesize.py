# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 3, parts 0-2: zero-shot speech synthesis with the pretrained YourTTS model.

Loads YourTTS through the Coqui TTS library, saves the list of supported
languages, and synthesises the English and the Lithuanian test sentences in the
voice of the reference recordings. Lithuanian is not supported by the model, so
the Lithuanian sentence is synthesised with the English language setting, as
the task requires.

Usage:
    uv run python synthesize.py

Inputs:  recordings/reference_en.wav, recordings/reference_lt.wav
Outputs: outputs/languages.json, outputs/synth_en.wav, outputs/synth_lt.wav
"""

import json
import os
import time
from pathlib import Path

import torch
from TTS.api import TTS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "tts_models/multilingual/multi-dataset/your_tts"
SENTENCES = {
    "en": "This is a test of the speech synthesis system.",
    "lt": "Tai yra šnekos sintezės sistemos testas.",
}
MODEL_LANGUAGE = {"en": "en", "lt": "en"}  # Lithuanian is unsupported: use English

REC = Path("recordings")
OUT = Path("outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    OUT.mkdir(exist_ok=True)
    os.environ.setdefault("COQUI_TOS_AGREED", "1")

    tts = TTS(model_name=MODEL_NAME).to(DEVICE)

    languages = list(tts.languages)
    vocab = set(tts.synthesizer.tts_config.characters.characters)
    vocab |= set(tts.synthesizer.tts_config.characters.punctuations)
    info = {
        "model": MODEL_NAME,
        "languages": languages,
        "lithuanian_supported": any(x.lower().startswith("lt") for x in languages),
        # Characters of each sentence that the model's character set lacks; the
        # tokenizer discards them before synthesis.
        "missing_characters": {
            lang: sorted(set(text.lower()) - vocab) for lang, text in SENTENCES.items()
        },
    }
    (OUT / "languages.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Supported languages: {languages}")
    print(f"Lithuanian supported: {info['lithuanian_supported']}")
    print(f"Characters missing from the model: {info['missing_characters']}")

    for lang, text in SENTENCES.items():
        ref = REC / f"reference_{lang}.wav"
        out = OUT / f"synth_{lang}.wav"
        start = time.time()
        tts.tts_to_file(
            text=text,
            speaker_wav=str(ref),
            language=MODEL_LANGUAGE[lang],
            file_path=str(out),
        )
        print(f"{out} written in {time.time() - start:.1f} s ({DEVICE})")


if __name__ == "__main__":
    main()
