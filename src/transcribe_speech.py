"""Re-transcribe the human audio of the speech run with faster-whisper (small.en).

Writes results/speech_transcripts.csv and results/turns_speech_merged.csv (agent text and transcripts in time order).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from faster_whisper import WhisperModel
from scipy.io import wavfile
from scipy.signal import resample_poly

from load_emissor import DATA_DIR, RUNS, load_audio_turns, load_text_turns

OUT = Path(__file__).resolve().parent.parent / "results"
MODEL = "small.en"


def load_wav(path):
    """Mono float32 audio at 16 kHz."""
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    return x.astype(np.float32)


def main():
    audio = load_audio_turns("speech").dropna(subset=["file"]).reset_index(drop=True)
    model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    texts = []
    for f in audio["file"]:
        segments, _ = model.transcribe(load_wav(DATA_DIR / RUNS["speech"] / f), beam_size=5, language="en")
        texts.append(" ".join(s.text.strip() for s in segments).strip())
    audio["text"] = texts
    audio["asr_model"] = f"faster-whisper/{MODEL}"
    audio.to_csv(OUT / "speech_transcripts.csv", index=False)

    merged = pd.concat([load_text_turns("speech"), audio], ignore_index=True)
    merged = merged.sort_values("start_ms").reset_index(drop=True)
    merged["turn"] = range(1, len(merged) + 1)
    merged.to_csv(OUT / "turns_speech_merged.csv", index=False)
    print(merged[["turn", "speaker", "source", "text"]].to_string(max_colwidth=110))


if __name__ == "__main__":
    main()
