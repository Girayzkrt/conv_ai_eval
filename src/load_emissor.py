"""Load an EMISSOR scenario folder into a flat list of turns.

Each TextSignal in text.json becomes one row. The speaker comes from the
ConversationalAgent annotation: value "LEOLANI" is the agent, "SPEAKER" is
the human. For the speech run, the human's spoken turns are only stored as
audio signals (audio.json) without transcripts; they are loaded separately
by `load_audio_turns`.
"""
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RUNS = {
    "speech": "speech_group3-3-b610fdd0-8074-4117-abe7-a305bb66aeca",
    "text": "text_sim_group3-3-e99817fe-a702-4f24-9686-94524a7a1489",
}


def _signal_text(sig):
    seq = sig.get("seq", "")
    return seq if isinstance(seq, str) else "".join(seq)


def _speaker(sig):
    for m in sig.get("mentions", []):
        for a in m.get("annotations", []):
            if a.get("type") == "ConversationalAgent":
                return "agent" if a.get("value") == "LEOLANI" else "human"
    return "unknown"


def load_text_turns(run: str) -> pd.DataFrame:
    folder = DATA_DIR / RUNS[run]
    signals = json.loads((folder / "text.json").read_text(encoding="utf-8"))
    rows = []
    for sig in signals:
        text = _signal_text(sig).strip()
        rows.append(
            {
                "run": run,
                "signal_id": sig["id"],
                "speaker": _speaker(sig),
                "start_ms": sig["time"]["start"],
                "end_ms": sig["time"]["end"],
                "text": text,
                "source": "text",
            }
        )
    df = pd.DataFrame(rows).sort_values("start_ms").reset_index(drop=True)
    df["turn"] = range(1, len(df) + 1)
    return df


def load_audio_turns(run: str = "speech") -> pd.DataFrame:
    folder = DATA_DIR / RUNS[run]
    path = folder / "audio.json"
    if not path.exists():
        return pd.DataFrame()
    signals = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        {
            "run": run,
            "signal_id": s["id"],
            "speaker": "human",
            "start_ms": s["time"]["start"],
            "end_ms": s["time"]["end"],
            "file": s["files"][0] if s.get("files") else None,
            "source": "audio",
        }
        for s in signals
    ]
    return pd.DataFrame(rows).sort_values("start_ms").reset_index(drop=True)


def load_ground_truth() -> dict:
    return json.loads((DATA_DIR / "kofi_ground_truth.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    for r in RUNS:
        df = load_text_turns(r)
        print(r, len(df), df.speaker.value_counts().to_dict())
        print(df[["turn", "speaker", "text"]].head(8).to_string())
    print(load_audio_turns().head())
