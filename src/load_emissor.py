"""Load the EMISSOR scenarios, the agent's session log and the ground truth."""
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RUNS = {
    "speech": "speech_group3-3-b610fdd0-8074-4117-abe7-a305bb66aeca",
    "text": "text_sim_group3-3-e99817fe-a702-4f24-9686-94524a7a1489",
}
OPENING = "Hi! I would like to hear about your day"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def speaker(signal):
    for mention in signal.get("mentions", []):
        for annotation in mention.get("annotations", []):
            if annotation.get("type") == "ConversationalAgent":
                return "agent" if annotation.get("value") == "LEOLANI" else "human"
    return "unknown"


def load_text_turns(run):
    rows = []
    for s in read_json(DATA_DIR / RUNS[run] / "text.json"):
        text = s.get("seq", "")
        rows.append({"run": run, "signal_id": s["id"], "speaker": speaker(s),
                     "start_ms": s["time"]["start"], "end_ms": s["time"]["end"],
                     "text": (text if isinstance(text, str) else "".join(text)).strip(), "source": "text"})
    df = pd.DataFrame(rows).sort_values("start_ms").reset_index(drop=True)
    df["turn"] = range(1, len(df) + 1)
    return df


def load_audio_turns(run="speech"):
    rows = [{"run": run, "signal_id": s["id"], "speaker": "human",
             "start_ms": s["time"]["start"], "end_ms": s["time"]["end"],
             "file": s["files"][0] if s.get("files") else None, "source": "audio"}
            for s in read_json(DATA_DIR / RUNS[run] / "audio.json")]
    return pd.DataFrame(rows).sort_values("start_ms").reset_index(drop=True)


def load_agent_inputs(run):
    """User turns as the agent received them (text, raw ASR, ASR confidence, the question answered)."""
    session = read_json(DATA_DIR / RUNS[run] / "agent_session.json")
    return [i["input"] for i in session["inputs"] if i.get("kind") == "turn"]


def load_dialogue(run):
    """Agent turns from text.json, each followed by the user turns that answer it."""
    text = load_text_turns(run)
    agent = text[text.speaker == "agent"].reset_index(drop=True)
    start = next((i for i, t in enumerate(agent.text) if t.startswith(OPENING)), 0)
    inputs, k, rows = load_agent_inputs(run), 0, []
    for _, a in agent.iloc[start:].iterrows():
        rows.append({"speaker": "agent", "text": a.text, "start_ms": a.start_ms})
        while k < len(inputs) and inputs[k]["question"] == a.text:
            i = inputs[k]
            rows.append({"speaker": "human", "text": i["text"], "start_ms": None, "asr_raw": i.get("original_text"),
                         "asr_score": i.get("score"), "input_source": i.get("source"), "input_turn_id": i["turn_id"]})
            k += 1
    if k != len(inputs):
        raise ValueError(f"{run}: {len(inputs) - k} user turns could not be placed")
    df = pd.DataFrame(rows)
    df.insert(0, "run", run)
    df.insert(1, "turn", range(1, len(df) + 1))
    return df
