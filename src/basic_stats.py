"""Step 2 of the report: descriptive statistics over the conversations.

Writes results/basic_stats.csv, results/turns_<run>.csv and
results/turn_length_<run>.png.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from load_emissor import RUNS, load_audio_turns, load_text_turns

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
WORD = re.compile(r"[A-Za-z0-9’']+")


def add_word_features(df):
    words = df["text"].fillna("").map(WORD.findall)
    df["n_words"] = words.map(len)
    df["mean_word_len"] = words.map(lambda w: sum(map(len, w)) / len(w) if w else 0.0)
    df["duration_s"] = (df["end_ms"] - df["start_ms"]) / 1000
    return df


def summarise(df, run, audio=None):
    rows = []
    for spk, g in df.groupby("speaker"):
        all_words = sum(g["text"].map(WORD.findall), [])
        rows.append(
            {
                "run": run,
                "speaker": spk,
                "n_turns": len(g),
                "total_words": int(g["n_words"].sum()),
                "words_per_turn_mean": round(g["n_words"].mean(), 2),
                "words_per_turn_sd": round(g["n_words"].std(ddof=1), 2) if len(g) > 1 else 0,
                "words_per_turn_max": int(g["n_words"].max()),
                "mean_word_len": round(sum(map(len, all_words)) / max(len(all_words), 1), 2),
                "type_token_ratio": round(len({w.lower() for w in all_words}) / max(len(all_words), 1), 3),
            }
        )
    if audio is not None and len(audio):
        dur = (audio["end_ms"] - audio["start_ms"]) / 1000
        rows.append(
            {
                "run": run,
                "speaker": "human (audio only, no transcript)",
                "n_turns": len(audio),
                "total_words": None,
                "words_per_turn_mean": None,
                "words_per_turn_sd": None,
                "words_per_turn_max": None,
                "mean_word_len": None,
                "type_token_ratio": None,
                "audio_s_mean": round(dur.mean(), 2),
                "audio_s_total": round(dur.sum(), 2),
            }
        )
    return rows


def plot(df, run):
    fig, ax = plt.subplots(figsize=(8, 3))
    for spk, color in (("agent", "#3b6ea5"), ("human", "#d08c3a")):
        g = df[df.speaker == spk]
        ax.bar(g["turn"], g["n_words"], color=color, label=spk)
    ax.set_xlabel("Turn")
    ax.set_ylabel("Words")
    ax.set_title(f"Words per turn ({run} run)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"turn_length_{run}.png", dpi=200)
    plt.close(fig)


def main():
    rows = []
    for run in RUNS:
        df = add_word_features(load_text_turns(run))
        audio = load_audio_turns(run) if run == "speech" else None
        df.to_csv(OUT / f"turns_{run}.csv", index=False)
        dur = (df["end_ms"].max() - df["start_ms"].min()) / 1000
        print(f"{run}: {len(df)} text signals, {dur/60:.1f} min")
        rows += summarise(df, run, audio)
        plot(df, run)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "basic_stats.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
