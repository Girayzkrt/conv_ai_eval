"""Descriptive statistics of both runs: results/basic_stats.csv, turns_<run>.csv, turn_length_<run>.png."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from load_emissor import RUNS, load_audio_turns, load_text_turns

OUT = Path(__file__).resolve().parent.parent / "results"
WORD = re.compile(r"[A-Za-z0-9’']+")


def summarise(df, run):
    rows = []
    for spk, g in df.groupby("speaker"):
        words = sum(g["text"].map(WORD.findall), [])
        rows.append({"run": run, "speaker": spk, "n_turns": len(g), "total_words": int(g["n_words"].sum()),
                     "words_per_turn_mean": round(g["n_words"].mean(), 2),
                     "words_per_turn_sd": round(g["n_words"].std(ddof=1), 2) if len(g) > 1 else 0,
                     "words_per_turn_max": int(g["n_words"].max()),
                     "mean_word_len": round(sum(map(len, words)) / max(len(words), 1), 2),
                     "type_token_ratio": round(len({w.lower() for w in words}) / max(len(words), 1), 3)})
    return rows


def audio_row(audio, run):
    duration = (audio["end_ms"] - audio["start_ms"]) / 1000
    return {"run": run, "speaker": "human (audio only, no transcript)", "n_turns": len(audio),
            "audio_s_mean": round(duration.mean(), 2), "audio_s_total": round(duration.sum(), 2)}


def plot(df, run):
    fig, ax = plt.subplots(figsize=(8, 3))
    for spk, color in (("agent", "#3b6ea5"), ("human", "#d08c3a")):
        g = df[df.speaker == spk]
        ax.bar(g["turn"], g["n_words"], color=color, label=spk)
    ax.set(xlabel="Turn", ylabel="Words", title=f"Words per turn ({run} run)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"turn_length_{run}.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for run in RUNS:
        df = load_text_turns(run)
        df["n_words"] = df["text"].map(lambda t: len(WORD.findall(t)))
        df["duration_s"] = (df["end_ms"] - df["start_ms"]) / 1000
        df.to_csv(OUT / f"turns_{run}.csv", index=False)
        print(f"{run}: {len(df)} text signals, {(df.end_ms.max() - df.start_ms.min()) / 60000:.1f} min")
        rows += summarise(df, run)
        if run == "speech":
            rows.append(audio_row(load_audio_turns(run), run))
        plot(df, run)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "basic_stats.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
