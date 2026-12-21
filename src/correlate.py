"""Align knowledge per user turn with the conversation metrics.

Writes results/aligned_<run>.csv, correlations.csv (Spearman), shifts.csv (turns outside mean ± 1 SD) and
flow_<run>.png.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

from load_emissor import RUNS

OUT = Path(__file__).resolve().parent.parent / "results"
KNOWLEDGE = "nr_of_correct_roles_jaccard"
METRICS = ["user_words", "asr_score", "user_da_score", "user_llh", "user_llm_coherence",
           "q_da_score", "q_llh", "q_llm_coherence", "q_words"]


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def align(run):
    conv = pd.read_csv(OUT / f"conv_{run}.csv")
    know = pd.read_csv(OUT / "knowledge_per_turn.csv")
    know = {norm(r["Response"]): r for r in know[know.run == run].to_dict("records")}
    rows = []
    for i, r in conv.iterrows():
        if r.speaker != "human":
            continue
        q = conv.iloc[i - 1] if i > 0 and conv.iloc[i - 1].speaker == "agent" else None
        k = know.get(norm(r.text), {})
        rows.append({
            "run": run, "turn": r.turn, "user_text": r.text, "question": None if q is None else q.text,
            "roles_extracted": k.get("nr_of_roles", 0) or 0,
            "events_extracted": k.get("nr_of_events", 0) or 0,
            "knowledge": k.get(KNOWLEDGE, 0) or 0,
            "user_words": len(str(r.text).split()),
            "asr_score": r.get("asr_score") if r.get("input_source") == "local_whisper" else None,
            "user_da": r.get("dialogue_act"), "user_da_score": r.get("da_score"),
            "user_llh": r.get("llh"), "user_llm_coherence": r.get("llm_coherence"),
            "q_da": None if q is None else q.get("dialogue_act"),
            "q_da_score": None if q is None else q.get("da_score"),
            "q_llh": None if q is None else q.get("llh"),
            "q_llm_coherence": None if q is None else q.get("llm_coherence"),
            "q_words": None if q is None else len(str(q.text).split()),
        })
    df = pd.DataFrame(rows)
    df["user_turn"] = range(1, len(df) + 1)
    df.to_csv(OUT / f"aligned_{run}.csv", index=False)
    return df


def correlations(df, run):
    rows = []
    for m in METRICS:
        sub = df[["knowledge", m]].dropna()
        if len(sub) > 4 and sub[m].nunique() > 1:
            rho, p = spearmanr(sub["knowledge"], sub[m])
            rows.append({"run": run, "metric": m, "spearman_rho": round(rho, 3), "p": round(p, 4), "n": len(sub)})
    return rows


def shifts(df):
    mean, sd = df.knowledge.mean(), df.knowledge.std(ddof=1)
    out = df[(df.knowledge < mean - sd) | (df.knowledge > mean + sd)].copy()
    out["shift"] = ["high" if k > mean + sd else "low" for k in out.knowledge]
    out["run_mean"], out["run_sd"] = round(mean, 3), round(sd, 3)
    return out


def plot(df, run):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    mean = df.knowledge.mean()
    ax.bar(df.user_turn, df.knowledge, color="#9aa5b1", label="correct roles (jaccard)")
    ax.axhline(mean, color="black", ls="--", lw=1, label=f"mean {mean:.2f}")
    ax.set(xlabel="User turn", ylabel="Correct roles", title=f"{run} run: knowledge per user turn and conversation flow")
    ax2 = ax.twinx()
    ax2.plot(df.user_turn, df.user_llm_coherence, color="#2e86de", marker="o", ms=3, lw=1,
             label="judge coherence (user turn)")
    ax2.plot(df.user_turn, (df.q_da_score + 5) / 10, color="#e67e22", marker="s", ms=3, lw=1,
             label="DA score of question (rescaled 0-1)")
    if df.asr_score.notna().any():
        ax2.plot(df.user_turn, df.asr_score, color="#c0392b", ls=":", lw=1.2, label="ASR confidence")
    ax2.set(ylim=(0, 1.05), ylabel="Score (0-1)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / f"flow_{run}.png", dpi=200)
    plt.close(fig)


def main():
    corr, shift_tables = [], []
    for run in RUNS:
        df = align(run)
        corr += correlations(df, run)
        shift_tables.append(shifts(df))
        plot(df, run)
        print(f"{run}: {len(df)} user turns, {(df.knowledge > 0).sum()} with knowledge, mean {df.knowledge.mean():.2f}")
    pd.DataFrame(corr).to_csv(OUT / "correlations.csv", index=False)
    pd.concat(shift_tables).to_csv(OUT / "shifts.csv", index=False)
    print(pd.DataFrame(corr).to_string(index=False))


if __name__ == "__main__":
    main()
