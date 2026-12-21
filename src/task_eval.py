"""Task effectiveness: score the agent's day against the ground truth with the course scorer (course_eval/).

Writes per run task_<run>_evaluation.json and task_<run>_turns.csv, and task_summary.csv, task_roles.csv,
knowledge_per_turn.csv and knowledge_per_turn.png for both runs.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "course_eval"))
from src.cltl.task_evaluation import day_evaluation as course  # noqa: E402

from load_emissor import DATA_DIR, RUNS  # noqa: E402

OUT = ROOT / "results"
GOLD = str(DATA_DIR / "kofi_ground_truth.json")
MODE = "jaccard"
CORRECT = f"nr_of_correct_roles_{MODE}"


def summary_rows(run, evaluation):
    rows, role_rows = [], []
    for mode, res in evaluation["modes"].items():
        ev, rl, rf = res["events"], res["roles"]["total"], res["role_fillers"]["total"]
        rows.append({"run": run, "mode": mode, "gold_events": evaluation["nr_of_gold_events"],
                     "aligned_events": len(res["event_alignment"]),
                     "event_P": ev["precision"], "event_R": ev["recall"], "event_F1": ev["f1"],
                     "role_P": rl["precision"], "role_R": rl["recall"], "role_F1": rl["f1"],
                     "filler_P": rf["precision"], "filler_R": rf["recall"], "filler_F1": rf["f1"]})
        role_rows += [{"run": run, "mode": mode, "role": role, **t} for role, t in res["role_fillers"].items()]
    return rows, role_rows


def plot_knowledge(turns):
    fig, axes = plt.subplots(len(turns), 1, figsize=(8, 2.6 * len(turns)), sharey=True)
    for ax, (run, df) in zip(axes, turns.items()):
        mean, sd = df[CORRECT].mean(), df[CORRECT].std(ddof=1)
        colors = ["#c0392b" if v < mean - sd else "#27ae60" if v > mean + sd else "#7f8c8d" for v in df[CORRECT]]
        ax.bar(df["user_turn"], df[CORRECT], color=colors)
        ax.axhline(mean, color="black", lw=1, ls="--", label=f"mean {mean:.2f}")
        ax.axhspan(mean - sd, mean + sd, color="grey", alpha=0.12, label="mean ± 1 SD")
        ax.set(title=f"{run} run: correct roles per user turn ({MODE})",
               xlabel="User turn (that yielded an extraction)", ylabel="Correct roles")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "knowledge_per_turn.png", dpi=200)
    plt.close(fig)


def main():
    rows, role_rows, turns = [], [], {}
    for run in RUNS:
        system = str(DATA_DIR / RUNS[run] / "agent_day.json")
        evaluation = course.evaluate_files(GOLD, system, str(OUT / f"task_{run}_evaluation.json"), verbose=False)
        turn_csv = course.save_turn_evaluation(GOLD, system, str(OUT / f"task_{run}_turns.csv"), verbose=False)
        r, rr = summary_rows(run, evaluation)
        rows += r
        role_rows += rr

        df = pd.read_csv(turn_csv, sep=";")
        df = df[df["Speaker"] != course.AGENT_SPEAKER].copy()
        df["run"] = run
        df["user_turn"] = range(1, len(df) + 1)
        turns[run] = df

        counts = json.loads(Path(course.get_effectiveness_path(turn_csv)).read_text())
        rows[-1].update({"user_turns_with_extraction": counts["nr_of_user_turns"],
                         "correct_roles_total": counts["counts"][CORRECT]["total"],
                         "correct_roles_per_user_turn": counts["counts"][CORRECT]["average_per_user_turn"]})

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "task_summary.csv", index=False)
    roles = pd.DataFrame(role_rows)
    roles.to_csv(OUT / "task_roles.csv", index=False)
    pd.concat(turns.values()).to_csv(OUT / "knowledge_per_turn.csv", index=False)
    plot_knowledge(turns)
    print(summary.round(3).to_string(index=False))
    print(roles[roles["mode"] == MODE].pivot(index="role", columns="run", values="f1").round(3))


if __name__ == "__main__":
    main()
