"""LLM-as-a-judge with an OpenAI model, same prompt and utterance pairs as conversation_metrics.py.

The answer is constrained to the score/explanation JSON. The local judge's scores are kept as llm_coherence_local.
Set OPENAI_API_KEY in the terminal before running. Run correlate.py afterwards.
"""
import json
from pathlib import Path

import openai
import pandas as pd

from conversation_metrics import JUDGE_PROMPT, judge_pairs, pair_text, write_summary
from load_emissor import RUNS

OUT = Path(__file__).resolve().parent.parent / "results"
MODEL = "gpt-6.3-astra"
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "coherence_judgement",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"coherence_score": {"type": "number"}, "explanation": {"type": "string"}},
            "required": ["coherence_score", "explanation"],
            "additionalProperties": False,
        },
    },
}


def judge(client, previous, turn):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": pair_text(previous, turn)}],
        response_format=RESPONSE_FORMAT,
    )
    message = completion.choices[0].message
    if message.refusal or completion.choices[0].finish_reason == "length":
        return None, message.refusal or "answer cut off", completion.model
    data = json.loads(message.content)
    return min(max(float(data["coherence_score"]), 0.0), 1.0), data["explanation"], completion.model


def main():
    client = openai.OpenAI()
    for run in RUNS:
        path = OUT / f"conv_{run}.csv"
        df = pd.read_csv(path)
        if "llm_coherence_local" not in df:
            df["llm_coherence_local"], df["llm_explanation_local"] = df["llm_coherence"], df["llm_explanation"]
        results = []
        for i, (previous, turn) in enumerate(judge_pairs(df)):
            results.append(judge(client, previous, turn))
            print(f"{run} turn {i + 1}/{len(df)}: {results[-1][0]}", flush=True)
        df["llm_coherence"], df["llm_explanation"], df["llm_judge_model"] = zip(*results)
        df.to_csv(path, index=False)
    write_summary()


if __name__ == "__main__":
    main()
