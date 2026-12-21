"""Conversation metrics per turn, with the course modules (cltl/ma-communicative-robots, branch 2026).

- dialogue act: MIDAS tagger and the course's score (-5..+5)
- likelihood: BERT masked-LM likelihood of a turn given the previous turn
- llm judge: coherence 0-1 with the course prompt, local Qwen2.5-1.5B-Instruct (see llm_judge_api.py for GPT)
- emotion: GO emotions and sentiment

Needs the course repository in ma-communicative-robots/ next to src/. Writes results/conv_<run>.csv and
results/conv_summary.csv.
"""
import re
import sys
from pathlib import Path

import pandas as pd

from load_emissor import RUNS, load_dialogue

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT / "ma-communicative-robots"))

MIDAS_MODEL = "CLTL/midas-da-xlmroberta"
EMOTION_MODEL = "bhadresh-savani/bert-base-go-emotion"
LIKELIHOOD_MODEL = "google-bert/bert-base-uncased"
JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_WORDS = 250
SUMMARY_COLUMNS = ["da_score", "llh", "llm_coherence", "llm_coherence_local", "emotion_score", "sentiment_score"]

# Prompt from the course notebook llm_as_a_judge_llama_cpp.ipynb
JUDGE_PROMPT = """
### Role Assignment
You are a Coherence Evaluation Judge.
You will receive a pair of utterances from a **user** and an **assistant** as
interlocutors or the other way around.
Your job is to evaluate how coherent an **interlocutor’s response** is with
respect to the previous input of the other **interlocutor**.
The **interlocutor’s response** can be a follow up question to a previous statement,
the **interlocutor’s response** can be a related statement
or the **interlocutor’s response** can be an answer to a question of the **user**.
Always consider the coherence of the last utterance given the first
utterance in a pair of utterances.

### Task Definition
You must:
1. Assign a **coherence score** from **0.0 to 1.0**
2. Provide a **short explanation** (maximum 2 sentences)

### Output Format (STRICT)
Return ONLY:

<JSON>
{
  "coherence_score": float between 0.0 and 1.0,
  "explanation": "brief rationale"
}
</JSON>
"""


def pair_text(previous, turn):
    return "\n".join(f"Utterance {i + 1} ({m['role']}): {m['content']}" for i, m in enumerate([previous, turn]))


def judge_pairs(df):
    """Yield (previous, turn) message pairs, as the course notebook builds them."""
    previous = {"role": "user", "content": ""}
    for who, utterance in zip(df.speaker, df.text):
        turn = {"role": "assistant" if who == "agent" else "user", "content": str(utterance)}
        yield previous, turn
        previous = turn


def dialogue_act(df):
    from src.cltl.emissor_evaluation.dialogue_act.midas_classifier import MidasDialogTagger, get_dialogue_act_score
    tagger = MidasDialogTagger(model_path=MIDAS_MODEL)
    tagger.reset()
    results = [tagger.extract_dialogue_act(u) for u in df.text]
    df["dialogue_act"] = [r[0].value if r else None for r in results]
    df["da_confidence"] = [r[0].confidence if r else None for r in results]
    df["da_score"] = df["dialogue_act"].map(get_dialogue_act_score)


def likelihood(df):
    from transformers import pipeline
    model = pipeline("fill-mask", model=LIKELIHOOD_MODEL)
    mask = model.tokenizer.mask_token

    def score(context, target):
        context = " ".join(context.split(" ")[:MAX_WORDS])
        tokens = target.split(" ")[:MAX_WORDS]
        scores, max_scores = [], []
        for i, token in enumerate(tokens):
            results = model(" ".join([context] + tokens[:i] + [mask] + tokens[i + 1:]).strip())
            max_scores.append(results[0]["score"])
            scores.append(next((r["score"] for r in results if r["token_str"].lower().strip() == token.lower()), 0))
        return sum(scores) / len(scores), sum(max_scores) / len(max_scores)

    contexts = [""] + list(df.text[:-1])
    results = [score(c, u) for c, u in zip(contexts, df.text)]
    df["llh"], df["max_llh"] = [r[0] for r in results], [r[1] for r in results]


def llm_judge(df):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL, torch_dtype=torch.float32).eval()
    scores, explanations = [], []
    for previous, turn in judge_pairs(df):
        messages = [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": pair_text(previous, turn)}]
        inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        response = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        s = re.search(r'"coherence_score":\s*([\d.]+)', response)
        e = re.search(r'"explanation":\s*"([^"]+)"', response)
        scores.append(float(s.group(1)) if s else None)
        explanations.append(e.group(1) if e else response.strip()[:200])
    df["llm_coherence"], df["llm_explanation"] = scores, explanations


def emotion(df):
    from src.cltl.emissor_evaluation.emotion.emotion_types import EmotionType, get_emotion_score
    from src.cltl.emissor_evaluation.emotion.go_emotion_extractor import GoEmotionDetector
    detector = GoEmotionDetector(model=EMOTION_MODEL)
    go, sentiment = [], []
    for utterance in df.text:
        emotions = detector.extract_text_emotions(utterance)
        gos = [e for e in emotions if e.type == EmotionType.GO]
        sents = [e for e in emotions if e.type == EmotionType.SENTIMENT]
        go.append(max(gos, key=lambda e: e.confidence).value if gos else None)
        best = max(sents, key=lambda e: e.confidence) if sents else None
        sign = {"positive": 1, "negative": -1}.get(best.value, 0) if best else 0
        sentiment.append(sign * best.confidence if best else 0.0)
    df["go_emotion"], df["emotion_score"], df["sentiment_score"] = go, [get_emotion_score(g) for g in go], sentiment


def write_summary():
    rows = []
    for run in RUNS:
        df = pd.read_csv(OUT / f"conv_{run}.csv")
        for col in SUMMARY_COLUMNS:
            if col in df:
                for who, g in df.groupby("speaker"):
                    rows.append({"run": run, "speaker": who, "score": col, "mean": round(g[col].mean(), 3),
                                 "sd": round(g[col].std(ddof=1), 3), "n": int(g[col].notna().sum())})
    pd.DataFrame(rows).to_csv(OUT / "conv_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    for run in RUNS:
        df = load_dialogue(run)
        for analysis in (dialogue_act, likelihood, llm_judge, emotion):
            print(f"{run}: {analysis.__name__}", flush=True)
            analysis(df)
        df.to_csv(OUT / f"conv_{run}.csv", index=False)
    write_summary()


if __name__ == "__main__":
    main()
