# conv_ai_eval

Individual project for MA Conversational AI & Robots (VU Amsterdam, 2026):
evaluation of the group 3 day-reconstruction agent on the live experiment
with the persona **Kofi**.

## Data (`data/`, about 10 MB, also submitted separately as a zip)

| Folder | Run |
|---|---|
| `speech_group3-3-b610fdd0-…` | Speech run with the robot (audio + agent text; human speech stored as audio only) |
| `text_sim_group3-3-e99817fe-…` | Automatic text run with a simulated Kofi persona |
| `kofi_ground_truth.json` | Ground-truth day (20 events) |
| `<run>/agent_session.json`, `<run>/agent_day.json` | The agent's saved session and reconstructed day (from the group's bridge, `runs/<scenario id>/session.json`) |

## Code (`src/`)

| Script | Report section |
|---|---|
| `load_emissor.py` | Loads EMISSOR scenarios into turn tables |
| `basic_stats.py` | Description of the data (turns, words, word length) |
| `task_eval.py` | Task effectiveness: agent day vs. ground truth with the course scorer, knowledge per turn |
| `conversation_metrics.py` | Dialogue acts (MIDAS), likelihood (BERT), LLM-as-judge coherence (course prompt, Qwen2.5-1.5B-Instruct), emotion, per turn |
| `llm_judge_api.py` | LLM-as-a-judge with an OpenAI frontier model through the OpenAI API (course prompt, structured output); replaces the local judge's scores |
| `correlate.py` | Knowledge per user turn aligned with the conversation metrics: Spearman correlations, high/low shifts, flow plots |
| `transcribe_speech.py` | Whisper (faster-whisper small.en) transcripts of the human audio in the speech run |

## Course scorer (`course_eval/`)

Unchanged copy of the course scorer, see `course_eval/README.md`.

## Usage

```bash
pip install -r requirements.txt
git clone -b 2026 https://github.com/cltl/ma-communicative-robots
cd src
python basic_stats.py
python transcribe_speech.py
python task_eval.py
python conversation_metrics.py
python llm_judge_api.py       # needs OPENAI_API_KEY
python correlate.py
```

All outputs are written to `results/`.
