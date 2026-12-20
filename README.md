# conv_ai_eval

Individual project for MA Conversational AI & Robots (VU Amsterdam, 2026):
evaluation of the group 3 day-reconstruction agent on the live experiment
with the persona **Kofi**.

## Data (`data/`, not committed, submitted separately as a zip)

| Folder | Run |
|---|---|
| `speech_group3-3-b610fdd0-…` | Speech run with the robot (audio + agent text; human speech stored as audio only) |
| `text_sim_group3-3-e99817fe-…` | Automatic text run with a simulated Kofi persona |
| `kofi_ground_truth.json` | Ground-truth day (21 events) |

## Code (`src/`)

| Script | Report section |
|---|---|
| `load_emissor.py` | Loads EMISSOR scenarios into turn tables |
| `basic_stats.py` | Description of the data (turns, words, word length) |

## Usage

```bash
pip install -r requirements.txt
cd src
python basic_stats.py   # writes results/
```
