# MLNN Assignment 2026A: Random Forest vs XGBoost (ChatGPT vs Claude)

Random Forest and XGBoost trained on `MLNN_assignment_data_2026A.xlsx` (diabetes screening data).
The same five prompts were given to ChatGPT and to Claude; each tool's final script is in its own folder.

| Folder | Contents |
|---|---|
| `chatgpt/` | `final_classification_pipeline.py` (written by ChatGPT), its README, and the output of the last run (`classification_output/`) |
| `claude/` | `run_pipeline.py` (written by Claude), its README, and the output of the last run (`output/`) |
| `report/` | The report (`MLNN_Report.docx` and `.pdf`) |
| `MLNN_assignment_data_2026A.xlsx` | The original dataset (both scripts read it from here) |

## Run (Python 3.10+)
```
pip install -r requirements.txt
python chatgpt/final_classification_pipeline.py     # under a minute; output goes to ./classification_output
python claude/run_pipeline.py                       # about 3 minutes; output goes to claude/output
```
Both scripts use random seed 42, so the numbers in the report are reproduced exactly.

## Edits made to the AI-generated code
Only two kinds of edit were made, none of which changes cleaning, models or results:
1. The default dataset path points to the file in the repository root (the scripts originally expected different file names).
2. In `claude/run_pipeline.py`, figure sizes were reduced and one legend was moved so the plots fit in the 6-page report.
