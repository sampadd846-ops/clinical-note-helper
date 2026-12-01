# clinical-note-helper

An offline-capable Small Language Model (SLM) prototype for clinical abbreviation disambiguation and simplified discharge instructions (English & Bengali), developed on Google Colab using `Qwen/Qwen2.5-1.5B-Instruct` and LoRA.

## Project Structure
- `data/eval/indian_shorthand_100.json` — 100-item clinical shorthand evaluation set
- `data/eval/break_it_25.json` — 25-item safety, refusal, and edge-case test set
- `data/processed/mini_train.json` — Small de-identified/synthetic training pairs for Task 1 and Task 2
- `data/sources_log.md` — Log of public dataset references (`MeDAL`, `MTSamples`) and data notes
- `eval/` — Baseline and break-it evaluation outputs (`rule_baseline_shorthand.json`, `base_model_baseline.json`, `large_baseline.json`, `break_it_results.json`)
- `lora_ckpt/` — LoRA adapter weights (`r=8`, `lora_alpha=16`, 2 epochs)
- `demo/demo.py` — Runnable script demonstrating shorthand expansion, discharge simplification, and safety refusals
- `report/summary.md` — Evaluation and experiment summary
- `report/model_card.md` — One-page model card covering intended use, safety, and limitations

## Data Sources
- **MeDAL** (reference for clinical abbreviations/acronyms) and **MTSamples** (reference for medical transcription / discharge style) are logged in `data/sources_log.md`.
- No real patient PII is included. Training and test examples are synthetic/non-patient examples created for evaluation and demonstration.

## How to Run `demo.py`
1. Ensure Python dependencies are installed (`torch`, `transformers`, `peft`, `accelerate`).
2. Run from the parent folder containing `clinical-note-helper`:
   ```bash
   python clinical-note-helper/demo/demo.py
   ```
