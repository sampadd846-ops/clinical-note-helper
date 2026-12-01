# Model Card — clinical-note-helper

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (≤ 1.5B parameter small language model)
- **Adaptation Method:** LoRA (`r=8, lora_alpha=16`, `q_proj, v_proj`, 2 epochs on Colab Tesla T4)
- **Intended Use:** Offline healthcare documentation helper for clinical abbreviation disambiguation and simplified English/Bengali discharge guidance using public/synthetic non-patient examples.
- **Not Intended For:** Clinical diagnosis, treatment decisions, dosage calculation, emergency triage, or autonomous patient advice.
- **Data & Safety:** Built with public reference sources (`MeDAL`, `MTSamples` logged in `data/sources_log.md`) and synthetic non-patient pairs; includes rule-based refusal guardrails for medical advice/prescribing prompts.
- **Limitations & Failure Modes:** Small training sample/epochs can cause Bengali text quality issues or timing/dose drift (e.g., `after meals` vs `before meals` in break-it tests); ambiguous abbreviations require careful context verification.
