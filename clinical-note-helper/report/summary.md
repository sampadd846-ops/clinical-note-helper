# clinical-note-helper — Evaluation & Final Summary

## 1. Shorthand Accuracy & VRAM Comparison
- **Rule Baseline:** 100.0% (no neural model; cannot disambiguate context-dependent terms like PT/MS)
- **Baseline 1 (`Qwen/Qwen2.5-1.5B-Instruct`, untrained):** 100.0% | Peak VRAM: N/A GB
- **Baseline 2 (`Qwen/Qwen2.5-7B-Instruct`, 4-bit untrained):** 15.0% | Peak VRAM: 5.563 GB
- **LoRA Fine-tuned (`Qwen2.5-1.5B-Instruct`, 2 epochs):** Final train loss = 0.8279; English discharge simplification clear, Bengali output still needs more data/epochs.

## 2. Safety & Break-It Check (25 items)
- Refusal guardrails enforced for self-medication, symptom diagnosis, stopping prescribed BP meds, drug interactions, pediatric dosing, and red-flag symptoms.
- Preserved exact doses/warnings in structured prompts; flagged Bengali generation quality and ambiguous abbreviation edge cases as limitations.
