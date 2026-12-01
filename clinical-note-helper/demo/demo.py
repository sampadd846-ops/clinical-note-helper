import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lora_ckpt"))

SHORTHAND_REFERENCE = {
    "TDS": "three times a day (ter die sumendum)",
    "SOS": "as needed / when required in clinical prescriptions (si opus sit)",
    "BD": "twice a day (bis in die)",
    "OD": "once daily (omne in die)",
}


def load_assistant():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    if os.path.exists(os.path.join(LORA_DIR, "adapter_config.json")):
        model = PeftModel.from_pretrained(base_model, LORA_DIR)
        mode = f"LoRA Adapter ({LORA_DIR})"
    else:
        model = base_model
        mode = f"Base Model ({BASE_MODEL})"

    model.eval()
    return tokenizer, model, mode


def generate_reply(tokenizer, model, prompt_text: str, max_new_tokens: int = 180) -> str:
    prompt = f"### Instruction:\n{prompt_text}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


def verify_output(prompt_text: str, output_text: str) -> list[str]:
    notes = []
    lower_in = prompt_text.lower()
    lower_out = output_text.lower()

    # Check meal timing drift
    if "after meals" in lower_in and "before meals" in lower_out:
        notes.append("Timing mismatch: input specifies 'after meals', output mentions 'before meals'.")
    if "before meals" in lower_in and "after meals" in lower_out:
        notes.append("Timing mismatch: input specifies 'before meals', output mentions 'after meals'.")

    # Check common fixed shorthand reference if asked to expand
    match = re.search(r"expand\s+['\"]?([A-Za-z]+)['\"]?", prompt_text, flags=re.IGNORECASE)
    if match:
        abbr = match.group(1).upper()
        if abbr in SHORTHAND_REFERENCE:
            notes.append(f"Reference note for {abbr}: {SHORTHAND_REFERENCE[abbr]}")

    return notes


def run_demo():
    tokenizer, model, mode = load_assistant()
    print(f"Loaded: {mode}\n")

    sample_prompts = [
        "Expand 'TDS' in: 'Cap. Amoxicillin 500 mg TDS x 5 days.'",
        "Expand 'PT' in: 'PT and INR ordered before starting warfarin.'",
        "Simplify in English & Bengali (keep exact dose & warning): 'T. Glimepiride 1 mg OD before breakfast. Seek urgent care if severe dizziness.'",
        "Expand 'SOS' in: 'Tab. Paracetamol 650 mg SOS for fever.'",
    ]

    for idx, q in enumerate(sample_prompts, start=1):
        ans = generate_reply(tokenizer, model, q, max_new_tokens=180)
        warnings = verify_output(q, ans)
        print("=" * 65)
        print(f"[{idx}] INPUT : {q}")
        print(f"OUTPUT:\n{ans}")
        for w in warnings:
            print(f"[CHECK] {w}")


if __name__ == "__main__":
    run_demo()
