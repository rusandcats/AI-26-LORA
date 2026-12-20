"""Сравнение базы, LoRA Хармса и LoRA Куприна на одном промпте."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = (
    "Напиши рассказ о том, как в обычный вторник человек обнаружил, "
    "что сосед оставил у его двери чужой зонт."
)


def attach_adapter(base_model, adapter_dir: Path):
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Не найден adapter_config.json: {adapter_dir}")
    return PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)


@torch.inference_mode()
def generate(model, tokenizer, prompt, temperature, max_new_tokens, seed):
    set_seed(seed)
    messages = [{"role": "user", "content": prompt}]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    ids = encoded["input_ids"].to(model.device)
    mask = encoded["attention_mask"].to(model.device)

    kwargs = dict(
        input_ids=ids,
        attention_mask=mask,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = 0.9

    output = model.generate(**kwargs)
    return tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=BASE)
    p.add_argument("--harms", type=Path, default=Path("output/harms"))
    p.add_argument("--kuprin", type=Path, default=Path("output/kuprin"))
    p.add_argument("--out", type=Path, default=Path("generations.md"))
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    if torch.cuda.is_available():
        base = base.cuda()
    base.eval()

    results = []
    print("Генерация: базовая модель")
    results.append(("Базовая модель", generate(base, tokenizer, PROMPT, a.temperature, a.max_new_tokens, a.seed)))

    for label, adapter_path in (("LoRA: Хармс", a.harms), ("LoRA: Куприн", a.kuprin)):
        adapted = attach_adapter(base, adapter_path)
        adapted.eval()
        print(f"Генерация: {label}")
        result = generate(adapted, tokenizer, PROMPT, a.temperature, a.max_new_tokens, a.seed)
        results.append((label, result))
        base = adapted.unload()
        base.eval()

    lines = [
        f"Промпт: {PROMPT}", "",
        f"Модель: {a.model}; temperature={a.temperature}; max_new_tokens={a.max_new_tokens}; seed={a.seed}", "",
    ]
    for label, result in results:
        lines.extend([f"### {label}", result or "[Модель вернула пустой ответ]", ""])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Сравнение сохранено: {a.out}")


if __name__ == "__main__":
    main()
