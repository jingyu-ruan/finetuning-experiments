"""Train the two lowest-perplexity adapters and compare generated answers.

This addresses the qualitative evaluation suggested after the instructor review:
after the quantitative ranking, inspect actual outputs from the strongest models
on a small prompt suite that mixes instruction following and general knowledge.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from train import (
    LEARNING_RATES,
    MODEL,
    MODEL_REVISION,
    WARMUP_STEPS,
    evaluate,
    load_model,
    prepare_examples,
    train,
)


PROMPTS = [
    {
        "id": "overfitting",
        "category": "concept",
        "prompt": "Explain overfitting in simple terms.",
    },
    {
        "id": "ml-bullets",
        "category": "instruction_following",
        "prompt": "Describe machine learning in exactly three bullet points.",
    },
    {
        "id": "cats-mammals",
        "category": "reasoning",
        "prompt": "If all cats are mammals, are all mammals cats? Answer briefly and explain why.",
    },
    {
        "id": "seasons",
        "category": "general_knowledge",
        "prompt": "Why do we have different seasons?",
    },
    {
        "id": "summarize",
        "category": "summarization",
        "prompt": (
            "Summarize the following paragraph in two sentences.\n\n"
            "Parameter-efficient fine-tuning methods such as LoRA keep most pretrained "
            "weights frozen and learn a small set of adapter parameters. This can reduce "
            "memory and compute during training, but the resulting model may still "
            "differ from full fine-tuning in how closely it matches held-out reference text."
        ),
    },
    {
        "id": "api",
        "category": "instruction_style",
        "prompt": "Explain what an API is like I'm five years old.",
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description="Qualitative generation comparison.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-examples", type=int, default=48)
    parser.add_argument("--eval-examples", type=int, default=48)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("results/qualitative.json"))
    parser.add_argument("--markdown", type=Path, default=Path("results/qualitative.md"))
    return parser.parse_args()


def make_namespace(args, method: str, rank: int | None):
    return argparse.Namespace(
        method=method,
        rank=rank if rank is not None else 64,
        train_examples=args.train_examples,
        eval_examples=args.eval_examples,
        max_length=args.max_length,
        threads=args.threads,
        seed=args.seed,
        device=args.device,
        out=args.out,
    )


@torch.no_grad()
def generate_answer(model, tokenizer, prompt: str, device: str, max_new_tokens: int) -> str:
    model.eval()
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(device)
    attention_mask = torch.ones_like(input_ids)
    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    completion = output[0, input_ids.shape[-1] :]
    return tokenizer.decode(completion, skip_special_tokens=True).strip()


def condition_label(method: str, rank: int | None) -> str:
    if method == "base":
        return "Pretrained baseline"
    if method == "full":
        return "Full FT"
    if method.startswith("lora"):
        return f"LoRA r={rank}"
    if method.startswith("qlora"):
        return f"QLoRA r={rank}"
    return f"{method} r={rank}"


def run_condition(args, tokenizer, training, evaluation, method: str, rank: int | None):
    ns = make_namespace(args, "lora" if method.startswith("lora") else method, rank)
    if method == "base":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=MODEL_REVISION,
            dtype=torch.bfloat16 if args.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32,
            device_map={"": args.device},
        )
        model.config.use_cache = True
        held_out = evaluate(model, evaluation, args.device)
        answers = {
            item["id"]: generate_answer(model, tokenizer, item["prompt"], args.device, args.max_new_tokens)
            for item in PROMPTS
        }
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
        return {
            "label": condition_label("base", None),
            "method": "base",
            "rank": None,
            "held_out_perplexity": held_out["perplexity"],
            "train_seconds": 0.0,
            "trainable_parameters": 0,
            "answers": answers,
        }

    model, dtype, _, _ = load_model(ns)
    before = evaluate(model, evaluation, args.device)
    metrics = train(model, training, args=ns)
    after = evaluate(model, evaluation, args.device)
    model.config.use_cache = True
    answers = {
        item["id"]: generate_answer(model, tokenizer, item["prompt"], args.device, args.max_new_tokens)
        for item in PROMPTS
    }
    payload = {
        "label": condition_label(method, rank),
        "method": method,
        "rank": rank,
        "dtype": str(dtype),
        "held_out_perplexity_before": before["perplexity"],
        "held_out_perplexity_after": after["perplexity"],
        "train_seconds": metrics["train_seconds"],
        "trainable_parameters": metrics["trainable_parameters"],
        "learning_rate": LEARNING_RATES[ns.method],
        "answers": answers,
    }
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return payload


def write_markdown(path: Path, payload: dict) -> None:
    lines = [
        "# Qualitative generation comparison",
        "",
        "Models compared after the quantitative ranking: pretrained baseline plus the two "
        "lowest held-out perplexity fine-tunes from the measured runs (LoRA r=16 and LoRA r=64). "
        "Generation used greedy decoding with identical prompts and `max_new_tokens`.",
        "",
        "## Condition summary",
        "",
        "| Condition | Held-out perplexity | Trainable parameters | Train time (s) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for condition in payload["conditions"]:
        ppl = condition.get("held_out_perplexity_after", condition.get("held_out_perplexity"))
        lines.append(
            f"| {condition['label']} | {ppl:.3f} | "
            f"{condition['trainable_parameters']:,} | {condition['train_seconds']:.1f} |"
        )
    lines.extend(["", "## Prompt responses", ""])
    for item in PROMPTS:
        lines.extend([f"### {item['id']} ({item['category']})", "", f"**Prompt:** {item['prompt']}", ""])
        for condition in payload["conditions"]:
            answer = condition["answers"][item["id"]].replace("\n", "  \n")
            lines.extend([f"**{condition['label']}**", "", answer or "_(empty)_", ""])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ns = make_namespace(args, "lora", 16)
    training, evaluation = prepare_examples(tokenizer, ns)

    # Quantitative ranking favorite order: LoRA r=16, then LoRA r=64.
    conditions = [
        run_condition(args, tokenizer, training, evaluation, "base", None),
        run_condition(args, tokenizer, training, evaluation, "lora", 16),
        run_condition(args, tokenizer, training, evaluation, "lora", 64),
    ]

    payload = {
        "protocol": {
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "seed": args.seed,
            "train_examples": args.train_examples,
            "eval_examples": args.eval_examples,
            "max_length": args.max_length,
            "max_new_tokens": args.max_new_tokens,
            "warmup_steps": WARMUP_STEPS,
            "device": args.device,
            "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
            "decoding": "greedy",
        },
        "prompts": PROMPTS,
        "conditions": conditions,
        "notes": [
            "Baseline uses the frozen pretrained chat model with no adapter training.",
            "LoRA conditions reuse the same Alpaca split and Adafactor recipe as train.py.",
            "Qualitative judgments are interpretive and are not a substitute for the held-out perplexity ranking.",
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(args.out)
    write_markdown(args.markdown, payload)
    print(f"Wrote {args.out} and {args.markdown}", flush=True)


if __name__ == "__main__":
    main()
