import argparse
import json
import math
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.optimization import Adafactor

try:
    import bitsandbytes as bnb
except ImportError:  # pragma: no cover - optional unless QLoRA is requested
    bnb = None

try:
    import resource
except ImportError:  # pragma: no cover - unavailable on Windows
    resource = None


MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
DATASET = "tatsu-lab/alpaca"
DATASET_REVISION = "dce01c9b08f87459cf36a430d809084718273017"
DATA_FILE = "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MIB = 1024**2
LEARNING_RATES = {"full": 5e-5, "lora": 2e-4, "qlora": 2e-4}
WARMUP_STEPS = 8


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description="Run one independent fine-tuning condition.")
    parser.add_argument("--method", choices=["full", "lora", "qlora"], required=True)
    parser.add_argument("--rank", type=positive_int, default=64)
    parser.add_argument("--train-examples", type=positive_int, default=48)
    parser.add_argument("--eval-examples", type=positive_int, default=48)
    parser.add_argument("--max-length", type=positive_int, default=128)
    parser.add_argument("--threads", type=positive_int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def prepare_examples(tokenizer, args):
    data_path = hf_hub_download(DATASET, DATA_FILE, repo_type="dataset", revision=DATASET_REVISION)
    rows = pq.read_table(data_path, columns=["instruction", "input", "output"]).to_pylist()
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    examples = []
    seen_prompts = set()

    for row_id in order:
        row = rows[row_id]
        parts = [row[field].strip() for field in ("instruction", "input")]
        prompt = "\n\n".join(part for part in parts if part)
        key = " ".join(prompt.split()).casefold()
        answer = row["output"].strip()
        if not prompt or not answer or key in seen_prompts:
            continue
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
        )
        completion = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        input_ids = prefix + completion
        if len(input_ids) > args.max_length:
            continue
        seen_prompts.add(key)
        examples.append((row_id, input_ids, [-100] * len(prefix) + completion))
        if len(examples) == args.train_examples + args.eval_examples:
            return examples[args.eval_examples:], examples[:args.eval_examples]

    raise ValueError("Dataset contains too few eligible examples for the requested split")


def peak_rss_mib():
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        if platform.system() == "Darwin":
            return usage / MIB
        return usage / 1024
    try:
        import psutil

        return psutil.Process().memory_info().peak_wset / MIB
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / MIB
    except Exception:
        pass
    return None


def load_model(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime and GPU are required for --device cuda")
    if args.method == "qlora" and bnb is None:
        raise RuntimeError("QLoRA requires bitsandbytes to be installed")
    dtype = torch.bfloat16
    if args.device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        dtype = torch.float32
    kwargs = {}
    if args.method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        dtype=dtype,
        device_map={"": args.device},
        **kwargs,
    )
    model.config.use_cache = False
    dense_parameters = model.num_parameters()
    quantized = []
    if bnb is not None:
        quantized = [layer for layer in model.modules() if isinstance(layer, bnb.nn.Linear4bit)]
    if args.method == "qlora":
        if not quantized or not all(
            layer.weight.quant_state is not None
            and layer.weight.quant_state.quant_type == "nf4"
            and layer.weight.quant_state.nested
            for layer in quantized
        ):
            raise RuntimeError("QLoRA requires packed NF4 weights with double quantization")
        if args.device == "cpu":
            for layer in quantized:
                # Use the same portable NF4 path for training and evaluation.
                layer.support_avx512bf16_for_cpu = False
    if args.method != "full":
        torch.manual_seed(args.seed)
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM",
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            bias="none",
            target_modules=TARGETS,
        ))
        if any(parameter.requires_grad for layer in quantized for parameter in layer.parameters()):
            raise RuntimeError("Quantized base weights must remain frozen")
    return model, dtype, dense_parameters, len(quantized)


def batch(example, device):
    _, ids, labels = example
    return {
        "input_ids": torch.tensor([ids], device=device),
        "labels": torch.tensor([labels], device=device),
    }


@torch.no_grad()
def evaluate(model, examples, device):
    model.eval()
    loss_sum = 0.0
    target_tokens = 0
    for example in examples:
        inputs = batch(example, device)
        count = sum(label != -100 for label in example[2][1:])
        loss_sum += model(**inputs).loss.item() * count
        target_tokens += count
    loss = loss_sum / target_tokens
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite evaluation loss")
    return {"loss": loss, "perplexity": math.exp(loss), "target_tokens": target_tokens}


def train(model, examples, args):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    probe_name = "q_proj.weight" if args.method == "full" else "lora_B.default.weight"
    probe = next(p for name, p in trainable if name.endswith(probe_name))
    initial = probe.detach().flatten()[:8192].clone()
    learning_rate = LEARNING_RATES[args.method]
    optimizer = Adafactor(
        [p for _, p in trainable], lr=learning_rate, scale_parameter=False, relative_step=False
    )
    model.train()
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trace = []
    for step, example in enumerate(examples, start=1):
        optimizer.param_groups[0]["lr"] = learning_rate * min(1, step / WARMUP_STEPS)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch(example, args.device)).loss
        loss.backward()
        optimizer.step()
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        trace.append({"step": step, "row_id": example[0], "loss": value})
        if step == 1 or step % 8 == 0 or step == len(examples):
            print(f"Step {step:>3}/{len(examples)}  loss {value:.4f}", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    tested = probe.detach().flatten()[:initial.numel()]
    changed = (tested != initial).count_nonzero().item()
    if not changed:
        raise RuntimeError("The parameter update check found no changed values")
    return {
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "checked_parameter_values_changed": changed,
        "train_seconds": elapsed,
        "train_input_tokens": sum(len(example[1]) for example in examples),
        "train_target_tokens": sum(sum(label != -100 for label in e[2][1:]) for e in examples),
        "gpu_peak_allocated_mib": (
            torch.cuda.max_memory_allocated() / MIB if args.device == "cuda" else None
        ),
        "trace": trace,
    }


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    training, evaluation = prepare_examples(tokenizer, args)
    model, dtype, base_parameters, nf4_layers = load_model(args)
    print(f"{args.method} rank={args.rank if args.method != 'full' else 'n/a'} "
          f"device={args.device} dtype={dtype} NF4 layers={nf4_layers}", flush=True)
    before = evaluate(model, evaluation, args.device)
    print(f"Before training  evaluation loss {before['loss']:.4f}", flush=True)
    metrics = train(model, training, args)
    after = evaluate(model, evaluation, args.device)
    metadata = {
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "seed": args.seed,
        "max_length": args.max_length,
        "batch_size": 1,
        "train_examples": args.train_examples,
        "eval_examples": args.eval_examples,
        "model_compute_dtype": str(dtype),
        "optimizer": "Adafactor",
        "warmup_steps": WARMUP_STEPS,
        "threads": args.threads,
        "device": args.device,
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("torch", "transformers", "peft", "bitsandbytes", "pyarrow", "accelerate")
        },
    }
    result = {
        "method": args.method,
        "rank": args.rank if args.method != "full" else None,
        "learning_rate": LEARNING_RATES[args.method],
        "protocol": metadata,
        "base_parameters": base_parameters,
        "nf4_layers": nf4_layers,
        "evaluation_row_ids": [example[0] for example in evaluation],
        "before": before,
        "after": after,
        "process_peak_rss_mib": peak_rss_mib(),
        **metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.out)
    print(f"After training   evaluation loss {after['loss']:.4f}, "
          f"perplexity {after['perplexity']:.4f}  →  {args.out}", flush=True)


if __name__ == "__main__":
    main()
