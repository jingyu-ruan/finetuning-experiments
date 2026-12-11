# Comparing Full Fine-Tuning, LoRA, and QLoRA

How much does the choice of fine-tuning method change held-out response perplexity, training time, and memory on a small instruction-tuning workload? We compare three methods on the same pretrained model, add a LoRA rank comparison, and inspect generated answers from the strongest quantitative runs.

**Course:** DS 5690-01 Generative AI Models in Theory and Practice (Vanderbilt)  
**Qualitative outputs:** [results/qualitative.md](results/qualitative.md)

## Purpose

Parameter-efficient fine-tuning is now the default way many practitioners adapt open language models. LoRA (Hu et al., 2021) freezes the base weights and learns low-rank adapters. QLoRA (Dettmers et al., 2023) keeps those adapters while storing the frozen base in 4-bit NF4 form. Full fine-tuning remains the natural reference point because it updates every parameter.

We previously presented the literature contrast between LoRA and full fine-tuning. The open question for this project is whether those trade-offs still appear in a controlled, reproducible experiment that we run ourselves: same base model, same Alpaca instruction split, same optimizer schedule, and the same held-out evaluation. The instructor also asked us to go beyond loss and perplexity by reading actual model outputs, especially from the best quantitative conditions, and to keep catastrophic forgetting in view when judging whether a lower perplexity answer is actually preferable.

Relevant background for this area includes LoRA, QLoRA, Adafactor (Shazeer and Stern, 2018), TinyLlama (Zhang et al., 2024), and Stanford Alpaca (Taori et al., 2023). The experimental skeleton follows [Sugeerth's GPU Training Notebooks](https://github.com/sugeerth/gpu-training-notebooks/blob/de23a2271e31ae64ecd4634ddc6f356c14dbd869/LoRA_QLoRA_FineTuning.ipynb); this repository independently implements the comparison for a CPU-constrained reproduction and extends it with a rank ablation plus qualitative generation.

## Methods

All four conditions start from TinyLlama 1.1B Chat and use instruction–response examples from Stanford Alpaca. [Model](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) · [Dataset](https://huggingface.co/datasets/tatsu-lab/alpaca)

| Condition | Base weights | Trainable weights | Learning rate |
| --- | --- | --- | ---: |
| Full fine-tuning | BF16 | All model parameters | 0.00005 |
| LoRA r=64 | Frozen BF16 | Rank-64 adapters | 0.0002 |
| QLoRA r=64 | Frozen NF4, double-quantized | Rank-64 adapters | 0.0002 |
| **LoRA r=16** | Frozen BF16 | Rank-16 adapters | 0.0002 |

All adapters target the query, key, value, output, gate, up, and down projections in each decoder layer. Adapter scaling stays at alpha/rank = 2 and dropout stays at 0.05. The rank comparison keeps those settings, the optimizer, the learning rate, and the data fixed.

QLoRA stores the weights of 154 linear layers in NF4 and quantizes their scaling constants. The run checks that those layers are quantized and frozen before training the adapters.

Each condition uses Adafactor with eight steps of linear warmup, then a constant learning rate. Full fine-tuning uses a lower rate because all weights are updated. The comparison is between these training recipes. The recorded quantitative runs used an AMD EPYC 9V74 cloud CPU with two CPU threads and an 8 GiB memory limit.

This comparison connects directly to the course focus on transformer adaptation methods: we treat fine-tuning choice as an experimental factor rather than only a literature claim.

## Evaluation

### Quantitative protocol

- Seed 2026 defines a shared order over the original Alpaca row IDs. We select 48 held-out prompts and 48 training prompts, after excluding empty cases, exact normalized prompt duplicates, and examples exceeding 128 tokens. Each training run sees the same 48 examples in the same order with batch size 1. The model and dataset revisions and the selected rows are recorded in the run JSON files.
- We mask prompt tokens in the training and evaluation labels and include EOS on the response. Evaluation uses teacher-forced next-token negative log-likelihood, averaged over all unmasked target tokens in the held-out responses. Perplexity is the exponential of this average. Each condition is evaluated before and after training. The QLoRA starting score incorporates the effect of NF4 quantization.
- Training time covers the optimizer steps and excludes model loading and evaluation. Throughput counts complete input tokens, including the prompt. Peak RAM is the Linux process high-water RSS observed through final evaluation and includes model loading and quantization. The recorded quantitative runs used CPU, so the CUDA memory field is empty.
- The evaluation consists of 48 short examples from one dataset and one seed. It supports a descriptive comparison of these runs. Response perplexity measures agreement with the held-out reference tokens.

### Qualitative protocol

After ranking the quantitative runs, we regenerated the two lowest-perplexity fine-tunes (LoRA r=16 and LoRA r=64) on an NVIDIA GeForce RTX 4070 Laptop GPU with the same split and training recipe, then compared them with the frozen pretrained baseline on six fixed prompts covering concept explanation, instruction following, reasoning, general knowledge, summarization, and a simple explanation task. Decoding was greedy with identical `max_new_tokens`. The prompt suite and answers are in [results/qualitative.md](results/qualitative.md) and [results/qualitative.json](results/qualitative.json).

These generations are interpretive checks, not a second leaderboard. They ask whether the perplexity ranking matches response usefulness, instruction adherence, and signs of degraded general knowledge.

## Results

### Quantitative results

Each run completed 48 optimizer steps. The held-out scores cover 1,883 response tokens.

| Condition | Perplexity before | Perplexity after | Train time (s) | Peak process RAM (GiB) | Trainable parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full FT | 6.160 | 4.735 | 543.5 | 6.67 | 1,100,048,384 |
| LoRA r=64 | 6.160 | 3.823 | 115.1 | 3.99 | 50,462,720 |
| QLoRA r=64 | 6.275 | 3.896 | 134.0 | 4.34 | 50,462,720 |
| LoRA r=16 | 6.160 | 3.785 | 100.4 | 3.82 | 12,615,680 |

The dashed line shows the BF16 pretrained score. QLoRA's own pre-training score uses the quantized base.

![Comparison of held-out perplexity, training time, peak process RAM, and trainable parameters](results/comparison.png)

![Training response loss, smoothed over eight optimizer steps](results/training-loss.png)

The raw JSON files record the split, configuration, losses, and parameter update checks. [Run files](results/) · [Summary CSV](results/summary.csv)

### Qualitative results

On the measured ranking, LoRA r=16 and LoRA r=64 were the two strongest models by held-out perplexity, so they are the focus of the generation review. We regenerated those two adapters with the same split and recipe, then compared them with the frozen pretrained baseline under greedy decoding. The regenerated held-out perplexities stayed close to the CPU table (about 3.79 for r=16 and 3.81 for r=64).

Reading the six prompts changes the story in an important way:

- **Instruction following is not automatic.** For “Describe machine learning in exactly three bullet points,” the pretrained baseline actually produced three bullets. LoRA r=16 answered in prose and ignored the formatting constraint, even though it had the best quantitative score.
- **Reasoning can get worse after fine-tuning.** On the cats/mammals logic prompt, the baseline already fails, but both LoRA models collapse into the incorrect claim that all mammals are cats. That is a small but clear warning about treating held-out Alpaca perplexity as a general quality metric.
- **General knowledge can become more repetitive rather than more accurate.** The seasons answers from both LoRA models emphasize Earth “rotation” and never state axial tilt; they are shorter than the baseline but not better.
- **Style shifts are real.** The API “explain like I’m five” prompt is clearer from the baseline. LoRA r=16 falls into heavy repetition, which a perplexity table would not reveal.
- **Summarization is the friendliest task for the adapters.** Both LoRA ranks compress the LoRA paragraph cleanly, which is closer to the Alpaca-style behavior the fine-tune encourages.

See [results/qualitative.md](results/qualitative.md) for the side-by-side generations used in the discussion and video.

## Discussion

On this workload, adapter methods dominate full fine-tuning on every measured axis that matters for a constrained run: held-out perplexity, wall-clock time, peak process memory, and trainable parameter count. Full fine-tuning improves over the pretrained baseline, but it is the slowest and most memory-hungry condition and finishes with the worst post-training perplexity of the four recipes.

LoRA r=16 is the most efficient measured option. It uses about 1.1% as many trainable parameters as full fine-tuning, finishes fastest, and reaches the best held-out perplexity. Increasing the rank to 64 does not help on this tiny 48-example split; the extra capacity appears unnecessary for matching the short held-out references. QLoRA r=64 lands close to LoRA r=64 in perplexity, with a modest memory and time penalty relative to BF16 LoRA under our CPU measurement setup. The small rise in QLoRA's pre-training perplexity is consistent with storing the frozen base in NF4.

The qualitative pass is important precisely because the quantitative gaps among the adapter runs are small. When two LoRA ranks both beat full fine-tuning by a wide margin, reading the answers is what tells us whether the rank ablation changed behavior that a user would notice. In our reading, a small adapter is enough for this short instruction-tuning slice, and full fine-tuning is a poor use of the compute budget. At the same time, the generations show that the “best” perplexity model is not reliably the best answer on prompts outside the Alpaca reference distribution. That matches the instructor’s caution and the broader fine-tuning concern about optimizing the training objective while drifting on tasks we still care about.

These results do **not** establish that LoRA r=16 is universally best, that QLoRA is unnecessary on GPU, or that catastrophic forgetting is absent. They establish a descriptive ranking for one model, one dataset slice, one seed, and one CPU measurement environment, plus a limited prompt-level sanity check on the top quantitative models.

## Conclusions

- For this TinyLlama + Alpaca setup, parameter-efficient fine-tuning gives a better perplexity–cost trade-off than full fine-tuning.
- A lower LoRA rank (r=16) is enough; r=64 does not improve held-out perplexity here.
- QLoRA remains competitive with LoRA when the base must be compressed, but it is not the cheapest option in our CPU process-RAM comparison.
- Quantitative metrics should be paired with generated-answer review. Perplexity ranks models by reference-token fit; it does not automatically certify better answers on prompts we care about. In this project the best perplexity model was not the best instruction follower on our prompt suite.

### Limitations and next steps

- The training and evaluation sets are intentionally small (48 + 48 examples, 128-token cap) so the comparison stays reproducible on limited hardware.
- We report one seed. Confidence intervals would need repeated splits or seeds.
- Peak memory is process RSS on CPU for the main table; a CUDA-memory comparison would better match common GPU practice.
- The qualitative suite has six prompts and greedy decoding only. A larger rubric, sampled decoding, or automatic preference judgments would strengthen that section.
- Next steps include a GPU memory table, a broader forgetting probe, and testing whether the rank conclusion survives with more Alpaca examples.

## Contributions

| Person | Owned work |
| --- | --- |
| Jingyu Ruan | Project scope with the instructor, experiment design, training/evaluation code, quantitative runs, figures, qualitative generation comparison, and repository documentation |
| _Teammate name_ | _Record the sections owned before submission (for example video narration, qualitative rubric, or discussion write-up)._ |

Update this table so every teammate can explain an identifiable part of the investigation in the Zoom recording.

## Reproduce

The tested quantitative environment was Linux x86-64 with Python 3.12 and PyTorch 2.8.0. The first run downloads approximately 2.2 GB of model weights plus the Alpaca data. The four conditions run sequentially in fresh processes.

```bash
git clone https://github.com/jingyu-ruan/finetuning-experiments.git
cd finetuning-experiments
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export HF_HUB_DISABLE_XET=1
./run_experiments.sh reproduction cpu
```

To repeat a single condition, run `python train.py --method lora --rank 16 --out reproduction/lora-r16.json`. To rebuild figures and the CSV from four existing runs, run `python summarize.py reproduction`.

To regenerate the qualitative comparison after installing a CUDA or CPU PyTorch build plus the non-bitsandbytes packages in `requirements.txt`:

```bash
python qualitative.py --device cuda --out results/qualitative.json --markdown results/qualitative.md
```

QLoRA still requires `bitsandbytes`. LoRA-only qualitative runs do not.

## Repository layout

| Path | Role |
| --- | --- |
| `train.py` | One independent fine-tuning condition |
| `summarize.py` | Validate four runs and rebuild CSV/figures |
| `qualitative.py` | Baseline + top-2 LoRA generation comparison |
| `run_experiments.sh` | Sequential reproduction driver |
| `results/` | Measured JSON, CSV, plots, qualitative outputs |
| `docs/video-outline.md` | 10–15 minute Zoom outline |
| `CONTRIBUTIONS.md` | Team ownership notes |

## Sources and licenses

- The experimental design follows Sugeerth's GPU Training Notebooks. This repository independently implements the comparison and retains the model, dataset, and rank-64 adapter configuration. The optimizer, split, and workload are adapted to the CPU environment. [Reference notebook](https://github.com/sugeerth/gpu-training-notebooks/blob/de23a2271e31ae64ecd4634ddc6f356c14dbd869/LoRA_QLoRA_FineTuning.ipynb)
- TinyLlama is described by Zhang et al. The weights are licensed under Apache-2.0. [Paper](https://arxiv.org/abs/2401.02385) · [Model weights](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- Stanford Alpaca is attributed to Taori et al. The reproduction script downloads the dataset under CC BY-NC 4.0. [Project](https://github.com/tatsu-lab/stanford_alpaca) · [Dataset](https://huggingface.co/datasets/tatsu-lab/alpaca)
- The methods are documented by Hu et al. for LoRA, Dettmers et al. for QLoRA, and Shazeer and Stern for Adafactor. [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Adafactor](https://arxiv.org/abs/1804.04235)
