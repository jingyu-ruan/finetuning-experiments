# Comparing Full Fine-Tuning, LoRA, and QLoRA

How much does the choice of fine-tuning method change held-out response perplexity, training time, and memory on a small instruction-tuning workload? We compare three methods on the same pretrained model and add a LoRA rank comparison.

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

Each condition uses Adafactor with eight steps of linear warmup, then a constant learning rate. Full fine-tuning uses a lower rate because all weights are updated. The comparison is between these training recipes. The recorded runs used an AMD EPYC 9V74 cloud CPU with two CPU threads and an 8 GiB memory limit.

## Evaluation

- Seed 2026 defines a shared order over the original Alpaca row IDs. We select 48 held-out prompts and 48 training prompts, after excluding empty cases, exact normalized prompt duplicates, and examples exceeding 128 tokens. Each training run sees the same 48 examples in the same order with batch size 1. The model and dataset revisions and the selected rows are recorded in the run JSON files.
- We mask prompt tokens in the training and evaluation labels and include EOS on the response. Evaluation uses teacher-forced next-token negative log-likelihood, averaged over all unmasked target tokens in the held-out responses. Perplexity is the exponential of this average. Each condition is evaluated before and after training. The QLoRA starting score incorporates the effect of NF4 quantization.
- Training time covers the optimizer steps and excludes model loading and evaluation. Throughput counts complete input tokens, including the prompt. Peak RAM is the Linux process high-water RSS observed through final evaluation and includes model loading and quantization. The runs used CPU, so the CUDA memory field is empty.
- The evaluation consists of 48 short examples from one dataset and one seed. It supports a descriptive comparison of these runs. Response perplexity measures agreement with the held-out reference tokens.

## Results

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

## Reproduce

The tested environment was Linux x86-64 with Python 3.12 and PyTorch 2.8.0. The first run downloads approximately 2.2 GB of model weights plus the Alpaca data. The four conditions run sequentially in fresh processes.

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

## Sources and licenses

- The experimental design follows Sugeerth's GPU Training Notebooks. This repository independently implements the comparison and retains the model, dataset, and rank-64 adapter configuration. The optimizer, split, and workload are adapted to the CPU environment. [Reference notebook](https://github.com/sugeerth/gpu-training-notebooks/blob/de23a2271e31ae64ecd4634ddc6f356c14dbd869/LoRA_QLoRA_FineTuning.ipynb)
- TinyLlama is described by Zhang et al. The weights are licensed under Apache-2.0. [Paper](https://arxiv.org/abs/2401.02385) · [Model weights](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- Stanford Alpaca is attributed to Taori et al. The reproduction script downloads the dataset under CC BY-NC 4.0. [Project](https://github.com/tatsu-lab/stanford_alpaca) · [Dataset](https://huggingface.co/datasets/tatsu-lab/alpaca)
- The methods are documented by Hu et al. for LoRA, Dettmers et al. for QLoRA, and Shazeer and Stern for Adafactor. [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Adafactor](https://arxiv.org/abs/1804.04235)
