# Zoom recording outline (10–15 minutes)

Use the README figures and `results/qualitative.md` as the shared screen. Slides are optional.

| Time | Section | Talking points |
| --- | --- | --- |
| 0:00–2:00 | Purpose | We extended the LoRA presentation into a controlled experiment. Research question: how do full FT, LoRA, and QLoRA trade off perplexity, time, and memory on TinyLlama + Alpaca, and does LoRA rank matter? Mention instructor feedback on reading real outputs. |
| 2:00–5:00 | Methods | Same model revision, same 48/48 split, Adafactor, identical adapter targets. Four conditions: Full FT, LoRA r=64, QLoRA r=64, LoRA r=16. Note CPU measurement environment for the main table. |
| 5:00–7:00 | Evaluation | Held-out response NLL/perplexity with prompt tokens masked. Cost metrics: train time, peak process RAM, trainable parameters. Qualitative suite: six prompts, greedy decoding, baseline + top-2 LoRA models. |
| 7:00–11:00 | Results | Walk through `comparison.png` and `training-loss.png`. Rank the methods. Then open `qualitative.md` and compare 2–3 prompts live, including one general-knowledge or reasoning prompt. |
| 11:00–13:30 | Discussion | Why adapters beat full FT here; why r=16 is enough on this tiny split; what perplexity does and does not mean; what the generations suggest about usefulness vs reference fit. |
| 13:30–15:00 | Conclusions | Limitations (small data, one seed, CPU RSS), next steps, and what the course idea was: treat adaptation methods as something to measure, not only to cite. |

## Demo checklist

- [ ] Open the GitHub README
- [ ] Show the results table and both plots
- [ ] Show at least two qualitative prompt comparisons
- [ ] State the final takeaway in one sentence
- [ ] Paste the Zoom link into the README before Brightspace submission
