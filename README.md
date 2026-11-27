# Post-training Qwen3-0.6B for math reasoning

This project post-trains a small base model, [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), on math word problems and measures what each step really changes. So far it covers:

- **An evaluation harness** for GSM8K and MATH-500, with confidence intervals and paired significance tests.
- **Baselines**: the base model zero-shot and few-shot, plus Qwen's official chat models.
- **Supervised fine-tuning (SFT)** on GSM8K with **LoRA vs DoRA**, using a hand-written training loop.

Everything ran on a single NVIDIA L4 GPU on [Modal](https://modal.com).

## Key results

- **SFT makes the base model usable without prompt examples.** GSM8K accuracy goes from **3.1% → 52.9%** (+49.8 pts, p < 0.001). Answers in the required `\boxed{}` format go from 5% to 98%.
- **But it only matches 8-shot prompting.** The same base model with 8 in-context examples scores 53.2% (difference −0.3 pts, p = 0.85). SFT reaches that level with no examples in the prompt and answers about 20% shorter (111 vs 139 tokens).
- **It is still well behind Qwen's own post-training.** Qwen3-0.6B (chat) scores 63.1% on GSM8K and 55.6% on MATH-500, against about 53% and 23% for SFT.
- **LoRA vs DoRA: no measurable accuracy difference.** Every head-to-head gap is ≤ 1.6 pts and none is significant. The gap is no larger than the difference between two seeds of the same method. DoRA takes **54% longer** to train (35% lower throughput).
- **One epoch beats three.** Dev accuracy and dev loss both get worse after the first epoch.

## Evaluation setup

| | |
|---|---|
| Benchmarks | GSM8K test (1,319 problems), MATH-500 (500 problems) |
| Decoding | Greedy with vLLM; max 1,024 tokens (GSM8K) / 2,048 (MATH-500). Some runs also draw 8 samples at T = 0.7 for mean@8, maj@8 and pass@8. |
| Strict accuracy | The last `\boxed{...}` must match the gold answer: numeric match for GSM8K, [Math-Verify](https://github.com/huggingface/Math-Verify) for MATH-500. This is the headline metric. |
| Flex accuracy | Also credits an unboxed final answer |
| Uncertainty | 95% CIs from a bootstrap over questions; model comparisons use a paired bootstrap on the same questions |

Prompting modes:

- **Zero-shot**: the base model with a plain `Question: … Answer:` prompt.
- **Few-shot**: the same prompt with 8 GSM8K or 4 MATH worked examples in front.
- **Chat**: Qwen's official chat template, with thinking mode off.
- **SFT**: a minimal ChatML prompt with no examples. Training and evaluation use exactly the same prompt text.

**No split overlap.** The few-shot examples come from the start of the GSM8K training set, and the 200-question dev set is the last 200 training rows. Both are removed from the SFT training data. MATH examples come from the MATH *train* split, never from MATH-500.

## Supervised fine-tuning

**Training data.** 7,265 GSM8K training solutions. Calculator annotations (`<<…>>`) are removed, and each solution ends with `The final answer is \boxed{X}.` Loss is computed only on the answer tokens.

**Adapters.** LoRA or DoRA on every attention and MLP projection: rank 16, α = 32, no dropout. That gives 10.09M (LoRA) or 10.44M (DoRA) trainable parameters, about 1.7% of the model.

**Training settings.** lr 4e-4, 1 epoch, max sequence length 512, AdamW, cosine schedule with 3% warmup, effective batch size 32 (4 × 8 gradient accumulation), bf16, gradient clipping at 1.0.

### A gotcha: the untrained end-of-turn token

The first SFT runs never stopped generating: about 100% of answers hit the token limit. Qwen3-0.6B-Base has `<|im_end|>` in its vocabulary but never learned to produce it. Its output-embedding row has norm 0.35, against a median of 0.97 across the vocabulary. LoRA doesn't train `lm_head`, so fine-tuning can't fix this. I ended each training answer with `<|endoftext|>`, a token the base model does use, and stopped generation on its token id instead. (vLLM stop *strings* don't match special tokens.) Truncation fell to about 1.5%.

### Choosing the setup

All choices used the 200-question GSM8K dev split:

1. **Learning-rate sweep** over {1e-4, 2e-4, 4e-4}, 1 epoch each. All six runs scored 62.5–65.0% on dev, within each other's confidence intervals. I picked 4e-4 for both methods because it had the lowest dev loss among the runs within 3 pts of the best.
2. **Longer training** (3 epochs, 2 seeds per method). Dev accuracy at each epoch:

   | Run | Epoch 1 | Epoch 2 | Epoch 3 |
   |---|---|---|---|
   | LoRA, seed 1 | 61.0 | 59.0 | 58.5 |
   | LoRA, seed 2 | 61.5 | 60.0 | 56.5 |
   | DoRA, seed 1 | 63.0 | 58.0 | 59.5 |
   | DoRA, seed 2 | 61.5 | 61.0 | 59.5 |

   Training loss drops sharply at every epoch boundary (≈0.50 → 0.40 → 0.29). Dev loss stays flat during epoch 2 and rises in epoch 3, so the model is memorising the training set rather than generalising.
3. **Final models**: 1 epoch at lr 4e-4, with two seeds per method.

**Dev vs test.** Dev accuracy (61–65%) runs about 10 points above test accuracy (≈53%). Picking the best of several runs on the same 200 questions explains a little of this. Most of it is likely because the dev questions come from the GSM8K train split, which Qwen3 probably saw during pretraining. All conclusions in this README use the held-out test set only.

![Train and dev loss for all SFT runs](sft/loss_curves.png)

## Results

### GSM8K (1,319 problems)

| Model | Strict acc. | 95% CI | Boxed answer | Mean tokens | maj@8 | pass@8 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B-Base, zero-shot | 3.1 | 2.2 – 4.1 | 5.0 | 538 | – | – |
| Qwen3-0.6B-Base, 8-shot | 53.2 | 50.5 – 55.8 | 90.7 | 139 | 67.4 | 84.5 |
| SFT LoRA, seed 1 | 52.9 | 50.2 – 55.4 | 98.3 | 111 | 60.0 | 80.4 |
| SFT LoRA, seed 2 | 52.5 | 49.7 – 55.2 | 97.4 | 120 | – | – |
| SFT DoRA, seed 1 | 53.3 | 50.5 – 56.0 | 98.0 | 113 | 60.6 | 80.0 |
| SFT DoRA, seed 2 | 50.9 | 48.1 – 53.5 | 97.7 | 119 | – | – |
| Qwen3-0.6B (chat) | 63.1 | 60.4 – 65.7 | 99.2 | 266 | 71.7 | 86.4 |
| Qwen3-4B (chat) | 90.3 | 88.7 – 91.9 | 99.9 | 300 | 92.5 | 95.5 |

### MATH-500 (500 problems)

| Model | Strict acc. | 95% CI | Boxed answer | Hit token limit | Mean tokens | maj@8 | pass@8 |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Base, zero-shot | 11.6 | 9.0 – 14.4 | 34.8 | 26.4 | 722 | – | – |
| Qwen3-0.6B-Base, 4-shot | 24.0 | 20.4 – 27.6 | 76.8 | 13.8 | 435 | 33.6 | 54.6 |
| SFT LoRA, seed 1 | 23.4 | 19.8 – 27.2 | 81.0 | 19.0 | 522 | – | – |
| SFT LoRA, seed 2 | 23.0 | 19.6 – 26.8 | 82.4 | 17.6 | 505 | – | – |
| SFT DoRA, seed 1 | 22.2 | 18.6 – 25.8 | 81.6 | 18.4 | 513 | – | – |
| SFT DoRA, seed 2 | 23.4 | 19.8 – 27.0 | 83.2 | 16.8 | 483 | – | – |
| Qwen3-0.6B (chat) | 55.6 | 51.4 – 59.8 | 92.4 | 7.8 | 671 | 62.6 | 79.0 |
| Qwen3-4B (chat) | 81.2 | 77.8 – 84.6 | 90.2 | 10.2 | 779 | 87.2 | 92.2 |

All numbers are percentages except mean tokens.

### Are the differences real? (paired bootstrap)

| Comparison | GSM8K Δ (95% CI) | p | MATH-500 Δ (95% CI) | p |
|---|---|---|---|---|
| DoRA vs LoRA, seed 1 | +0.4 (−1.4, +2.3) | 0.70 | −1.2 (−3.8, +1.4) | 0.38 |
| DoRA vs LoRA, seed 2 | −1.6 (−3.2, +0.0) | 0.053 | +0.4 (−2.0, +3.0) | 0.78 |
| SFT LoRA vs base zero-shot | +49.8 (+46.9, +52.5) | < 0.001 | +11.8 (+7.6, +15.8) | < 0.001 |
| SFT LoRA vs base few-shot | −0.3 (−3.0, +2.4) | 0.85 | −0.6 (−4.2, +3.2) | 0.83 |
| SFT LoRA vs Qwen3-0.6B (chat) | −10.2 (−13.1, −7.4) | < 0.001 | −32.2 (−36.6, −27.4) | < 0.001 |

### Training cost: LoRA vs DoRA

3 epochs, seed 1, one L4 GPU:

| | Trainable params | Adapter size | Peak memory | Throughput | Wall-clock | GPU cost* |
|---|---|---|---|---|---|---|
| LoRA | 10.09M | 40.4 MB | 10.2 GB | 2,380 tok/s | 26.6 min | $0.35 |
| DoRA | 10.44M | 41.8 MB | 11.2 GB | 1,545 tok/s | 41.0 min | $0.55 |

\*At $0.80 per GPU-hour.

### Error analysis

I looked at the first 50 GSM8K test problems the SFT LoRA (seed 1) model got wrong:

- **47** have a properly boxed but wrong answer.
- **3** were cut off at the token limit.
- **0** are missing the box.

So the format is fully learned and the remaining failures are reasoning mistakes. Typical errors are misreading the question, such as multiplying by eggs-per-omelette twice, or setting up the wrong relationship in an age problem.

## Takeaways

1. **On GSM8K, SFT mostly teaches the format.** It brings the zero-shot model up to the level that 8 in-context examples already reach. It does this with shorter prompts and shorter answers, but it adds no reasoning ability beyond that.
2. **Transfer to harder math is limited.** On MATH-500, SFT on GSM8K beats zero-shot (+11.8 pts) but only matches 4-shot prompting. About 18% of its MATH-500 answers run into the 2,048-token limit.
3. **SFT holds up worse under sampling.** At T = 0.7, the SFT model's average single-sample accuracy (mean@8 = 42.7%) is 10 pts below its greedy score. For the 8-shot base model the drop is only 2.5 pts (50.7% vs 53.2%). Its maj@8 is also lower (60.0% vs 67.4%).
4. **Use LoRA at this scale.** DoRA brings no accuracy gain here and costs about 1.5× the training time.
5. **Train for less.** With about 7k examples, one epoch is enough; more epochs overfit.

## Running it

`common.py` holds everything shared: dataset loading, prompts, answer extraction and grading, bootstrap and pass@k metrics, and vLLM evaluation. It doubles as an evaluation command line:

```bash
python common.py <model_path> <out.json> [mode] [dataset] [split] [samples]
# e.g. python common.py Qwen/Qwen3-0.6B-Base out.json fewshot gsm8k test 8
```

The training and evaluation notebooks ran on a Modal GPU container, with checkpoints and results synced to a Modal Volume. The repo includes the training logs, per-checkpoint dev scores, adapter configs, and per-question outputs for every test run. Adapter weights are not included.

## Next

Distillation from Qwen3-4B and GRPO are in progress. Both target the gaps above: distillation tests whether longer, clearer reasoning traces close the 10-point gap to Qwen3-0.6B (chat), and GRPO tests whether reward-based training turns pass@8 (80%) into higher greedy accuracy (53%).