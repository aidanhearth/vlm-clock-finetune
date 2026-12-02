# Teaching a 4B vision-language model to read analog clocks — LoRA fine-tune in plain PyTorch

A small, complete multimodal training run: data generator → training loop → held-out evaluation →
experiment log → report. Built as a work sample for a part-time multimodal-training engagement.

**Base model:** `Qwen/Qwen3.5-4B` (natively multimodal, 4.66B params) · **Method:** bf16 LoRA (r16) on the language
layers, plus vision encoder & merger in the shipped run (E4); loss on answer tokens only · **Hardware:** 1× NVIDIA RTX PRO 6000 Blackwell (96 GB)

**Links:** trained LoRA checkpoint (E4, 156 MB) → [Releases / v1.0](https://github.com/aidanhearth/vlm-clock-finetune/releases/tag/v1.0) ·
model card → [`checkpoint/README.md`](checkpoint/README.md) · experiment logs → [`runs/`](runs/) · write-up → [`REPORT.md`](REPORT.md) ·
time log → [`TIMELOG.md`](TIMELOG.md) · resume → [`resume/resume-Aidan-Su-ML.pdf`](resume/resume-Aidan-Su-ML.pdf)

## Results (held-out only; nothing here was used to pick settings)

Exact HH:MM accuracy on held-out tests (600–1,000 images each; real photos = 600 TickTockVQA test photos):

| run | seen styles | unseen styles | another team's clocks | **real photos** | blank image → invents a time | shape counting (untrained) |
|---|---|---|---|---|---|---|
| E0 base, zero-shot | 38.6% | 20.5% | 26.5% | 22.5% | 100% | 87.0% |
| E1 synthetic only | 98.3% | 59.9% | 34.7% | 17.2% ↓ | 100% | 95.7% |
| E2 + real photos | 97.8% | 58.7% | 32.8% | 25.2% | 100% | 91.3% |
| E3 + "No clock" negatives | 98.2% | 58.9% | 36.8% | 26.5% | 0% | 92.3% |
| **E4 + vision-encoder LoRA (shipped)** | **99.9%** | **78.9%** | 31.0% | **37.0%** | **0%** | 87.7% |

Real photos, E4 vs. base: exact 22.5% → 37.0%, within 5 min 48.0% → 70.7%, hour right 54.2% → 72.3%
(paired exact McNemar p < 0.001). Synthetic-only training (E1) made real photos *worse* (p = 0.009).
A second seed of E4 gave 34.3% on real photos and 73.0% on unseen styles (vs. 37.0% / 78.9%), so read those as ranges.
Full table, hand-swap error rates and significance tests: [`report/results_table.md`](report/results_table.md).
Write-up: [`REPORT.md`](REPORT.md).

![before/after](report/before_after.png)
![validation curves](report/val_curves.png)

Checkpoints are chosen on the `val` split only. Test splits are never looked at during training.

## Why these tests

Recent work warns that fine-tuning on synthetic images can raise synthetic scores while real-photo accuracy
stays flat or drops (MeasureBench, arXiv 2510.26865), and that narrow SFT can make a model answer even when
the image is blank (arXiv 2611.39855). So besides our own held-out clocks we test:

| split | what it is | trained on it? |
|---|---|---|
| `test_id` | our generator, styles seen in training, new images | no |
| `test_ood` | our generator, **styles never seen** (roman numerals, arrow/skeleton hands, new palettes, more tilt) | no |
| `test_ext` | another team's synthetic clocks (migonsa, arXiv 2505.10862): different renderer | no |
| `test_real` | **real photos** from the TickTockVQA test split (CVPR 2026 Findings, arXiv 2603.08011) | no |
| `shapes` | "how many red shapes?" — unrelated skill, checks nothing else broke | no |
| `blank` | flat colour / noise, no clock — does the model still invent a time? | no |

## Experiments

| run | what changes |
|---|---|
| E0 | base model, zero-shot |
| E1 | LoRA (r16, α32, lr 1e-4, 1 epoch) on 20k synthetic clocks |
| E2 | E1 + ~6.9k real photos from the TickTockVQA **train** split |
| E3 | E2 + ~5% no-clock negatives answered "No clock" (fights the "answers even on a blank image" trap) |
| E4 | E3 + LoRA on the vision encoder and merger too (does adapting the "eyes" help real photos?) — shipped, best on validation |

One change per run, so each row isolates one decision.

Full per-step logs: `runs/<run>/metrics.jsonl` (loss, lr, grad-norm, throughput, peak memory, val accuracy).

## Engineering notes

- Plain PyTorch loop (`train.py`): bf16 autocast, non-reentrant gradient checkpointing, gradient accumulation,
  cosine schedule with warm-up, grad-norm clipping, fused AdamW, periodic generation-based validation,
  best-checkpoint by val only, JSONL metrics. DDP-ready (`torchrun --nproc_per_node=N`); this sample ran on one GPU.
- Loss masking: training text = the exact inference prompt + answer + end-of-turn token, and only the answer
  tokens are supervised; the collator asserts the decoded supervised span equals the answer on the first batch.
- Fixed visual-token budget per image (`size={"shortest_edge","longest_edge"}` in pixels, multiples of 32×32),
  so batches have predictable memory.
- Library versions: torch 2.15.0, transformers 5.25.0, peft 0.22.0 (late Nov 2026).

## Reproduce

```bash
pip install torch==2.15.0 transformers==5.25.0 peft==0.22.0 pillow pyarrow
python make_data.py --out data            # synthetic clocks + probes (deterministic seeds)
python import_external.py --data data ... # optional: real photos + external clocks
python evaluate.py --model Qwen/Qwen3.5-4B --data data --out runs/E0-base
python train.py --model Qwen/Qwen3.5-4B --data data --run runs/E1-syn --train-split train_syn --val-split val_syn
python evaluate.py --model Qwen/Qwen3.5-4B --adapter runs/E1-syn/checkpoint-best --data data --out runs/E1-syn/eval
python report.py --data data --base runs/E0-base --runs runs/E1-syn,runs/E2-mix,runs/E3-mixneg,runs/E4-mixneg-vision --best runs/E4-mixneg-vision --out report
```

## What I would do next (with more hours)

1. GRPO / verifiable-reward stage (reward = minutes off), which recent work finds transfers to real photos better than SFT alone.
2. Hand-swap targeted negatives (the most common clock error), à la Swap-DPO.
3. 2-GPU FSDP2 run and a throughput/memory table vs. single GPU.
