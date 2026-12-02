# Summary report — teaching Qwen3.5-4B to read analog clocks (LoRA, plain PyTorch)

## Goal
Take an open 4B vision-language model, teach it one visual skill it is weak at — reading analog clocks — and
measure the gain honestly: on clock styles it never saw, on another team's clocks, on real photos, and on
probes that catch the usual side effects of narrow fine-tuning (forgetting, and answering when there is
nothing to read).

## Data
- **Synthetic (ours, `clocks.py`):** 20,000 procedurally rendered clocks with exact labels: 3 numeral styles,
  2 hand shapes, 6 palettes, tilt/squash, background clutter, a distractor second hand on 30%.
  A separate style family (roman numerals, arrow/skeleton hands, 3 new palettes, more tilt) is reserved for testing.
- **Real photos:** TickTockVQA (CVPR 2026 Findings). 6,936 photos from its train split for training, 300 held
  out for validation, and 600 sampled from its *test* split for testing only. The test photos come from
  OpenImages/COCO while the training photos come from VisualGenome/SBU/CC12M/ImageNet, so the real-photo test is
  also a source shift. No test image hash appears in train.
- **Negatives:** 1,000 images with no clock (shapes, flat colour, noise; own random seeds) answered "No clock".
- **Probes, never trained on:** 600 clocks from another team's renderer (migonsa, three styles), 100 blank/noise
  images, 300 "how many red shapes" questions.

## Model and training
Qwen3.5-4B (hybrid Gated-DeltaNet + attention), bf16. LoRA r=16, α=32, dropout 0.05 on every linear layer of the
language model — 248 modules including the DeltaNet projections (`in_proj_qkv/z/a/b`, `out_proj`); the vision
encoder stays frozen (E4 also adapts it and the merger). Loss on answer tokens only. AdamW (fused), lr 1e-4,
5% warm-up, cosine decay, batch 16, one epoch, grad-norm clip 1.0, non-reentrant gradient checkpointing.
196–400 visual tokens per image. One RTX PRO 6000 Blackwell (96 GB), torch 2.15 / CUDA 13.2, transformers 5.25,
peft 0.22, flash-linear-attention 0.6. Each run: 35–45 min, 22–33 GB peak.
Checkpoints are chosen on validation only; test splits are only scored once at the end.

## Results (exact HH:MM; held-out)

| | seen styles | unseen styles | another team's clocks | real photos | blank image → invents a time | shape counting (untrained) |
|---|---|---|---|---|---|---|
| E0 base | 38.6% | 20.5% | 26.5% | 22.5% | 100% | 87.0% |
| E1 synthetic only | 98.3% | 59.9% | 34.7% | **17.2%** | 100% | 95.7% |
| E2 + real photos | 97.8% | 58.7% | 32.8% | 25.2% | 100% | 91.3% |
| E3 + "No clock" negatives | 98.2% | 58.9% | 36.8% | **26.5%** | **0%** | 92.3% |
| **E4 + LoRA on vision encoder & merger** | **99.9%** | **78.9%** | 31.0% | **37.0%** | **0%** | 87.7% |

E4 has the best validation score (77.8% vs. 72.9% for E3) and is the shipped adapter; it was picked on validation, not on these tests.

Full table with ±5-minute accuracy, hour accuracy and mean error: `report/results_table.md`.

## What worked, what didn't
1. **Synthetic-only fine-tuning made real photos worse.** E1 lifted every synthetic test (unseen styles 20.5% →
   59.9%) but exact accuracy on real photos fell from 22.5% to 17.2% (paired exact McNemar p = 0.009). This
   matches the MeasureBench finding that synthetic SFT can overfit to rendered patterns.
2. **Real photos in the mix fixed the regression.** E2/E3 recover and pass the base model on real photos
   (E3: 26.5%, p = 0.011 vs. base; within 5 minutes: 48.0% → 56.0%, p < 0.001) while keeping synthetic gains.
3. **Five percent negatives removed hallucinated times.** Every model up to E2 — including the untouched base —
   answered a time for 100/100 blank images; E3 answers "No clock" for all of them, with no loss elsewhere.
4. **No sign of forgetting** on the untrained shape-counting probe (base 87.0%; fine-tunes 87.7–95.7%).
5. **Adapting the vision encoder helped real photos most — with one trade-off.** E4 vs. E3: real photos 26.5% →
   37.0% exact (p < 0.001; within 5 minutes 70.7%, hour right 72.3%), unseen styles 58.9% → 78.9%. But on the
   other team's *distorted* dials it fell from 36.5% to 17.0% (all three of their styles: 36.8% → 31.0%, p = 0.003):
   the adapted encoder leans on the round dials it was trained on. A clock style where both hands have the same
   thickness stays at 16–18% for every model, base included.
6. **Real photos remain the hard part.** Many test photos show a small clock tower or a wristwatch at an angle;
   at ≤400 visual tokens the dial can be a few dozen pixels wide. Hand-swap errors (reading the hour from the
   minute hand) stay at 5–7% of answers in every run (E4: 5.2%). I spot-checked failures at full resolution: the labels
   I checked were right; the models really misread tail and tip of the hands.
7. **Resolution is not the main bottleneck.** Re-scoring real photos with 1,024 instead of ≤400 visual tokens
   moved the base model from 22.5% to 23.0% exact (within 5 min 48.0% → 52.2%) and E1 from 17.2% to 20.7%.
   It helps a little; the models genuinely misread real dials. The shipped E4 adapter at 1,024 tokens: 37.0% → 38.5%
   exact (within 5 min 70.7% → 72.8%).
8. **Seed check.** Re-running E4 with a different seed (LoRA init + data order): real photos 34.3% (vs. 37.0%;
   difference between seeds not significant, p = 0.10; still far above base, p < 0.001), unseen styles 73.0% (vs. 78.9%,
   p < 0.001 between seeds), another team's clocks 31.3% (vs. 31.0%), blank-image hallucination 0% in both. So the
   gains hold, but the unseen-style number moves by ~6 points with the seed — quote it as a range (73–79%).

## Issues met
- torch 2.15.0 is only published for CUDA 13.2/13.4; the CUDA 12.8/13.0 indexes stop at 2.14.
- In transformers 5.x the image processor's `size` is a `SizeDict` object, not a dict; my first pixel-cap code
  silently did nothing and a large real photo hit an out-of-memory error mid-run. Fixed, added a check that fails
  fast if the cap is not applied, and re-scored E0/E1 under the same cap.
- Qwen3.5's processor needs torchvision even for still images (video processor import); a 3-step smoke run at
  the start of every GPU job caught it in 30 seconds.

## Next steps
1. Crop-then-read (detect the dial, read at full resolution) and/or a larger visual-token budget for real photos.
2. A verifiable-reward stage (GRPO, reward = minutes off) and swapped-hand hard negatives.
3. More seeds (two so far) and a 2-GPU FSDP2 run with a throughput/memory table.
