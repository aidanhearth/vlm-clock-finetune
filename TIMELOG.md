# Time log (work sample)

The engagement asks for a weekly time log; this is the same format, filled in for the sample itself.
Work was done with coding agents under my direction; "hours" are wall-clock hours of the working session.
GPU wall-clock is listed separately (the GPU was shared with other jobs, so it ran slower than a dedicated card).

| date (UTC+8) | hours | what | GPU wall-clock |
|---|---|---|---|
| 2026-12-02 10:10–10:45 | 0.6 | Read the brief; surveyed the last three weeks of VLM fine-tuning work and current tooling; chose base model and test design | – |
| 2026-12-02 10:15–10:50 | 0.6 | Clock renderer, dataset builder, PyTorch training loop, evaluation and report scripts; CPU smoke test on a 256M VLM | – |
| 2026-12-02 10:50–11:45 | 0.9 | GPU environment (torch 2.15 / CUDA 13.2, transformers 5.25), data build (20k synthetic + 6.9k real photos), fail-fast smoke run | 0.1 h |
| 2026-12-02 11:45–15:01 | 1.0 | Baseline + four ablation runs; found and fixed the pixel-cap bug (transformers v5 `SizeDict`), re-scored E0/E1 under the same cap | 3.3 h |
| 2026-12-02 15:01–15:30 | 0.8 | Paired significance tests, failure spot-checks at full resolution, resolution re-score, report, packaging | 0.1 h |
| 2026-12-02 17:15–19:00 | 0.3 | High-resolution re-score of E4 and a second-seed rerun of E4; updated report | 1.6 h |

Total: 4.2 h hands-on, 5.1 h GPU.
