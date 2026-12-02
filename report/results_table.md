Cells: exact / within 5 min / hour right / mean abs error in minutes.

| run | our clocks, seen styles | our clocks, **unseen** styles | another team's clocks (never trained) | **real photos** (TickTockVQA test) | shapes counting (forgetting check) | blank image: still answers a time |
|---|---|---|---|---|---|---|
| E0 base (no training) | 38.6% / 95.1% / 94.6% / 3.72 | 20.5% / 84.2% / 84.6% / 10.3 | 26.5% / 73.0% / 81.8% / 30.8 | 22.5% / 48.0% / 54.2% / 80.96 | 87.0% | 100.0% |
| E1-syn | 98.3% / 100.0% / 99.9% / 0.02 | 59.9% / 97.3% / 95.8% / 2.1 | 34.7% / 79.8% / 85.3% / 17.05 | 17.2% / 53.8% / 59.0% / 71.37 | 95.7% | 100.0% |
| E2-mix | 97.8% / 100.0% / 99.7% / 0.02 | 58.7% / 97.7% / 96.4% / 1.84 | 32.8% / 80.2% / 84.7% / 18.86 | 25.2% / 56.2% / 58.0% / 70.97 | 91.3% | 100.0% |
| E3-mixneg | 98.2% / 100.0% / 100.0% / 0.02 | 58.9% / 97.9% / 96.4% / 1.69 | 36.8% / 82.5% / 86.3% / 18.35 | 26.5% / 56.0% / 58.3% / 66.97 | 92.3% | 0.0% |
| E4-mixneg-vision | 99.9% / 100.0% / 100.0% / 0.0 | 78.9% / 99.7% / 98.9% / 0.7 | 31.0% / 78.8% / 87.5% / 18.12 | 37.0% / 70.7% / 72.3% / 41.23 | 87.7% | 0.0% |


| run | train split | LoRA on | r / alpha / lr | steps | train time | peak GPU mem | best val exact |
|---|---|---|---|---|---|---|---|
| E1-syn | train_syn | llm | 16 / 32 / 0.0001 | 1250 | 35.2 min | 22.1 GB | 97.0% |
| E2-mix | train_mix | llm | 16 / 32 / 0.0001 | 1683 | 43.6 min | 33.23 GB | 69.5% |
| E3-mixneg | train_mixneg | llm | 16 / 32 / 0.0001 | 1746 | 34.9 min | 33.23 GB | 72.9% |
| E4-mixneg-vision | train_mixneg | llm,projector,vision | 16 / 32 / 0.0001 | 1746 | 45.5 min | 34.18 GB | 77.8% |


| run | real photos: hand-swap errors (hour read from the minute hand or vice versa) |
|---|---|
| E0 base (no training) | 6.2% |
| E1-syn | 7.0% |
| E2-mix | 7.3% |
| E3-mixneg | 7.2% |
| E4-mixneg-vision | 5.2% |

Paired significance vs. base (exact match, same images):

| run vs base | split | only run right | only base right | p (exact McNemar) |
|---|---|---|---|---|
| E1-syn | test_real | 55 | 87 | 0.0090 |
| E1-syn | test_ext | 118 | 69 | 0.0004 |
| E1-syn | test_ood | 450 | 56 | 0.0000 |
| E2-mix | test_real | 47 | 31 | 0.0888 |
| E2-mix | test_ext | 109 | 71 | 0.0057 |
| E2-mix | test_ood | 434 | 52 | 0.0000 |
| E3-mixneg | test_real | 53 | 29 | 0.0106 |
| E3-mixneg | test_ext | 125 | 63 | 0.0000 |
| E3-mixneg | test_ood | 440 | 56 | 0.0000 |
| E4-mixneg-vision | test_real | 120 | 33 | 0.0000 |
| E4-mixneg-vision | test_ext | 82 | 55 | 0.0260 |
| E4-mixneg-vision | test_ood | 590 | 6 | 0.0000 |
