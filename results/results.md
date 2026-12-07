## Summary (all seeds pooled)

| Agent | Mean score | Std dev | Landed | On pad | Timed out | Crashed | Avg length |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random actions | -194.3 | 120.8 | 0% | 0% | 0% | 100% | 90 |
| PPO, built-in reward | 256.9 | 29.1 | 99% | 99% | 1% | 0% | 334 |
| A: time penalty | 264.4 | 27.5 | 99% | 99% | 0% | 0% | 289 |
| B: hover bonus | 24.3 | 159.6 | 33% | 33% | 67% | 0% | 798 |
| C: improvement reward | 266.9 | 22.7 | 100% | 100% | 0% | 0% | 301 |

## Per seed

| Agent | Seed | Mean score | Std dev | Landed | On pad | Timed out | Crashed | Avg length |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, built-in reward | 0 | 261.1 | 20.5 | 100% | 100% | 0% | 0% | 325 |
| PPO, built-in reward | 1 | 262.2 | 20.7 | 100% | 100% | 0% | 0% | 309 |
| PPO, built-in reward | 2 | 247.3 | 39.5 | 96% | 96% | 3% | 1% | 369 |
| A: time penalty | 0 | 272.8 | 21.1 | 100% | 100% | 0% | 0% | 265 |
| A: time penalty | 1 | 264.1 | 24.4 | 99% | 99% | 1% | 0% | 281 |
| A: time penalty | 2 | 256.4 | 33.2 | 99% | 97% | 0% | 1% | 322 |
| B: hover bonus | 0 | -115.1 | 21.4 | 0% | 0% | 100% | 0% | 1000 |
| B: hover bonus | 1 | -56.9 | 29.0 | 0% | 0% | 100% | 0% | 1000 |
| B: hover bonus | 2 | 244.9 | 20.5 | 100% | 100% | 0% | 0% | 393 |
| C: improvement reward | 0 | 255.3 | 21.5 | 100% | 100% | 0% | 0% | 362 |
| C: improvement reward | 1 | 275.9 | 20.8 | 100% | 100% | 0% | 0% | 257 |
| C: improvement reward | 2 | 269.4 | 20.8 | 100% | 100% | 0% | 0% | 283 |
