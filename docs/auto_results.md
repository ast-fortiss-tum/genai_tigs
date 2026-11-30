# Auto-generated results (2026-11-30 04:44)

Written by `scripts/auto_summary.py` from `runs/main` (machine snapshot; interpretation is in WORKLOG.md).

## Queue status (last lines of runs/main/status.log)
```
2026-11-29 20:42:12 analysis imagenet_pizza fp vs dp written
2026-11-29 20:43:30 analysis imagenet_pizza fp vs dp-paper written
2026-11-29 20:45:27 t3_separate imagenet_pizza n100 written
2026-11-29 20:46:10 div_perm imagenet_pizza n100 written
2026-11-29 20:46:14 phase B (imagenet_pizza) pushed
2026-11-29 20:46:14 imagenet_teddy fp -> 100 seeds, attempt 1 (have 50)
2026-11-29 23:43:46 imagenet_teddy fp exit 0 (have 100/100)
2026-11-29 23:43:46 imagenet_teddy dp -> 100 seeds, attempt 1 (have 50)
2026-11-30 01:19:43 imagenet_teddy dp exit 0 (have 100/100)
2026-11-30 01:19:43 imagenet_teddy dp-paper -> 100 seeds, attempt 1 (have 50)
2026-11-30 04:39:18 imagenet_teddy dp-paper exit 0 (have 100/100)
2026-11-30 04:40:33 analysis imagenet_teddy fp vs dp written
2026-11-30 04:41:57 analysis imagenet_teddy fp vs dp-paper written
2026-11-30 04:44:09 t3_separate imagenet_teddy n100 written
2026-11-30 04:44:56 div_perm imagenet_teddy n100 written
```

## Seeds per arm

| Task | fp | dp | dp-paper | dp-paper-nostyle |
|---|---|---|---|---|
| cifar10 | 100 | 100 | 100 | 50 |
| imagenet_pizza | 100 | 100 | 100 | 50 |
| imagenet_teddy | 100 | 100 | 100 | 50 |
| celebahq | 50 | 50 | 50 | 0 |

## RQ1-RQ3 (paired: first n seeds common to FP and arm)

validity = seed_ok %, Fisher p; eff = % of valid seeds with a failure (low level), Fisher p; iters = mean iterations to first failure (low / high), Mann-Whitney p.

| Task | Arm | n | validity FP / arm (p) | eff low FP / arm (p) | iters low FP / arm (p) | iters high FP / arm (p) |
|---|---|---|---|---|---|---|
| cifar10 | dp | 100 | 90 / 81 (0.11) | 94 / 91 (0.55) | 69 / 61 (0.38) | 14 / 11 (0.47) |
| cifar10 | dp-paper | 100 | 90 / 86 (0.51) | 94 / 91 (0.4) | 69 / 54 (0.066) | 14 / 10 (0.18) |
| cifar10 | dp-paper-nostyle | 50 | 94 / 84 (0.2) | 91 / 88 (0.73) | 72 / 63 (0.56) | 14 / 13 (0.73) |
| imagenet_pizza | dp | 100 | 77 / 65 (0.086) | 94 / 97 (0.45) | 75 / 71 (0.75) | 13 / 11 (0.55) |
| imagenet_pizza | dp-paper | 100 | 77 / 85 (0.21) | 94 / 96 (0.48) | 75 / 120 (5.9e-05) | 13 / 19 (0.0014) |
| imagenet_pizza | dp-paper-nostyle | 50 | 78 / 58 (0.053) | 97 / 100 (1) | 74 / 73 (0.89) | 13 / 11 (0.55) |
| imagenet_teddy | dp | 100 | 91 / 57 (4.3e-08) | 100 / 100 (1) | 46 / 32 (0.053) | 6 / 4 (0.15) |
| imagenet_teddy | dp-paper | 100 | 91 / 93 (0.8) | 100 / 100 (1) | 46 / 36 (0.097) | 6 / 5 (0.095) |
| imagenet_teddy | dp-paper-nostyle | 50 | 90 / 64 (0.0037) | 100 / 100 (1) | 54 / 36 (0.083) | 7 / 4 (0.047) |
| celebahq | dp | 50 | 98 / 98 (1) | 71 / 71 (1) | 102 / 112 (0.49) | 28 / 26 (0.82) |
| celebahq | dp-paper | 50 | 98 / 98 (1) | 71 / 69 (1) | 102 / 98 (0.76) | 28 / 25 (0.63) |

## RQ6 diversity, pre-registered test (WORKLOG (23))

Eq. 6 on the classifier input, failure images; diff = D_arm - D_FP; permutation p (10k), 95% bootstrap CI, Holm per arm and feature space over the task x level tests listed. **Primary = ResNet-50.**

| Arm | Feature | Task | Level | n seeds | D FP | D arm | diff [95% CI] | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| dp | resnet50 | cifar10 | low | 100 | 0.537 | 0.546 | +0.009 [-0.017, +0.037] | 0.485 | 1 |
| dp | resnet50 | cifar10 | high | 100 | 0.542 | 0.540 | -0.003 [-0.030, +0.025] | 0.848 | 1 |
| dp | resnet50 | imagenet_pizza | low | 100 | 0.363 | 0.364 | +0.001 [-0.045, +0.045] | 0.968 | 1 |
| dp | resnet50 | imagenet_pizza | high | 100 | 0.411 | 0.414 | +0.003 [-0.050, +0.059] | 0.906 | 1 |
| dp | resnet50 | imagenet_teddy | low | 100 | 0.543 | 0.577 | +0.034 [+0.002, +0.066] | 0.05 | 0.4 |
| dp | resnet50 | imagenet_teddy | high | 100 | 0.559 | 0.582 | +0.023 [-0.010, +0.054] | 0.144 | 1 |
| dp | resnet50 | celebahq | low | 50 | 0.624 | 0.664 | +0.041 [-0.076, +0.157] | 0.51 | 1 |
| dp | resnet50 | celebahq | high | 50 | 0.634 | 0.653 | +0.019 [-0.059, +0.099] | 0.631 | 1 |
| dp | clip | cifar10 | low | 100 | 0.221 | 0.222 | +0.001 [-0.019, +0.019] | 0.953 | 1 |
| dp | clip | cifar10 | high | 100 | 0.221 | 0.228 | +0.007 [-0.012, +0.027] | 0.473 | 1 |
| dp | clip | imagenet_pizza | low | 100 | 0.147 | 0.146 | -0.001 [-0.017, +0.014] | 0.877 | 1 |
| dp | clip | imagenet_pizza | high | 100 | 0.172 | 0.164 | -0.008 [-0.032, +0.018] | 0.519 | 1 |
| dp | clip | imagenet_teddy | low | 100 | 0.230 | 0.239 | +0.009 [-0.015, +0.031] | 0.495 | 1 |
| dp | clip | imagenet_teddy | high | 100 | 0.234 | 0.247 | +0.013 [-0.009, +0.035] | 0.244 | 1 |
| dp | clip | celebahq | low | 50 | 0.396 | 0.376 | -0.020 [-0.051, +0.013] | 0.193 | 1 |
| dp | clip | celebahq | high | 50 | 0.388 | 0.390 | +0.002 [-0.025, +0.027] | 0.89 | 1 |
| dp-paper | resnet50 | cifar10 | low | 100 | 0.537 | 0.540 | +0.003 [-0.022, +0.028] | 0.819 | 1 |
| dp-paper | resnet50 | cifar10 | high | 100 | 0.542 | 0.546 | +0.003 [-0.025, +0.032] | 0.805 | 1 |
| dp-paper | resnet50 | imagenet_pizza | low | 100 | 0.363 | 0.457 | +0.093 [+0.033, +0.156] | 0.0063 | 0.0378 ** |
| dp-paper | resnet50 | imagenet_pizza | high | 100 | 0.411 | 0.490 | +0.079 [+0.015, +0.144] | 0.0243 | 0.121 |
| dp-paper | resnet50 | imagenet_teddy | low | 100 | 0.543 | 0.593 | +0.050 [+0.019, +0.082] | 0.0018 | 0.0126 ** |
| dp-paper | resnet50 | imagenet_teddy | high | 100 | 0.559 | 0.621 | +0.062 [+0.031, +0.096] | 0.0001 | 0.0008 ** |
| dp-paper | resnet50 | celebahq | low | 50 | 0.624 | 0.632 | +0.008 [-0.108, +0.133] | 0.896 | 1 |
| dp-paper | resnet50 | celebahq | high | 50 | 0.634 | 0.635 | +0.002 [-0.082, +0.088] | 0.975 | 1 |
| dp-paper | clip | cifar10 | low | 100 | 0.221 | 0.230 | +0.008 [-0.011, +0.026] | 0.396 | 1 |
| dp-paper | clip | cifar10 | high | 100 | 0.221 | 0.229 | +0.009 [-0.008, +0.026] | 0.299 | 1 |
| dp-paper | clip | imagenet_pizza | low | 100 | 0.147 | 0.208 | +0.061 [+0.033, +0.089] | 0.0001 | 0.0008 ** |
| dp-paper | clip | imagenet_pizza | high | 100 | 0.172 | 0.217 | +0.045 [+0.013, +0.077] | 0.0083 | 0.0581 |
| dp-paper | clip | imagenet_teddy | low | 100 | 0.230 | 0.241 | +0.011 [-0.013, +0.036] | 0.372 | 1 |
| dp-paper | clip | imagenet_teddy | high | 100 | 0.234 | 0.258 | +0.024 [+0.002, +0.046] | 0.0449 | 0.269 |
| dp-paper | clip | celebahq | low | 50 | 0.396 | 0.388 | -0.008 [-0.039, +0.023] | 0.574 | 1 |
| dp-paper | clip | celebahq | high | 50 | 0.388 | 0.382 | -0.007 [-0.035, +0.020] | 0.628 | 1 |
| dp-paper-nostyle | resnet50 | cifar10 | low | 50 | 0.526 | 0.544 | +0.018 [-0.016, +0.054] | 0.326 | 1 |
| dp-paper-nostyle | resnet50 | cifar10 | high | 50 | 0.527 | 0.542 | +0.015 [-0.025, +0.055] | 0.477 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_pizza | low | 50 | 0.347 | 0.366 | +0.019 [-0.055, +0.083] | 0.594 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_pizza | high | 50 | 0.399 | 0.417 | +0.018 [-0.061, +0.100] | 0.675 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_teddy | low | 50 | 0.544 | 0.571 | +0.027 [-0.018, +0.072] | 0.264 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_teddy | high | 50 | 0.562 | 0.572 | +0.010 [-0.038, +0.056] | 0.685 | 1 |
| dp-paper-nostyle | clip | cifar10 | low | 50 | 0.225 | 0.218 | -0.008 [-0.034, +0.019] | 0.573 | 1 |
| dp-paper-nostyle | clip | cifar10 | high | 50 | 0.227 | 0.228 | +0.002 [-0.025, +0.028] | 0.91 | 1 |
| dp-paper-nostyle | clip | imagenet_pizza | low | 50 | 0.140 | 0.134 | -0.006 [-0.026, +0.014] | 0.574 | 1 |
| dp-paper-nostyle | clip | imagenet_pizza | high | 50 | 0.167 | 0.161 | -0.006 [-0.044, +0.037] | 0.783 | 1 |
| dp-paper-nostyle | clip | imagenet_teddy | low | 50 | 0.233 | 0.250 | +0.017 [-0.015, +0.047] | 0.316 | 1 |
| dp-paper-nostyle | clip | imagenet_teddy | high | 50 | 0.240 | 0.250 | +0.010 [-0.020, +0.040] | 0.527 | 1 |
