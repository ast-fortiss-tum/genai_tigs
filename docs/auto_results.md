# Auto-generated results (2026-11-30 16:36)

Written by `scripts/auto_summary.py` from `runs/main` (machine snapshot; interpretation is in WORKLOG.md).

## Queue status (last lines of runs/main/status.log)
```
2026-11-30 04:45:01 cifar10 dp-paper-nostyle -> 100 seeds, attempt 1 (have 50)
2026-11-30 09:35:03 cifar10 dp-paper-nostyle exit 0 (have 100/100)
2026-11-30 09:36:21 analysis cifar10 fp vs dp-paper-nostyle written
2026-11-30 09:38:52 t3_separate cifar10 n100 written
2026-11-30 09:39:38 div_perm cifar10 n100 written
2026-11-30 09:39:38 imagenet_pizza dp-paper-nostyle -> 100 seeds, attempt 1 (have 50)
2026-11-30 14:39:39 imagenet_pizza dp-paper-nostyle exit 0 (have 100/100)
2026-11-30 14:40:52 analysis imagenet_pizza fp vs dp-paper-nostyle written
2026-11-30 14:43:48 t3_separate imagenet_pizza n100 written
2026-11-30 14:44:32 div_perm imagenet_pizza n100 written
2026-11-30 14:44:32 imagenet_teddy dp-paper-nostyle -> 100 seeds, attempt 1 (have 50)
2026-11-30 16:33:05 imagenet_teddy dp-paper-nostyle exit 0 (have 100/100)
2026-11-30 16:34:22 analysis imagenet_teddy fp vs dp-paper-nostyle written
2026-11-30 16:35:51 t3_separate imagenet_teddy n100 written
2026-11-30 16:36:38 div_perm imagenet_teddy n100 written
```

## Seeds per arm

| Task | fp | dp | dp-paper | dp-paper-nostyle |
|---|---|---|---|---|
| cifar10 | 100 | 100 | 100 | 100 |
| imagenet_pizza | 100 | 100 | 100 | 100 |
| imagenet_teddy | 100 | 100 | 100 | 100 |
| celebahq | 50 | 50 | 50 | 0 |

## RQ1-RQ3 (paired: first n seeds common to FP and arm)

validity = seed_ok %, Fisher p; eff = % of valid seeds with a failure (low level), Fisher p; iters = mean iterations to first failure (low / high), Mann-Whitney p.

| Task | Arm | n | validity FP / arm (p) | eff low FP / arm (p) | iters low FP / arm (p) | iters high FP / arm (p) |
|---|---|---|---|---|---|---|
| cifar10 | dp | 100 | 90 / 81 (0.11) | 94 / 91 (0.55) | 69 / 61 (0.38) | 14 / 11 (0.47) |
| cifar10 | dp-paper | 100 | 90 / 86 (0.51) | 94 / 91 (0.4) | 69 / 54 (0.066) | 14 / 10 (0.18) |
| cifar10 | dp-paper-nostyle | 100 | 90 / 83 (0.21) | 94 / 90 (0.39) | 69 / 58 (0.27) | 14 / 12 (0.4) |
| imagenet_pizza | dp | 100 | 77 / 65 (0.086) | 94 / 97 (0.45) | 75 / 71 (0.75) | 13 / 11 (0.55) |
| imagenet_pizza | dp-paper | 100 | 77 / 85 (0.21) | 94 / 96 (0.48) | 75 / 120 (5.9e-05) | 13 / 19 (0.0014) |
| imagenet_pizza | dp-paper-nostyle | 100 | 77 / 65 (0.086) | 94 / 97 (0.45) | 75 / 71 (0.75) | 13 / 11 (0.55) |
| imagenet_teddy | dp | 100 | 91 / 57 (4.3e-08) | 100 / 100 (1) | 46 / 32 (0.053) | 6 / 4 (0.15) |
| imagenet_teddy | dp-paper | 100 | 91 / 93 (0.8) | 100 / 100 (1) | 46 / 36 (0.097) | 6 / 5 (0.095) |
| imagenet_teddy | dp-paper-nostyle | 100 | 91 / 60 (4e-07) | 100 / 100 (1) | 46 / 36 (0.092) | 6 / 4 (0.21) |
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
| dp-paper-nostyle | resnet50 | cifar10 | low | 100 | 0.537 | 0.547 | +0.010 [-0.016, +0.038] | 0.446 | 1 |
| dp-paper-nostyle | resnet50 | cifar10 | high | 100 | 0.542 | 0.543 | +0.001 [-0.027, +0.028] | 0.949 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_pizza | low | 100 | 0.363 | 0.364 | +0.001 [-0.045, +0.045] | 0.968 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_pizza | high | 100 | 0.411 | 0.414 | +0.003 [-0.050, +0.059] | 0.906 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_teddy | low | 100 | 0.543 | 0.569 | +0.026 [-0.003, +0.059] | 0.111 | 0.668 |
| dp-paper-nostyle | resnet50 | imagenet_teddy | high | 100 | 0.559 | 0.577 | +0.018 [-0.012, +0.050] | 0.272 | 1 |
| dp-paper-nostyle | clip | cifar10 | low | 100 | 0.221 | 0.217 | -0.004 [-0.022, +0.015] | 0.677 | 1 |
| dp-paper-nostyle | clip | cifar10 | high | 100 | 0.221 | 0.223 | +0.002 [-0.017, +0.022] | 0.807 | 1 |
| dp-paper-nostyle | clip | imagenet_pizza | low | 100 | 0.147 | 0.146 | -0.001 [-0.017, +0.014] | 0.877 | 1 |
| dp-paper-nostyle | clip | imagenet_pizza | high | 100 | 0.172 | 0.164 | -0.008 [-0.032, +0.018] | 0.519 | 1 |
| dp-paper-nostyle | clip | imagenet_teddy | low | 100 | 0.230 | 0.250 | +0.020 [-0.003, +0.041] | 0.112 | 0.67 |
| dp-paper-nostyle | clip | imagenet_teddy | high | 100 | 0.234 | 0.250 | +0.016 [-0.004, +0.037] | 0.156 | 0.778 |
