# Auto-generated results (2026-12-18 18:30)

Written by `scripts/auto_summary.py` from `runs/main` (machine snapshot; interpretation is in WORKLOG.md).

## Queue status (last lines of runs/main/status.log)
```
2026-12-16 05:48:40 pizza fp-g14 pushed
2026-12-16 05:48:40 imagenet_teddy fp-style-g14 -> 100 seeds, attempt 1 (have 0)
2026-12-16 15:42:54 imagenet_teddy fp-style-g14 exit 0 (have 100/100)
2026-12-16 15:43:02 teddy fp-style-g14 pushed
2026-12-16 15:43:02 imagenet_pizza fp-style-g14 -> 100 seeds, attempt 1 (have 0)
2026-12-17 17:50:04 imagenet_pizza fp-style-g14 exit 0 (have 100/100)
2026-12-17 17:50:08 pizza fp-style-g14 pushed
2026-12-17 17:50:08 imagenet_teddy fp-clow-g14 -> 100 seeds, attempt 1 (have 0)
2026-12-18 00:15:08 imagenet_teddy fp-clow-g14 exit 0 (have 100/100)
2026-12-18 00:15:11 teddy fp-clow-g14 pushed
2026-12-18 00:15:11 imagenet_pizza fp-clow-g14 -> 100 seeds, attempt 1 (have 0)
2026-12-18 14:48:31 imagenet_pizza fp-clow-g14 exit 0 (have 100/100)
2026-12-18 14:48:34 pizza fp-clow-g14 pushed
2026-12-18 14:48:34 imagenet_teddy dp-g14 -> 100 seeds, attempt 1 (have 0)
2026-12-18 18:30:45 imagenet_teddy dp-g14 exit 0 (have 100/100)
```

## Seeds per arm

| Task | fp | dp | dp-paper | dp-paper-nostyle | fp-style | fp-style-c1 |
|---|---|---|---|---|---|---|
| cifar10 | 100 | 100 | 100 | 100 | 100 | 0 |
| imagenet_pizza | 100 | 100 | 100 | 100 | 100 | 100 |
| imagenet_teddy | 100 | 100 | 100 | 100 | 100 | 100 |
| celebahq | 100 | 100 | 100 | 0 | 0 | 0 |

## RQ1-RQ3 (paired: first n seeds common to FP and arm)

validity = seed_ok %, Fisher p; eff = % of valid seeds with a failure (low level), Fisher p; iters = mean iterations to first failure (low / high), Mann-Whitney p.

| Task | Arm | n | validity FP / arm (p) | eff low FP / arm (p) | iters low FP / arm (p) | iters high FP / arm (p) |
|---|---|---|---|---|---|---|
| cifar10 | dp | 100 | 90 / 81 (0.11) | 94 / 91 (0.55) | 69 / 61 (0.38) | 14 / 11 (0.47) |
| cifar10 | dp-paper | 100 | 90 / 86 (0.51) | 94 / 91 (0.4) | 69 / 54 (0.066) | 14 / 10 (0.18) |
| cifar10 | dp-paper-nostyle | 100 | 90 / 83 (0.21) | 94 / 90 (0.39) | 69 / 58 (0.27) | 14 / 12 (0.4) |
| cifar10 | fp-style | 100 | 90 / 95 (0.28) | 94 / 91 (0.41) | 69 / 66 (0.81) | 14 / 14 (0.88) |
| imagenet_pizza | dp | 100 | 77 / 65 (0.086) | 94 / 97 (0.45) | 75 / 71 (0.75) | 13 / 11 (0.55) |
| imagenet_pizza | dp-paper | 100 | 77 / 85 (0.21) | 94 / 96 (0.48) | 75 / 120 (5.9e-05) | 13 / 19 (0.0014) |
| imagenet_pizza | dp-paper-nostyle | 100 | 77 / 65 (0.086) | 94 / 97 (0.45) | 75 / 71 (0.75) | 13 / 11 (0.55) |
| imagenet_pizza | fp-style | 100 | 77 / 92 (0.0056) | 94 / 91 (0.77) | 75 / 122 (1.3e-05) | 13 / 21 (2.5e-05) |
| imagenet_pizza | fp-style-c1 | 100 | 77 / 74 (0.74) | 94 / 97 (0.44) | 75 / 77 (0.5) | 13 / 13 (0.54) |
| imagenet_teddy | dp | 100 | 91 / 57 (4.3e-08) | 100 / 100 (1) | 46 / 32 (0.053) | 6 / 4 (0.15) |
| imagenet_teddy | dp-paper | 100 | 91 / 93 (0.8) | 100 / 100 (1) | 46 / 36 (0.097) | 6 / 5 (0.095) |
| imagenet_teddy | dp-paper-nostyle | 100 | 91 / 60 (4e-07) | 100 / 100 (1) | 46 / 36 (0.092) | 6 / 4 (0.21) |
| imagenet_teddy | fp-style | 100 | 91 / 94 (0.59) | 100 / 100 (1) | 46 / 52 (0.55) | 6 / 5 (0.63) |
| imagenet_teddy | fp-style-c1 | 100 | 91 / 87 (0.5) | 100 / 100 (1) | 46 / 47 (0.61) | 6 / 7 (0.053) |
| celebahq | dp | 100 | 98 / 98 (1) | 59 / 63 (0.66) | 112 / 117 (0.79) | 30 / 29 (0.83) |
| celebahq | dp-paper | 100 | 98 / 97 (1) | 59 / 65 (0.46) | 112 / 116 (0.83) | 30 / 27 (0.54) |

## RQ6 primary: Table-3 metric (joint cluster coverage), permutation test (scripts/t3_perm.py)

D = mean over 10 KMeans seeds of coverage x normalised entropy; diff = D_arm - D_FP; permutation p over image labels; Holm per arm and feature. Post hoc (WORKLOG section 2).

| Arm | Feature | Task | Level | D FP | D arm | diff | arm higher (of 10 seeds) | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| dp | resnet50 | cifar10 | low | 0.966 | 0.964 | -0.002 | 3 | 0.927 | 1 |
| dp | resnet50 | cifar10 | high | 0.967 | 0.952 | -0.015 | 0 | 0.344 | 1 |
| dp | clip | cifar10 | low | 0.963 | 0.977 | +0.014 | 10 | 0.464 | 1 |
| dp | clip | cifar10 | high | 0.968 | 0.972 | +0.003 | 8 | 0.819 | 1 |
| dp-paper | resnet50 | cifar10 | low | 0.972 | 0.961 | -0.011 | 3 | 0.363 | 1 |
| dp-paper | resnet50 | cifar10 | high | 0.973 | 0.969 | -0.004 | 5 | 0.634 | 1 |
| dp-paper | clip | cifar10 | low | 0.954 | 0.970 | +0.016 | 10 | 0.345 | 1 |
| dp-paper | clip | cifar10 | high | 0.949 | 0.981 | +0.032 | 10 | 0.0548 | 0.384 |
| dp-paper-nostyle | resnet50 | cifar10 | low | 0.970 | 0.975 | +0.005 | 10 | 0.73 | 1 |
| dp-paper-nostyle | resnet50 | cifar10 | high | 0.969 | 0.967 | -0.002 | 4 | 0.875 | 1 |
| dp-paper-nostyle | clip | cifar10 | low | 0.965 | 0.976 | +0.011 | 10 | 0.54 | 1 |
| dp-paper-nostyle | clip | cifar10 | high | 0.969 | 0.974 | +0.005 | 9 | 0.746 | 1 |
| dp | resnet50 | imagenet_pizza | low | 0.749 | 0.742 | -0.007 | 4 | 0.883 | 1 |
| dp | resnet50 | imagenet_pizza | high | 0.913 | 0.895 | -0.018 | 1 | 0.653 | 1 |
| dp | clip | imagenet_pizza | low | 0.798 | 0.783 | -0.015 | 0 | 0.515 | 1 |
| dp | clip | imagenet_pizza | high | 0.950 | 0.928 | -0.023 | 0 | 0.37 | 1 |
| dp-paper | resnet50 | imagenet_pizza | low | 0.408 | 0.702 | +0.294 | 10 | 0.014 | 0.112 |
| dp-paper | resnet50 | imagenet_pizza | high | 0.570 | 0.758 | +0.188 | 10 | 0.0208 | 0.146 |
| dp-paper | clip | imagenet_pizza | low | 0.572 | 0.822 | +0.250 | 10 | 0.016 | 0.128 |
| dp-paper | clip | imagenet_pizza | high | 0.777 | 0.831 | +0.053 | 10 | 0.255 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_pizza | low | 0.749 | 0.742 | -0.007 | 4 | 0.876 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_pizza | high | 0.913 | 0.895 | -0.018 | 1 | 0.664 | 1 |
| dp-paper-nostyle | clip | imagenet_pizza | low | 0.798 | 0.783 | -0.015 | 0 | 0.511 | 1 |
| dp-paper-nostyle | clip | imagenet_pizza | high | 0.950 | 0.928 | -0.023 | 0 | 0.361 | 1 |
| dp | resnet50 | imagenet_teddy | low | 0.882 | 0.911 | +0.029 | 9 | 0.536 | 1 |
| dp | resnet50 | imagenet_teddy | high | 0.893 | 0.932 | +0.039 | 9 | 0.397 | 1 |
| dp | clip | imagenet_teddy | low | 0.895 | 0.922 | +0.027 | 10 | 0.489 | 1 |
| dp | clip | imagenet_teddy | high | 0.920 | 0.912 | -0.008 | 4 | 0.766 | 1 |
| dp-paper | resnet50 | imagenet_teddy | low | 0.892 | 0.833 | -0.059 | 1 | 0.117 | 0.701 |
| dp-paper | resnet50 | imagenet_teddy | high | 0.901 | 0.890 | -0.011 | 4 | 0.718 | 1 |
| dp-paper | clip | imagenet_teddy | low | 0.889 | 0.847 | -0.042 | 0 | 0.284 | 1 |
| dp-paper | clip | imagenet_teddy | high | 0.906 | 0.899 | -0.006 | 3 | 0.811 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_teddy | low | 0.911 | 0.942 | +0.031 | 9 | 0.428 | 1 |
| dp-paper-nostyle | resnet50 | imagenet_teddy | high | 0.919 | 0.941 | +0.022 | 9 | 0.564 | 1 |
| dp-paper-nostyle | clip | imagenet_teddy | low | 0.892 | 0.927 | +0.034 | 10 | 0.334 | 1 |
| dp-paper-nostyle | clip | imagenet_teddy | high | 0.927 | 0.929 | +0.001 | 4 | 0.97 | 1 |
| dp | resnet50 | celebahq | low | 0.899 | 0.937 | +0.038 | 10 | 0.461 | 1 |
| dp | resnet50 | celebahq | high | 0.920 | 0.930 | +0.010 | 8 | 0.705 | 1 |
| dp | clip | celebahq | low | 0.967 | 0.950 | -0.017 | 0 | 0.374 | 1 |
| dp | clip | celebahq | high | 0.972 | 0.966 | -0.006 | 0 | 0.558 | 1 |
| dp-paper | resnet50 | celebahq | low | 0.917 | 0.894 | -0.023 | 0 | 0.667 | 1 |
| dp-paper | resnet50 | celebahq | high | 0.936 | 0.937 | +0.001 | 5 | 0.968 | 1 |
| dp-paper | clip | celebahq | low | 0.962 | 0.946 | -0.017 | 1 | 0.454 | 1 |
| dp-paper | clip | celebahq | high | 0.965 | 0.957 | -0.008 | 0 | 0.541 | 1 |

## RQ6 secondary: Eq. 6 (fixed in advance 2026-11-27, scripts/div_perm.py)

Eq. 6 on the classifier input, failure images; diff = D_arm - D_FP; permutation p (10k), 95% bootstrap CI, Holm per arm and feature space over the task x level tests listed. ResNet-50 first, CLIP second.

| Arm | Feature | Task | Level | n seeds | D FP | D arm | diff [95% CI] | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| dp | resnet50 | cifar10 | low | 100 | 0.537 | 0.546 | +0.009 [-0.017, +0.037] | 0.485 | 1 |
| dp | resnet50 | cifar10 | high | 100 | 0.542 | 0.540 | -0.003 [-0.030, +0.025] | 0.848 | 1 |
| dp | resnet50 | imagenet_pizza | low | 100 | 0.363 | 0.364 | +0.001 [-0.045, +0.045] | 0.968 | 1 |
| dp | resnet50 | imagenet_pizza | high | 100 | 0.411 | 0.414 | +0.003 [-0.050, +0.059] | 0.906 | 1 |
| dp | resnet50 | imagenet_teddy | low | 100 | 0.543 | 0.577 | +0.034 [+0.002, +0.066] | 0.05 | 0.4 |
| dp | resnet50 | imagenet_teddy | high | 100 | 0.559 | 0.582 | +0.023 [-0.010, +0.054] | 0.144 | 1 |
| dp | resnet50 | celebahq | low | 100 | 0.614 | 0.652 | +0.039 [-0.055, +0.131] | 0.426 | 1 |
| dp | resnet50 | celebahq | high | 100 | 0.616 | 0.634 | +0.018 [-0.043, +0.074] | 0.555 | 1 |
| dp | clip | cifar10 | low | 100 | 0.221 | 0.222 | +0.001 [-0.019, +0.019] | 0.953 | 1 |
| dp | clip | cifar10 | high | 100 | 0.221 | 0.228 | +0.007 [-0.012, +0.027] | 0.473 | 1 |
| dp | clip | imagenet_pizza | low | 100 | 0.147 | 0.146 | -0.001 [-0.017, +0.014] | 0.877 | 1 |
| dp | clip | imagenet_pizza | high | 100 | 0.172 | 0.164 | -0.008 [-0.032, +0.018] | 0.519 | 1 |
| dp | clip | imagenet_teddy | low | 100 | 0.230 | 0.239 | +0.009 [-0.015, +0.031] | 0.495 | 1 |
| dp | clip | imagenet_teddy | high | 100 | 0.234 | 0.247 | +0.013 [-0.009, +0.035] | 0.244 | 1 |
| dp | clip | celebahq | low | 100 | 0.384 | 0.374 | -0.010 [-0.035, +0.016] | 0.391 | 1 |
| dp | clip | celebahq | high | 100 | 0.381 | 0.385 | +0.004 [-0.014, +0.024] | 0.653 | 1 |
| dp-paper | resnet50 | cifar10 | low | 100 | 0.537 | 0.540 | +0.003 [-0.022, +0.028] | 0.819 | 1 |
| dp-paper | resnet50 | cifar10 | high | 100 | 0.542 | 0.546 | +0.003 [-0.025, +0.032] | 0.805 | 1 |
| dp-paper | resnet50 | imagenet_pizza | low | 100 | 0.363 | 0.457 | +0.093 [+0.033, +0.156] | 0.0063 | 0.0378 ** |
| dp-paper | resnet50 | imagenet_pizza | high | 100 | 0.411 | 0.490 | +0.079 [+0.015, +0.144] | 0.0243 | 0.121 |
| dp-paper | resnet50 | imagenet_teddy | low | 100 | 0.543 | 0.593 | +0.050 [+0.019, +0.082] | 0.0018 | 0.0126 ** |
| dp-paper | resnet50 | imagenet_teddy | high | 100 | 0.559 | 0.621 | +0.062 [+0.031, +0.096] | 0.0001 | 0.0008 ** |
| dp-paper | resnet50 | celebahq | low | 100 | 0.614 | 0.586 | -0.028 [-0.134, +0.071] | 0.602 | 1 |
| dp-paper | resnet50 | celebahq | high | 100 | 0.616 | 0.622 | +0.006 [-0.058, +0.072] | 0.856 | 1 |
| dp-paper | clip | cifar10 | low | 100 | 0.221 | 0.230 | +0.008 [-0.011, +0.026] | 0.396 | 1 |
| dp-paper | clip | cifar10 | high | 100 | 0.221 | 0.229 | +0.009 [-0.008, +0.026] | 0.299 | 1 |
| dp-paper | clip | imagenet_pizza | low | 100 | 0.147 | 0.208 | +0.061 [+0.033, +0.089] | 0.0001 | 0.0008 ** |
| dp-paper | clip | imagenet_pizza | high | 100 | 0.172 | 0.217 | +0.045 [+0.013, +0.077] | 0.0083 | 0.0581 |
| dp-paper | clip | imagenet_teddy | low | 100 | 0.230 | 0.241 | +0.011 [-0.013, +0.036] | 0.372 | 1 |
| dp-paper | clip | imagenet_teddy | high | 100 | 0.234 | 0.258 | +0.024 [+0.002, +0.046] | 0.0449 | 0.269 |
| dp-paper | clip | celebahq | low | 100 | 0.384 | 0.371 | -0.013 [-0.039, +0.012] | 0.307 | 1 |
| dp-paper | clip | celebahq | high | 100 | 0.381 | 0.371 | -0.010 [-0.029, +0.009] | 0.332 | 1 |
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
