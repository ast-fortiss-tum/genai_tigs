# DP-TIG reimplementation: summary for review (2026-12-04)

Independent reimplementation of the paper's extension ("Prompt Diversity for Diffusion-Based Test Input
Generation"): DP-TIG (LLM-generated target + descriptor prompts) vs FP-TIG (fixed prompt), same SD 1.5 + GA search,
on CIFAR-10, ImageNet pizza, ImageNet teddy bear and CelebA-HQ, at the paper's **100 seeds per task**.
Code in `dptig/`, raw results in `runs/main/` (not in git), result tables in
[docs/auto_results.md](docs/auto_results.md). The full chronological log (every decision, bug fix, intermediate
result; "entry (n)") is in [docs/worklog_history.md](docs/worklog_history.md).

## 1. Bottom line

- **Effectiveness (RQ2) and efficiency (RQ3) reproduce:** DP is as effective as FP; our FP reproduces Table 2.
- **The diversity claim (RQ6) does not:** with the paper's Table-3 metric (coverage of clusters fit on all inputs)
  and a permutation test over images, **no DP arm is significantly more diverse than FP after Holm correction**
  (0/16, 0/16, 0/12). The only sizeable effect is pizza with Maryam's style LoRA (coverage 0.41 -> 0.70, raw p =
  0.014, Holm 0.11), and it disappears without the style LoRA. Prompt-only DP: differences <= 0.04, all p >= 0.34.
- **The diversity seen in the original DP runs comes from a style LoRA** that Maryam's DP scripts merge and FP does
  not use (not mentioned in the paper). Removing it removes every DP effect: diversity, the pizza slowdown, and the
  higher teddy seed validity (finding 1).
- **The fp-style control confirms it (2026-12-04):** FP's fixed prompt on dp-paper's exact weights reproduces every
  dp-paper effect (pizza diversity, pizza slowdown, teddy validity). With the style LoRA held fixed, DP prompts add
  no diversity on pizza (0.704 vs 0.707, p=0.97) and *reduce* it on teddy (0.917 -> 0.755, Holm 0.002). The diversity
  comes from the style LoRA, not from prompt diversity (section 5).
- **Seed validity (RQ1) goes against the paper on teddy** for prompt-only DP (57-60% vs FP 91%, p < 1e-6).
- **RQ4 / RQ5 (human study) only partly reproduce** from the raw MTurk answers; pizza label preservation does not
  (52-62% vs 85% in Table 2), and most raw answers are not in Maryam's repo (finding 3).

## 2. Setup

**Arms** (paired: seed n uses the same initial latent and the same class / attribute in every arm)
| Arm | Prompt | SD weights |
|---|---|---|
| `fp` | fixed per class, e.g. "A photo of 1toy_bear teddy_bear" | concept LoRA |
| `dp` (ours) | Llama-3-8B with the paper's Fig. 3 instruction: class + sampled descriptor ("A photo of a teddy bear sitting on a chair") | concept LoRA (as the paper says) |
| `dp-paper` (Maryam's code) | her per-task LLM instruction, verbatim | concept LoRA **merged with a style LoRA** (concept/style: CIFAR-10 0.7/0.3, pizza 0.5/0.5, teddy 0.01/0.3; CelebA none) |
| `dp-paper-nostyle` | same prompts as `dp-paper` (same cache) | concept LoRA only, as FP (`configs/<task>_nostyle.yaml`) |
| `fp-style` | FP's fixed prompt | exactly `dp-paper`'s weights: concept + style LoRA (`configs/<task>_fpstyle.yaml`); pizza and teddy only |

**Settings** (match the code that produced Table 2, confirmed against Maryam's scripts)
- SD 1.5, 512x512, 25 steps, TGate; guidance 3.5 for the seed image, 1.4 for mutants.
- GA: population 25, 10 best kept, max 250 iterations; perturbation = latent range / 10^4 (low) or / 10^3 (high),
  x2; fitness = raw-logit margin; step x2 on stall; latents clamped. (Paper text: x1 and softmax, finding 5.)
- Concept LoRAs and the CIFAR-10 classifier are byte-identical to Maryam's. CelebA: her LoRA, our ResNet-50
  classifier (agrees with hers on our seeds), our GA (= paper Alg. 1; her CelebA code uses the same step sizes, `celeb_sd_params.py`, but x0.75 on stall, no clamp).

**Statistics.** RQ1 / RQ2 Fisher exact; RQ3 Mann-Whitney U on iterations of searches that found a failure.
**RQ6 primary: the paper's Table-3 metric** (Maryam's `compute_diversity_*.py`; chosen as the RQ6 metric on
2026-11-24): KMeans (K = 2, 4, ..., 12, n_init 10) on the union of FP-low, FP-high, arm-low, arm-high failure-image
features (ResNet-50 V2; CLIP secondary; classifier-input view); per group D = mean over K of coverage x normalised
entropy. Test (`scripts/t3_perm.py`): T = mean over 10 KMeans seeds of D_arm - D_FP per level; the clusterings are
fixed and the FP / arm labels of that level are permuted (5,000x, same permutation for all 10 clusterings);
two-sided; Holm per arm and feature space over the task x level tests. The paper's paired t over the 6 K values is
not used (finding 2). **This test is post hoc:** chosen on 2026-12-02 after the Table-3 means had been seen.
**RQ6 secondary: Eq. 6** as written in the paper (mean pairwise cosine distance), same images, permutation test +
bootstrap CI, Holm (`scripts/div_perm.py`). It was fixed in advance (commit `7afda75`, 2026-11-27) but made primary
against the 2026-11-24 metric decision; it is now reported as secondary.

## 3. Results at 100 seeds

**RQ1 seed validity (%)** and **RQ3 iterations to first failure (low level)**; p vs FP, bold = p < 0.05.
| Task | Paper DP / FP | RQ1 ours FP / DP / dp-paper / nostyle | Paper DP / FP | RQ3 ours FP / DP / dp-paper / nostyle |
|---|---|---|---|---|
| CIFAR-10 | 84 / 87 | 90 / 81 / 86 / 83 (p >= 0.11) | 74.7 / 85.6 | 69 / 61 / 54 / 58 (p >= 0.066) |
| Pizza | 85 / 73 | 77 / 65 / 85 / 65 (p >= 0.086) | 123.3 / 83.6 | 75 / 71 / **120 (p=6e-5)** / 71 |
| Teddy | 92 / 87 | 91 / **57 (p=4e-8)** / 93 / **60 (p=4e-7)** | 40.8 / 48.5 | 46 / 32 / 36 / 36 (p >= 0.053) |
| CelebA | 93 / 94 | 98 / 98 / 97 / - | 8.8 / 18.2 | 112 / 117 / 116 / - |

**RQ2 effectiveness:** no difference anywhere (high level 100%; low level CIFAR-10 94 / 91 / 91 / 90%, pizza
94-97%, teddy 100%, CelebA 59 / 63 / 65%; all p >= 0.39), in line with the paper.

**RQ6 primary, Table-3 metric (joint clustering).** D_FP -> D_arm (mean over 10 KMeans seeds, ResNet-50), low /
high level; permutation p (Holm in brackets). Arm higher than FP in how many of the 10 KMeans seeds: see
`runs/main/analysis/t3perm_n100.json`.
| Task | Our DP | dp-paper | dp-paper-nostyle |
|---|---|---|---|
| CIFAR-10 | 0.97 -> 0.96, p=0.93 / 0.97 -> 0.95, p=0.34 | 0.97 -> 0.96, p=0.36 / 0.97 -> 0.97, p=0.63 | 0.97 -> 0.97, p=0.73 / 0.97 -> 0.97, p=0.87 |
| Pizza | 0.75 -> 0.74, p=0.88 / 0.91 -> 0.89, p=0.65 | **0.41 -> 0.70, p=0.014 (0.11)** / **0.57 -> 0.76, p=0.021 (0.15)** | = our DP |
| Teddy | 0.88 -> 0.91, p=0.54 / 0.89 -> 0.93, p=0.40 | 0.89 -> 0.83, p=0.12 / 0.90 -> 0.89, p=0.72 | 0.91 -> 0.94, p=0.43 / 0.92 -> 0.94, p=0.56 |
| CelebA | 0.90 -> 0.94, p=0.46 / 0.92 -> 0.93, p=0.70 | 0.92 -> 0.89, p=0.67 / 0.94 -> 0.94, p=0.97 | - |
| Significant after Holm (ResNet + CLIP) | 0 / 16 | 0 / 16 | 0 / 12 |

CLIP gives the same picture (pizza dp-paper low 0.57 -> 0.82, p=0.016, Holm 0.13; everything else p >= 0.055).
Pizza dp-paper is higher than FP in 10/10 KMeans seeds and the effect is large (+0.29), but coverage over 70-85
images per group is noisy, so with a test over images it does not survive correction.

**RQ6 secondary, Eq. 6.** diff = D_arm - D_FP (ResNet-50), low / high; bold = significant after Holm.
| Task | Our DP | dp-paper | dp-paper-nostyle |
|---|---|---|---|
| CIFAR-10 | +0.009 / -0.003 | +0.003 / +0.003 | +0.010 / +0.001 |
| Pizza | +0.001 / +0.003 | **+0.093** / +0.079 | +0.001 / +0.003 |
| Teddy | +0.034 / +0.023 | **+0.050** / **+0.062** | +0.026 / +0.018 |
| CelebA | +0.039 / +0.018 | -0.028 / +0.006 | - |
| Significant (ResNet + CLIP) | 0 / 16 | 4 / 16 (3 ResNet + CLIP pizza low) | 0 / 12 |

The two metrics agree that prompt-only DP is not more diverse and that the only effects are in dp-paper on ImageNet;
they disagree on teddy dp-paper (Eq. 6 higher, coverage lower).

Pizza `dp-paper-nostyle` equals our `dp` record for record (100/100): the prompts are identical (finding 1), and the
pipeline is deterministic.

## 4. Findings for the paper

1. **Style-LoRA confound (decisive).** Maryam's DP runs merge a style LoRA that FP does not use, so FP vs DP differ
   in prompt *and* weights; on teddy the concept LoRA is at 0.01, i.e. practically off. The paper (and the
   co-authors' answer of 2026-11-13) says there is no style LoRA. The `dp-paper-nostyle` arm isolates it:
   - Pizza: her prompts are word-for-word ours ("A photo of a pizza on a plate"), so the style LoRA is the *only*
     difference between her DP and ours. All her pizza effects vanish without it: RQ3 120 -> 71 it; Table-3
     coverage (ResNet low) FP 0.41 -> 0.70 (p=0.014) becomes 0.75 -> 0.74 (p=0.88); Eq. 6 +0.093 -> +0.001;
     validity 85 -> 65%.
   - Teddy: Eq. 6 +0.050 / +0.062 (Holm 0.013 / 0.0008) -> +0.026 / +0.018 (Holm 0.67 / 1); validity 93 -> 60%.
     (Coverage shows no dp-paper gain on teddy to begin with.)
   - CIFAR-10 (weak style LoRA) and CelebA (none): no effect in any arm.
2. **Table 3's statistics are fragile (the metric itself is sound).** Coverage of clusters fit on all techniques'
   inputs is a standard design and the right one for comparing coverage (clustering each arm on its own makes
   coverage 1 by construction; an earlier per-arm check in the history is therefore not used). Two problems remain:
   (a) the result depends on the KMeans seed (same images: p from 0.01 to 0.97, direction flips on CIFAR-10), so
   one seed is not enough; (b) the t-test pairs the 6 K values computed on the same images, which are not independent,
   so p is overstated. With a permutation test over images (section 3), pizza dp-paper goes from "significant for
   10/10 KMeans seeds" (paired t over K) to p=0.014 (Holm 0.11). Recommendation: average over several KMeans seeds
   and test over images (permutation / bootstrap). Note also that the metric and Eq. 6 can disagree (teddy dp-paper: Eq. 6 higher, coverage lower).
3. **RQ4 / RQ5 (Table 2, columns 6-7) only partly reproduce** from the raw MTurk answers (`scripts/mturk_reanalysis.py`,
   the paper's procedure: 2 assessors, agreement, disagreements excluded).
   - Raw answers exist only for pizza DP (75 low / 85 high images, exactly Table 2's counts) and CelebA DP + FP.
     CIFAR-10 and teddy have one extra assignment each; pizza FP has none.
   - CelebA high reproduces exactly (DP 49/89 = 55.06%, FP 50/87 = 57.47%).
   - CelebA low does not: DP preserved 5/17 (paper 7/17), FP valid 22/22 (paper 21/23).
   - Pizza DP does not: valid 97.0 / 97.3% (paper 100 / 96.47), **preserved 61.5 / 52.1% (paper 85.33 / 85.37)**.
     No obvious counting rule gives 64/75 and 70/82 (either assessor: 69/75, 74/85; both: 45/75, 42/85).
   - The MTurk study measured validity and label preservation only; it says nothing about diversity.
4. **Prompt-only DP loses teddy seeds (RQ1).** Regenerated rejected seeds (`runs/main/invalid_seeds/`) are mostly
   recognisable teddy bears; the classifier labels the descriptor's furniture (rocking chair, dining table, crate) or
   reads realistic fur as a dog breed. A classifier-validity effect, relevant to how RQ1 is argued.
5. **Algorithm 1 / Eq. 3 vs the code.** Table 2 comes from perturbation x2 and a raw-logit margin, not x1 and softmax
   as written (verified by a 2x2 grid and Maryam's scripts).
6. **The LLM adds little.** Maryam's instructions dictate the prompt ("A photo of a pizza {style_phrase}"): 3
   distinct prompts for pizza and teddy. Our LLM prompts equal the plain template for 100% (pizza), 58% (CIFAR-10)
   and 28% (teddy) of latents.
7. **Iteration-1 failures.** The first mutant generation is often already misclassified in every arm (~20-35% of
   CIFAR-10 searches, up to ~50% at the ImageNet high level), because mutants use guidance 1.4 and seeds 3.5. This
   lowers mean iterations for all arms; it should be reported or excluded.
8. **CelebA FP does not match Table 2** (low-level effectiveness 59% vs 18-25%; ~112 vs 18 iterations). Resolved
   2026-12-08: `celeb_sd_params.py` (now upstream) gives step sizes equal to ours (init/mutation 2 x range/10^k =
   0.00220 vs our 0.00218, high 0.0220 vs 0.0218; `LOW_SIZE` is overwritten by the init step after the first
   generation; bounds unused since her clamp is commented out). The difference is her stall policy: step x0.75 on
   stall (ours and the paper's Alg. 1: x2), so stalled searches freeze (fewer failures, found early).
9. Minor: `documentation/sd_ft_train_param_settings.md` gives the teddy trigger as `1teddy_toy`; the LoRA was trained
   with `1toy_bear` (all reported results use the correct one).

## 5. Status and options (for the discussion with Vincenzo)

**Where the reproduction stands.** The reproduction itself succeeded: our FP reproduces Table 2, Maryam's setup
reproduces her DP numbers (e.g. pizza 120 vs 123 iterations), and every effect in her runs is explained. But it does
**not** confirm the paper's main claim:
| Claim | Status |
|---|---|
| RQ2 / RQ3: DP as effective / efficient as FP | **holds** |
| RQ6: DP more diverse than FP | **not supported**: 0 significant with the paper's metric and a test over images; the one large effect is the style LoRA |
| RQ1: DP seeds as valid as FP | **contradicted on teddy** for prompt-only DP (57-60% vs 91%) |
| RQ4 / RQ5: human study | **partly reproducible**; pizza label preservation 52-62% vs 85%; most raw answers missing |

So the paper cannot be submitted as written (diversity is its selling point). Two realistic options:
1. **Replication / negative-result paper.** Effectiveness holds, the diversity claim does not, plus the
   methodological findings (style-LoRA confound isolated by a no-style arm; joint-coverage statistics fragile under
   the paired t over K; code vs Algorithm 1; RQ4 / RQ5 not reproducible). Strong evidence: 100 seeds, 4 tasks, a
   clean ablation, a deterministic pipeline (pizza no-style = our DP record for record).
2. **Reframing: the style LoRA as the diversity mechanism**, DP prompts as the delivery. Needs evidence that the
   prompts add anything once the style LoRA is held fixed -> the `fp-style` experiment below.

**fp-style result (2026-12-04): option 2 has no prompt contribution.** `fp-style` = FP's fixed prompt on exactly
dp-paper's weights (concept + style LoRA, same adapter weights, same latents), 100 seeds on pizza and teddy
(`configs/<task>_fpstyle.yaml`, `scripts/queue_fpstyle.sh`). Table-3 metric + permutation test (`scripts/t3_perm.py`),
Holm per comparison and feature over the 4 task x level tests; "higher" = KMeans seeds (of 10) where the second arm
is higher.

*Prompt effect with the style LoRA fixed: dp-paper vs fp-style* (`runs/main/analysis/t3perm_dppaper_vs_fpstyle_n100.json`)
| Task | Level | Feature | D fp-style | D dp-paper | higher | p | Holm |
|---|---|---|---|---|---|---|---|
| Pizza | low | ResNet | 0.704 | 0.707 | 6 | 0.97 | 1 |
| Pizza | high | ResNet | 0.733 | 0.771 | 9 | 0.63 | 1 |
| Pizza | low | CLIP | 0.836 | 0.850 | 10 | 0.73 | 1 |
| Pizza | high | CLIP | 0.843 | 0.865 | 10 | 0.59 | 1 |
| Teddy | low | ResNet | 0.917 | 0.755 | 0 | 0.0004 | **0.002** |
| Teddy | high | ResNet | 0.921 | 0.823 | 0 | 0.0014 | **0.004** |
| Teddy | low | CLIP | 0.950 | 0.850 | 0 | 0.0074 | **0.030** |
| Teddy | high | CLIP | 0.957 | 0.920 | 0 | 0.072 | 0.22 |

*Style-LoRA effect with the prompt fixed: fp-style vs fp* (`runs/main/analysis/t3perm_fpstyle_vs_fp_n100.json`)
| Task | Level | Feature | D fp | D fp-style | higher | p | Holm |
|---|---|---|---|---|---|---|---|
| Pizza | low | ResNet | 0.459 | 0.761 | 10 | 0.0096 | **0.038** |
| Pizza | high | ResNet | 0.667 | 0.774 | 10 | 0.082 | 0.096 |
| Pizza | low | CLIP | 0.584 | 0.834 | 10 | 0.011 | **0.046** |
| Pizza | high | CLIP | 0.795 | 0.821 | 10 | 0.57 | 0.57 |
| Teddy | low | ResNet | 0.851 | 0.923 | 10 | 0.048 | 0.096 |
| Teddy | high | ResNet | 0.869 | 0.936 | 10 | 0.010 | **0.038** |
| Teddy | low | CLIP | 0.914 | 0.952 | 10 | 0.22 | 0.44 |
| Teddy | high | CLIP | 0.926 | 0.964 | 10 | 0.095 | 0.29 |

*RQ1-RQ3, fp-style vs fp* ([docs/auto_results.md](docs/auto_results.md)): pizza validity 92 vs 77% (p=0.006),
iterations low 122 vs 75 (p=1e-5), high 21 vs 13 (p=3e-5); teddy validity 94 vs 91% (p=0.59), iterations 52 vs 46
(p=0.55). So the style LoRA alone reproduces dp-paper's pizza slowdown (120 it) and its teddy validity (93%).

Reading: (a) the style LoRA alone raises joint coverage (higher in 80/80 KMeans-seed comparisons, 3/8 tests
significant after Holm (corrected 2026-12-04; was misstated as 4/8)), the largest effect being pizza low (0.46 -> 0.76, the same size as the original dp-paper
"effect"); (b) once the style LoRA is held fixed, Maryam's DP prompts add nothing on pizza (they are 3 near-template
prompts, finding 6) and make teddy failures significantly *less* diverse. Note the D values of a group shift between
comparisons because the clustering is refit on each pair of arms; compare within a table only. Same caveat as before:
the permutation test is post hoc; fp-style was planned on 2026-12-02 before its results were seen.

Consequence for the options: option 2 ("DP prompts deliver the diversity") is not supported; a reframing would be
about **weight-space style adapters as a diversity mechanism for FP-TIG**, i.e. a different paper with prompts as a
non-factor. Option 1 (replication / negative result) is now backed by a complete 2x2 on pizza and teddy
(prompt {fixed, DP} x style LoRA {off, on}: fp, dp-paper-nostyle, fp-style, dp-paper).

**Still open regardless of the option**
1. Questions for Maryam: were the style LoRAs used in the DP runs on purpose? Which script / spreadsheet produced
   Table 2's validity and label-preservation columns? Can she share the missing MTurk answers (CIFAR-10, teddy, pizza
   FP)?
2. ~~CelebA FP does not match Table 2 without her `celeb_sd_params` file~~ explained 2026-12-08 (finding 8): her CelebA
   code shrinks the step on stall, against the paper's Alg. 1; our step sizes match hers.
   Check run started 2026-12-08 14:25 (not for the paper): `scripts/queue_celeba_maryamga.sh`, CelebA FP, 30 seeds,
   `configs/celebahq_maryamga.yaml` (her bounds/steps, `stall_factor: 0.75`, `clamp: false`; new GA options, defaults
   = Alg. 1), output `runs/main/celebahq_fp-maryamga`. Compare with Table 2 CelebA FP and our first 30 FP seeds.
   Result (done 2026-12-09 06:07, 15.7 h): her GA finds a low-step failure for 4/30 seeds (13%; Table 2: 18-25%) vs
   ours 17/30 (57%), Fisher p=0.0009; high step 22/30 vs 30/30 (p=0.005). Effectiveness gap explained. Iterations of
   the failures are NOT reproduced: her GA 56 (low, n=4: 1/64/66/92) and 70 (high) vs Table 2 ~18; ours 126 / 35.
   The ~18 iterations of Table 2 remain unexplained (different counting or code version?).
5. **Concept-weight control without style (started 2026-12-09 09:15, ~26 h, after the deadline's paper freeze):**
   `scripts/queue_clow.sh`, FP with the concept LoRA alone at its +S weight (teddy 0.01, then pizza 0.5),
   `configs/imagenet_{teddy,pizza}_fp_clow.yaml`, arm `fp-clow`. Completes concept weight {full, reduced} x style
   {off, on}: fp, fp-clow, fp-style-c1, fp-style. Tests the paper's claim that the diversity gain comes from weakening
   the concept adapter. Afterwards: `t3_perm.py` fp vs fp-clow and fp-clow vs fp-style, `clip_proxy.py` (add the arm).
   Result (done 2026-12-10 05:55; analyses in `runs/main/analysis/t3perm_{fpclow_vs_fp,fpstyle_vs_fpclow}_{teddy,pizza}_n100.*`,
   `clip_proxy_n100.json` arm `FP(clow)`). Coverage D, fp-clow vs FP (Holm over task x level, per feature):
   ResNet teddy +0.060 / +0.061 (Holm 0.175 / 0.084), pizza +0.354 / +0.134 (0.0008 / 0.175); CLIP teddy +0.078 /
   +0.069 (0.036 / 0.0012), pizza +0.321 / +0.057 (0.0008 / 0.33). FP+S vs fp-clow: 0/8 tests with raw p<0.4
   (diffs -0.024..+0.059). **The diversity gain is the concept weight; the style adapter adds nothing (claim holds).**
   CLIP label agreement fp-clow vs FP: teddy 66 / 50% vs 87% (Holm 0.003 / 2e-7), pizza 88 / 91% vs 96 / 88% (n.s.);
   FP+S vs fp-clow: teddy high 67 vs 50% (p=0.018, Holm 0.073), others equal. Label loss is the concept weight too;
   the style may partly restore it on teddy at the high step (n.s. after Holm).
   Seeds / iterations of failures (low / high), valid seeds only: teddy FP 91, 46/6; fp-clow 95, 41/4; c1 87, 47/7;
   FP+S 94, 52/5. Pizza FP 77, 75/13; fp-clow 85, 95/12 (seeds p=0.21, low it. MWU p=0.054); c1 74, 77/13; FP+S 92,
   122/21 (p=0.01, p<1e-4). Correction to (35)/the paper's RQ4 wording: on pizza the reduced concept weight explains
   only part of FP+S's extra seeds and slowdown; the rest needs the style adapter on top. Revise the RQ4 sentence in
   the final version / reviewer response (frozen submission unchanged).
6. **Concept-weight sweep (future work 1, started 2026-12-10 ~12:45, ~2.5-3 days):** `scripts/queue_cw.sh`, FP with
   the concept LoRA alone (no style) at 0.1 / 0.25 / 0.5 / 0.75 for teddy and 0.1 / 0.25 / 0.75 for pizza (pizza 0.5 =
   fp-clow; 1.0 = fp; teddy 0.01 = fp-clow), 100 seeds each, arms `fp-cw010` ... `fp-cw075`, configs
   `configs/imagenet_{teddy,pizza}_fp_cw*.yaml`. Goal: curve of diversity (t3_perm vs fp) against label preservation
   (clip_proxy) and seeds/iterations over the concept weight, per task. Afterwards: t3_perm each arm vs fp, clip_proxy
   with the new arms, plot.
7. **Future work, to be discussed (logged 2026-12-10, Andrea):** (a) newer diffusion models (SD 3.5 Medium /
   Flux-schnell): needs new concept LoRAs trained on the new model, pipeline changes (latent shape, no TGate/DeepCache),
   GA bounds/steps per model; Andrea wants it run, design to be fixed first. (b) Diversity as an explicit search
   objective (reward failures in uncovered feature-space regions under a label-preservation constraint). (c)
   Unconstrained LLM prompts (lee2025enhancing). (b) and (c) need more discussion before any run.
8. **Guidance switch 3.5 -> 1.4: note for Vincenzo (2026-12-10).** Continues finding 7 (section 4).
   *What.* All of Maryam's generators, including the ICST 2025 code (e.g. `maryam_src/genai_tigs_diversity/experiments/
   celebahq_experiment/celebahq_icst_generator.py`, lines 134 / 184), render the seed image with classifier-free
   guidance 3.5 and every mutant with 1.4. Guidance sets how strongly the image follows the prompt: 1 = plain
   conditional model, higher = stronger adherence (SD 1.5 default 7.5). We kept it (paper Sec. 4: "as in our previous
   work").
   *Stated reason* (App. Implementation Details, carried over from ICST): it "promotes label adherence during mutation
   and diversity in seed generation". The same paragraph says that higher guidance means closer adherence to the
   prompt, so 3.5 for seeds and 1.4 for mutants does the opposite: seeds adhere more, mutants less. It does not save
   compute either (any guidance > 1 runs both the conditional and unconditional pass). The likely real effect, and
   perhaps the motivation from her preliminary experiments: looser mutants cross the decision boundary more easily,
   so the search finds failures faster.
   *Consequence (measured today).* The switch is itself a perturbation. Rendering the unperturbed seed latent at 1.4
   flips the class for 22% (teddy FP), 9% (pizza FP), 37% (teddy DP) of the valid seeds; these are nearly all the
   iteration-1 failures (low step 20/21, 7/9, 22/23). Over all arms and tasks, 10-50% of the failures are found at
   iteration 1, i.e. without search. They inflate effectiveness (RQ3), lower iterations (RQ4), and differ by arm
   (teddy DP 37% vs FP 22%), so the appendix's "lowers the mean number of iterations of all configurations alike" is
   not exact. Failures rendered at 1.4 also show the prompt less: CLIP recovers the DP descriptor (3-way, chance 33%)
   in 58% / 48% / 54% of the seeds (teddy / pizza / CIFAR-10) but 47-53% / 33-42% / 43-45% of the failures.
   *Not the cause of the null prompt effect:* the DP seed images (3.5) are not more diverse than FP's either
   (coverage diff -0.06..+0.05, all p>=0.07, all four tasks; scratch copy of t3_perm on seeds/).
   *In the submitted paper:* only the appendix sentence on iteration-1 failures; flips and arm difference not
   quantified.
   *Questions / options for the revision.* Maryam: which preliminary experiments led to 3.5 / 1.4; was a single value
   tried? Fix options: (i) validate seeds at the mutation guidance (cheapest; removes the artifact); (ii) report
   iteration-1 failures separately; (iii) one guidance for seeds and mutants (changes search difficulty, rerun).
   The modern-DM pilot avoids it by design (guidance-distilled models, one setting for seeds and mutants).
9. **Modern-DM pilot (started 2026-12-10 12:48; Andrea: newer DMs take precedence over the sweep):**
   FLUX.1-schnell (12B, nf4) and SD 3.5 Large Turbo (8B, bf16), both 4-step guidance-distilled (one setting for seeds
   and mutants), 512 px, no concept adapter (none exists), plain fixed prompt "A photo of a teddy bear / a pizza";
   DP = our varied LLM prompts (`prompts/<task>_dp.jsonl`, `--method dp`). Teddy and pizza, 10 seeds per arm; search,
   classifier, bounds and steps unchanged. Env `dptig-modern` (torch 2.5.1, diffusers 0.32.2, bitsandbytes);
   `dptig/generator_modern.py` (text encoders on CPU, prompt embeddings cached), `configs/modern/`,
   `scripts/modern_smoke.py` (stage 0: seed validity on 100 latents, timing, contact sheets),
   `scripts/queue_modern.sh`; output `runs/modern/`. Models gated on HF (Andrea accepted the licences and logged in).
   The concept-weight sweep (item 6) was stopped after 0 seeds and resumes after the pilot (weekend).
   Speed: FLUX 18 s per 25-image iteration (~4x SD 1.5), ~20 min per teddy seed; high step needs 18-31 iterations
   (SD 1.5: 6). Andrea 2026-12-10 16:35: keep 10 seeds for both models although the pilot takes ~2 days.
   Order changed 2026-12-10 17:07 (Andrea): `scripts/queue_flux_sweep_sd35.sh` runs the rest of the FLUX pilot, then
   the concept-weight sweep (`queue_cw.sh`, item 6), then the SD 3.5 pilot (`queue_modern.sh` now takes
   `MODELS=flux|sd35`). The teddy FLUX FP run in progress was detached from the old queue and finishes on its own.
10. **For the revision, after the FLUX pilot (logged 2026-12-10, Andrea):** (a) add the concept-weight-alone
   configuration (fp-clow, item 5) to the paper: ResNet coverage vs FP (pizza low +0.35, Holm 0.0008) and FP+S vs
   fp-clow (all n.s.), seeds/iterations, CLIP proxy; (b) run CIFAR-10 fp-clow (concept 0.7, no style) so the control
   covers all tasks with a style adapter. Submitted paper (2026-12-10): LoRA framing, LLM only as prompt delivery,
   ResNet-50 only in the main text (CLIP coverage in the supplementary), p-values reported uncorrected in the main text
   and in the supplementary material (Holm-adjusted values removed everywhere, Andrea).
11. **Unattended plan 2026-12-14 .. 12-29 (approved by Andrea 2026-12-14; back on 12-29).** Branch `revision-runs`
   (results and logs pushed there, not to main). Status on 12-14: concept-weight sweep done (7 arms x 100, item 6);
   FLUX pilot done (4 x 10); SD 3.5 pilot failed on 12-13 (CUDA OOM decoding 25 latents next to the bf16
   transformer), fixed with VAE slicing (same images), relaunched 12-14 18:10, smoke test passes (97-99% valid seeds,
   8.5 s per 25-image batch, half of FLUX). Queue `scripts/queue_dec.sh` (after the SD 3.5 pilot):
   (1) CIFAR-10 fp-clow, concept 0.7, no style, 100 seeds (item 10b), `configs/cifar10_fp_clow.yaml`;
   (2) single-guidance control (item 8, option iii; Andrea: **1.4 for seeds and mutants**), `configs/g14/`, arms
   `fp-g14`, `fp-style-g14`, `fp-clow-g14`, `dp-g14` on teddy and pizza, 100 seeds each (~65 h);
   (3) modern DMs to 30 seeds per arm, only for models flagged `runs/modern/SCALEUP_<model>` after the pilot analysis
   (Andrea: my call; rule: >=80% valid seeds, <=20% noise failures, CLIP descriptor recovery clearly above chance);
   (4) backlog: CIFAR-10 concept weight 0.1 / 0.35 (`configs/cifar10_fp_cw0{10,35}.yaml`), flagged modern DMs to 50.
   Analysis alongside (CPU): sweep curve (coverage vs FP with and without iteration-1 failures, CLIP label
   preservation), FLUX / SD 3.5 FP vs DP coverage, label proxy, descriptor recovery, noise check; draft revision text
   in `paper/revision/` with additions in blue (a version was already submitted). Not without Andrea: future work
   (b)/(c) of item 7, new concept LoRAs for the modern DMs, edits to the submitted paper. Progress: dated entries below.
   - *2026-12-15.* SD 3.5 pilot done 12-14 23:10 (4 x 10). CIFAR-10 fp-clow running (67/100 at 06:47).
     **Pilot analysis** (`scripts/modern_analysis.py`, `runs/modern/analysis/modern_analysis.json`): both models pass
     the scale-up rule, so `runs/modern/SCALEUP_{flux,sd35}` were created (reasons inside): valid seeds 99.0% / 97.5%
     (smoke, 400 latents), noise failures 8.8% / 0% (CLIP 2-way; agrees with the visual labels on 39 of 40 FLUX low
     failures), DP descriptor recovery 85% / 87% of 60 (binomial p < 1e-15 vs 1/3; FP control of the same seeds 43% /
     38%). All valid seeds fail; iteration-1 failures <= 1 of 10 per arm (SD 1.5: 6-38). FP vs DP dispersion at 10 seeds:
     only FLUX pizza seed/low higher for DP (p 0.007 / 0.013); coverage needs the 30-seed runs.
     **Sweep curve** (`scripts/sweep_curve.py` -> `runs/main/analysis/sweep_curve.{md,png}`; CLIP labels from
     `clip_proxy_sweep_n100.json`, `scripts/clip_proxy.py` now includes the sweep arms): coverage up as the weight drops
     (pizza from 0.75, teddy from 0.25), CLIP label agreement down (pizza low 96 -> 69%, teddy 87 -> 61% at 0.1) and
     iteration-1 failures up (teddy high 42 -> 59% at 0.01). FP+S vs fp-clow: no difference (-0.02..+0.06, p >= 0.42).
     Iteration>=2 sensitivity (`T3_MIN_ITER=2` in `scripts/t3_perm.py`, default unchanged; 12:47): **teddy's increase
     disappears** without iteration-1 failures (all weights and FP+S vs FP: -0.07..+0.03, p >= 0.09, ResNet and CLIP);
     pizza's remains (low +0.31..+0.41, p <= 0.002). CIFAR-10 fp-clow done (100/100); t3_perm and clip_proxy running.
   - *2026-12-30 (Andrea back).* **Gap:** the six-hourly check-ins after 12-15 12:47 did not run (the session queued
     them); the queue itself finished alone (`QUEUE_DEC DONE` 12-22 23:50, every arm at target on attempt 1, all
     auto_results pushed); GPU idle 12-23..12-30; analysis below run on 12-30 at Andrea's request.
     **Modern DMs, 50 seeds** (`runs/modern/analysis/modern_analysis_n50.json`, `t3perm_{flux,sd35}_dp_vs_fp_n50*.json`;
     `scripts/t3_perm.py` gained `T3_RUNS` and `T3_EXCLUDE`, defaults unchanged): valid seeds 199/200 FLUX, 195/200
     SD 3.5; all valid seeds fail at both steps; iteration-1 failures 6/398 and 14/390; DP descriptor recovery 75% / 80%
     (FP control 37% / 36%). Coverage DP vs FP: FLUX teddy low CLIP +0.23 (p 0.004, Holm 0.015), pizza high ResNet
     +0.22 (p 0.037, Holm 0.15), other 6 n.s.; SD 3.5 never higher, pizza low ResNet -0.19 (p 0.033, Holm 0.13).
     Iteration>=2: same. FLUX FP has many noise-like failures (teddy 26/100 vs DP 6/100); without CLIP-flagged noise
     images (post hoc, `noise_exclude.txt`, 43 images) FLUX DP > FP in 6/8 (+0.11..+0.50, Holm <= 0.05), SD 3.5 n.s.
     **Single guidance 1.4** (`t3perm_g14_*`, `t3perm_fp*g14_vs_*`, `clip_proxy_dec30_n100.json`): by construction the
     search only differs in which seeds are valid (same latent, mutants at 1.4 in both): every seed valid at 3.5 but not
     at 1.4 is a low-step iteration-1 failure of the 3.5 run (all 8 arms, e.g. teddy FP 20/20), and seeds valid in both
     give identical searches (FP, FP+S, fp-clow; DP and pizza FP differ, LLM prompts / older run). Coverage vs fp-g14:
     teddy nothing (FP+S, fp-clow, DP: all p >= 0.23); pizza FP+S +0.29 low ResNet (p 0.008), fp-clow +0.32 (p 0.0002),
     FP+S vs fp-clow n.s. (p >= 0.56), DP n.s. FP-g14 vs FP and FP+S-g14 vs FP+S: no difference (p >= 0.40).
     **CIFAR-10 sweep** (weights 1, 0.7, 0.35, 0.1; `sweep_curve.{md,png}` now with CIFAR-10): no trend (ResNet
     -0.05..+0.04), iteration-1 failures up to 73% (high, 0.1).
     Draft text updated: `paper/revision/draft_sweep_modern.tex` (blue; noise exclusion flagged as post hoc).
     Draft text: `paper/revision/draft_sweep_modern.tex` (blue, not in git).
4. **Paper frozen for the 2026-12-10 deadline** (2026-12-08): TBD fallbacks in place (style adapter = "task-specific
   style adapter of the original DP-TIG implementation"; Fig. 2 note dropped; TODO(Maryam) comments in build.py) and a
   threats sentence that the earlier CelebA human-assessed runs used her x0.75 / no-clamp search. Further runs after
   the deadline.
3. Optional: does FP vs DP hold with a modern generator (SD 3.5 Medium / Flux-schnell)? ~2-4 GPU-days.

**Decision 2026-12-04 (Andrea): option 2, paper revision plan.** Storyline: (1) Maryam et al. ICST 2025 compared
generator families and diffusion emerged as the most promising (valid, label-preserving inputs), but diversity was
not studied; (2) diffusion TIGs use a fixed prompt, so we study how the two control mechanisms of a diffusion model
affect diversity: *text conditioning* (LLM descriptor prompts, DP-TIG) and *weight conditioning* (style LoRA
adapter), as a 2x2 design prompt {fixed, LLM} x adapter {off, on} (`fp`, `dp-paper-nostyle`, `fp-style`, `dp-paper`;
plus our Fig.-3 `dp`). Message: the adapter raises diversity, prompts do not (and lower it on teddy), at a cost in
search effort.
Steps (agreed): 0. write the paper first, no new computing until the first draft exists; 1. LaTeX source unzipped
to `paper/`, kept out of git (`.git/info/exclude`); new text in blue (`\new{}`), removed text in red strikethrough
(`\old{}` / `\oldblock{}`), global switch for a clean build; moved material goes to a new appendix file and is
removed (not struck) at its old place; 2. title / abstract / intro on the storyline above, diversity becomes RQ1;
3. background + approach: weight-space conditioning subsection, DP-TIG as one of two mechanisms; 4. setup: Table-3
joint cluster coverage + permutation test + Holm as the diversity metric, Eq. 6 to the appendix; 5. results
regenerated from our 100-seed runs, four variants; 6. discussion / conclusion / threats (KMeans seed, post hoc test,
teddy concept weight 0.01, CelebA without adapter, human study scope); 7. appendix: LLM prompt details, Eq. 6,
per-K coverage, MTurk details, iteration-1 failures, GA implementation details.
Human validity: option (b), automated proxy (classifier seed validity + CLIP zero-shot label agreement) plus a threat,
reusing the existing MTurk answers where they apply (pizza prompt+adapter, CelebA). After the first draft: GPU runs
CIFAR-10 `fp-style` (~14 h) and teddy with concept 1.0 / style 0.3 (~10 h). Still needed from Maryam: style-LoRA
training data / epochs / trigger.

**First draft of the revised paper (2026-12-04).** In `paper/` (not in git). Built from the original zip by
`paper/preview/build.py` (paragraph-level operations, change markup applied mechanically); tables generated from
`runs/main` by `scripts/paper_tables.py paper`. Previews: `paper/preview/paper_tracked_changes.pdf` (43 pp.) and
`paper_clean.pdf` (31 pp., `\showchangesfalse`), compiled with `article` + stubs because `elsarticle.cls` and
`algorithm2e` are not installed here (Overleaf has both; the algorithm is a placeholder in the previews).
Open items marked in magenta in the PDF: `\tbd{}` (style-LoRA training data, whether Fig. 2 examples used the
adapter, automated validity proxy) and `\pend` (CIFAR-10 FP+S, CLIP zero-shot proxy, teddy concept-1.0 run).
Human-study reuse: FP values from the ICST'25 paper (Table III); pizza DP+S and CelebA FP/DP recomputed from the raw
MTurk answers. Note: the FP human numbers in the extension's old Table 2 do NOT match ICST'25 (e.g. CIFAR-10 FP
low valid 84.62 vs 60.26, teddy preserved 89.66 vs 49.37); source unknown, question for Maryam.

**CLIP zero-shot proxy of label preservation (2026-12-04).** `scripts/clip_proxy.py` (CPU, E-cores, 22 min): CLIP
ViT-L/14 (not the B/32 diversity space) on the classifier-input view of each seed and failure image; agree = top-1 of
10 / 1,000 class names (7 templates) is the expected class, CelebA = attribute-present prompt beats absent. Fisher vs FP,
Holm per contrast over task x level. Output `runs/main/analysis/clip_proxy_n100.json`, per-image cache in
`analysis/clip_proxy/`; paper table `tab_proxy.tex` from `paper_tables.py`. Results: seeds 87-100% everywhere; DP vs
FP never significant (raw p >= 0.07); FP+S vs FP lower on teddy (low 69.1 vs 86.8%, Holm 0.014; high 67.0 vs 86.8%,
Holm 0.007), pizza n.s.; DP+S vs FP pizza low 86.6 vs 95.8% (raw 0.053). Against the (unpaired, earlier-run) human
numbers the proxy is lenient: CIFAR-10 FP 78-86% vs 62-69% human, teddy FP 87% vs 49-56%, pizza DP+S 87-88% vs 52-62%;
close only for pizza FP and CelebA high. Reported as a label-preservation proxy only (not validity), with that caveat.
Pizza `dp` (DP-F3) produced the same prompt as `dp-paper-nostyle` for all 100 seeds, so the two pizza runs coincide.
CIFAR-10 FP+S is skipped until its run completes; re-running the script then scores only the new run.

**Draft queue done (2026-12-05): CIFAR-10 FP+S and teddy FP+S with concept weight 1.0 (`fp-style-c1`), 100 seeds each.**
Table-3 metric + permutation test (`t3perm_fpstyle_vs_fp_cifar10_n100.json`, `t3perm_dppaper_vs_fpstyle_cifar10_n100.json`,
`t3perm_fpstylec1_vs_fp_teddy_n100.json`), merged into the paper tables by `paper_tables.py`; Holm per contrast and
feature now over all task x level tests (FP+S vs FP: 6 tests per feature instead of 4).
- CIFAR-10 FP+S vs FP: no diversity effect (ResNet -0.01 / -0.02, CLIP +0.01 / +0.03, raw p >= 0.12; coverage at
  ceiling, ~0.97). Seeds 95 vs 90, effectiveness and iterations n.s.; CLIP proxy 75.6 / 82.1 vs 85.9 / 77.8%, n.s.
  DP+S vs FP+S on CIFAR-10: n.s. everywhere.
- **With CIFAR-10 in the Holm family, FP+S vs FP is no longer significant in any test** (was 3/8): pizza low ResNet
  raw 0.0096 / Holm 0.058, CLIP raw 0.011 / Holm 0.068, teddy high ResNet Holm 0.058. Raw p < 0.05 in 4 of 12 tests,
  all on pizza and teddy.
- **Teddy with the concept adapter kept at 1.0 (style 0.3): diversity goes DOWN vs FP** (low: ResNet 0.94 -> 0.82,
  raw 0.0074 / Holm 0.015; CLIP 0.96 -> 0.88, Holm 0.031; high n.s., -0.03 / -0.02). Label agreement (CLIP proxy)
  87.4 / 82.8% vs 86.8%, n.s.; seeds 87 vs 91, iterations n.s. So the teddy FP+S diversity gain (and its label loss)
  came from removing the concept adapter (weight 0.01), not from adding the style adapter. Pizza also lowers the
  concept weight (0.5) and is not disentangled; CIFAR-10 (0.7) shows no gain.
- Implication: the draft's headline ("the style adapter, not the prompt, increases diversity") no longer holds as
  written. Paper tables in `paper/` are regenerated; the paper TEXT and `paper_revised_overleaf.zip` are not yet
  updated, pending Andrea's decision on the reframing.

**Decision 2026-12-07 (Andrea): reframe the paper and run the pizza control.** Framing: neither mechanism reliably
increases diversity; LLM prompts have no effect; the only gains appear where the +S weights weaken the concept adapter
(pizza 0.5, teddy 0.01), not on CIFAR-10 (0.7); with the concept adapter at full weight the style adapter reduced
teddy diversity; weakening the concept adapter costs label preservation, so diversity and label preservation pull in
opposite directions. Paper rewritten accordingly (title "Do Prompts and Adapters Diversify Diffusion-Based Test Input
Generation for Deep Learning Classifiers?", abstract, intro, design table with control FP+S_c1, RQ1/RQ2/RQ4/RQ6 text,
threats, discussion section "Diversity Trades Off Against Label Preservation", conclusion, related work); tables gain
an FP+S_c1 column (pizza pending). Also fixed two first-draft build errors: an original paragraph claiming DP-TIG
yields more valid seeds was kept instead of struck, and removed summary boxes left empty frames in the clean build.
Pizza control running: `scripts/queue_pizza_c1.sh`, `configs/imagenet_pizza_fpstyle_c1.yaml` (weights 1.0/0.5),
started 2026-12-07 15:00 (~26 h). Afterwards: `t3_perm.py 100 runs/main/analysis/t3perm_fpstylec1_vs_fp_pizza_n100.json
fp fp-style-c1 imagenet_pizza`, `clip_proxy.py 100`, `paper_tables.py paper`, then replace the pizza \pend text.

**Pizza control done (2026-12-08, run took 12.8 h).** Pizza FP+S_c1 (concept 1.0, style 0.5) vs FP, 100 seeds:
coverage low +0.07 ResNet (Holm 0.34) / +0.23 CLIP (Holm 0.044), high -0.20 ResNet (Holm 0.028) / -0.08 CLIP (Holm 0.24)
(Holm over teddy+pizza x low/high; teddy c1 low becomes Holm 0.028 / 0.046). Seeds 74 vs 77 (p=0.74), effectiveness and
iterations = FP (81/13 vs 86/13), so the extra valid seeds (92%) and the ~50% slowdown of pizza FP+S come from the
reduced concept weight. CLIP proxy: c1 87.5/94.6% vs FP 95.8/88.3% (n.s.). Reading: separated from the concept weight,
the style adapter has no consistent diversity effect (teddy: lower; pizza: higher at low step in CLIP, lower at high
step in ResNet). Paper updated (abstract, intro, RQ1/RQ2/RQ4/RQ6, threats, discussion, conclusion); no \pend left.
`clip_proxy.py` now maps FP+S_c1 for both ImageNet tasks.

## 6. How to check

| What | Where |
|---|---|
| Result tables (all arms, RQ1-RQ3, RQ6 with CIs and Holm) | [docs/auto_results.md](docs/auto_results.md), generated by `scripts/auto_summary.py` |
| RQ6 primary (Table-3 metric + permutation test) | `scripts/t3_perm.py 100 <out> [ref] [arms] [tasks]`; output `runs/main/analysis/t3perm_n100.json` (~35 CPU-min) |
| RQ6 secondary (Eq. 6, fixed in advance) | `scripts/div_perm.py`; outputs `runs/main/analysis/<task>_divperm_n100.json` |
| Per-arm vs joint Table-3 clustering | `scripts/t3_separate.py`; `python -m dptig.analyze --table3` |
| MTurk reanalysis | `python scripts/mturk_reanalysis.py` (reads Maryam's `evaluation_results/mturk-evaluation/`) |
| No-style configs | `configs/<task>_nostyle.yaml` (only the two style-LoRA lines removed) |
| fp-style configs / comparisons | `configs/imagenet_{pizza,teddy}_fpstyle.yaml` (run with `--method fp`); `runs/main/analysis/t3perm_{dppaper_vs_fpstyle,fpstyle_vs_fp}_n100.json` |
| Per-seed records (prompt, validity, iterations, files) | `runs/main/<task>_<arm>/records.jsonl` |
| Maryam's code | https://github.com/deeptestai/genai_tigs_diversity (local clone `~/repos/maryam_src/`) |

Operate: conda env `dptig`; tests `python -m unittest discover -s tests`. One run:
`python -m dptig.run --config configs/<task>.yaml --method {fp,dp,dp-paper} --out runs/main/<task>_<arm> --num-seeds N`
(resumes from `records.jsonl`). Long runs pinned to E-cores (`taskset -c 16-31`): the i9-13900KF crashes on P-cores.
