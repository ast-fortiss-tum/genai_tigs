# DP-TIG reimplementation: summary for review (2026-12-02)

Independent reimplementation of the paper's extension ("Prompt Diversity for Diffusion-Based Test Input
Generation"): DP-TIG (LLM-generated target + descriptor prompts) vs FP-TIG (fixed prompt), same SD 1.5 + GA search,
on CIFAR-10, ImageNet pizza, ImageNet teddy bear and CelebA-HQ, at the paper's **100 seeds per task**.
Code in `dptig/`, raw results in `runs/main/` (not in git), result tables in
[docs/auto_results.md](docs/auto_results.md). The full chronological log (every decision, bug fix, intermediate
result; "entry (n)") is in [docs/worklog_history.md](docs/worklog_history.md).

## 1. Bottom line

- **Effectiveness (RQ2) and efficiency (RQ3) reproduce:** DP is as effective as FP; our FP reproduces Table 2.
- **The diversity claim (RQ6) does not:** no prompt-only DP variant (ours or Maryam's prompts) is more diverse than
  FP under a pre-registered Eq. 6 test (0/16 and 0/12 significant). With the paper's own Table-3 metric (coverage of
  clusters of all inputs) the only strong gain is pizza with the style LoRA; prompt-only DP shows at most a weak,
  mostly non-significant tendency on teddy (and CIFAR-10 CLIP).
- **The diversity seen in the original DP runs comes from a style LoRA** that Maryam's DP scripts merge and FP does
  not use (not mentioned in the paper). Removing it removes every DP effect: diversity, the pizza slowdown, and the
  higher teddy seed validity (finding 1).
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

**Settings** (match the code that produced Table 2, confirmed against Maryam's scripts)
- SD 1.5, 512x512, 25 steps, TGate; guidance 3.5 for the seed image, 1.4 for mutants.
- GA: population 25, 10 best kept, max 250 iterations; perturbation = latent range / 10^4 (low) or / 10^3 (high),
  x2; fitness = raw-logit margin; step x2 on stall; latents clamped. (Paper text: x1 and softmax, finding 5.)
- Concept LoRAs and the CIFAR-10 classifier are byte-identical to Maryam's. CelebA: her LoRA, our ResNet-50
  classifier (agrees with hers on our seeds), our GA (hers needs a `celeb_sd_params` file not in her repo).

**Statistics.** RQ1 / RQ2 Fisher exact; RQ3 Mann-Whitney U on iterations of searches that found a failure.
**RQ6 (pre-registered, committed in `7afda75` before any result it produced was read):** Eq. 6 (mean pairwise cosine
distance) on ResNet-50 features of the classifier input, failure images of valid seeds, per level, each arm vs FP;
two-sided permutation test (10k) + 95% bootstrap CI over images; Holm per arm over all task x level tests. CLIP is
secondary. `scripts/div_perm.py`.
**RQ6, paper's metric (Table 3):** KMeans (K = 2..12) on the union of FP and the arm's failure images; per arm,
cluster coverage x normalised entropy; paired t over the 6 K values, as in Maryam's `compute_diversity_*.py`.
Repeated with 10 KMeans seeds because the result depends on the seed (finding 2). `python -m dptig.analyze --table3`.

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

**RQ6 diversity, pre-registered test.** diff = D_arm - D_FP (ResNet-50), low / high level; bold = significant
after Holm.
| Task | Our DP | dp-paper | dp-paper-nostyle |
|---|---|---|---|
| CIFAR-10 | +0.009 / -0.003 | +0.003 / +0.003 | +0.010 / +0.001 |
| Pizza | +0.001 / +0.003 | **+0.093** / +0.079 | +0.001 / +0.003 |
| Teddy | +0.034 / +0.023 | **+0.050** / **+0.062** | +0.026 / +0.018 |
| CelebA | +0.039 / +0.018 | -0.028 / +0.006 | - |
| Significant (ResNet + CLIP) | **0 / 16** | 4 / 16 (3 ResNet + CLIP pizza low) | **0 / 12** |

**RQ6, paper's Table-3 metric (joint clustering).** Mean D over 10 KMeans seeds, FP -> arm, ResNet-50, low / high;
in brackets: seeds where the arm is significantly higher (+) or lower (-).
| Task | Our DP | dp-paper | dp-paper-nostyle |
|---|---|---|---|
| CIFAR-10 | 0.97 -> 0.96 [0+ 0-] / 0.97 -> 0.95 [0+ 0-] | 0.97 -> 0.96 [0+ 0-] / 0.97 -> 0.97 [1+ 0-] | 0.97 -> 0.97 [0+ 0-] / 0.97 -> 0.97 [0+ 0-] |
| Pizza | 0.75 -> 0.74 [0+ 2-] / 0.91 -> 0.89 [0+ 0-] | **0.41 -> 0.70 [10+]** / **0.57 -> 0.76 [10+]** | = our DP |
| Teddy | 0.88 -> 0.91 [0+ 0-] / 0.89 -> 0.93 [2+ 0-] | 0.89 -> 0.83 [0+ 4-] / 0.90 -> 0.89 [0+ 0-] | 0.91 -> 0.94 [4+ 0-] / 0.92 -> 0.94 [0+ 0-] |
| CelebA | 0.90 -> 0.94 [3+ 0-] / 0.92 -> 0.93 [0+ 0-] | 0.92 -> 0.89 [0+ 4-] / 0.94 -> 0.94 [0+ 0-] | - |

CLIP: same picture; pizza dp-paper 10+ / 7+, prompt-only arms slightly higher on CIFAR-10 low (4/10 seeds
significant) and lower on pizza / CelebA. Per-seed numbers: `runs/main/analysis/<task>_fp_vs_<arm>_n100_*.json`.

Pizza `dp-paper-nostyle` equals our `dp` record for record (100/100): the prompts are identical (finding 1), and the
pipeline is deterministic.

## 4. Findings for the paper

1. **Style-LoRA confound (decisive).** Maryam's DP runs merge a style LoRA that FP does not use, so FP vs DP differ
   in prompt *and* weights; on teddy the concept LoRA is at 0.01, i.e. practically off. The paper (and the
   co-authors' answer of 2026-11-13) says there is no style LoRA. The `dp-paper-nostyle` arm isolates it:
   - Pizza: her prompts are word-for-word ours ("A photo of a pizza on a plate"), so the style LoRA is the *only*
     difference between her DP and ours. All her pizza effects vanish without it: RQ3 120 -> 71 it; Table-3
     coverage (ResNet low) FP 0.41 -> 0.70, 10/10 seeds significant, becomes 0.75 -> 0.74; Eq. 6 +0.093 -> +0.001;
     validity 85 -> 65%.
   - Teddy: RQ6 +0.050 / +0.062 (Holm 0.013 / 0.0008) -> +0.026 / +0.018 (Holm 0.67 / 1); validity 93 -> 60%.
   - CIFAR-10 (weak style LoRA) and CelebA (none): no effect in any arm.
2. **Table 3's statistics are fragile (the metric itself is sound).** Coverage of clusters fit on all techniques'
   inputs is a standard design and the right one for comparing coverage (clustering each arm on its own makes
   coverage 1 by construction; an earlier per-arm check in the history is therefore not used). Two problems remain:
   (a) the result depends on the KMeans seed (same images: p from 0.01 to 0.97, direction flips on CIFAR-10), so
   one seed is not enough; (b) the t-test pairs the 6 K values computed on the same images, which are not independent,
   so p is overstated. Recommendation: report over several KMeans seeds, or test with a permutation / bootstrap over
   images. Note also that the metric and Eq. 6 can disagree (teddy dp-paper: Eq. 6 higher, coverage lower).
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
8. **CelebA FP does not match Table 2** (low-level effectiveness 59% vs 18-25%; ~112 vs 18 iterations), most likely
   the GA differences above; not resolvable without `celeb_sd_params`.
9. Minor: `documentation/sd_ft_train_param_settings.md` gives the teddy trigger as `1teddy_toy`; the LoRA was trained
   with `1toy_bear` (all reported results use the correct one).

## 5. Open

1. Questions for Maryam: were the style LoRAs used in the DP runs on purpose? Which script / spreadsheet produced
   Table 2's validity and label-preservation columns? Can she share the missing MTurk answers (CIFAR-10, teddy, pizza
   FP)?
2. Framing: replication / negative result (effectiveness holds, diversity claim does not) vs. style LoRA as the
   actual diversity mechanism.
3. Optional: does FP vs DP hold with a modern generator (SD 3.5 Medium / Flux-schnell)? ~2-4 GPU-days.

## 6. How to check

| What | Where |
|---|---|
| Result tables (all arms, RQ1-RQ3, RQ6 with CIs and Holm) | [docs/auto_results.md](docs/auto_results.md), generated by `scripts/auto_summary.py` |
| Pre-registered RQ6 test | `scripts/div_perm.py`; outputs `runs/main/analysis/<task>_divperm_n100.json` |
| Per-arm vs joint Table-3 clustering | `scripts/t3_separate.py`; `python -m dptig.analyze --table3` |
| MTurk reanalysis | `python scripts/mturk_reanalysis.py` (reads Maryam's `evaluation_results/mturk-evaluation/`) |
| No-style configs | `configs/<task>_nostyle.yaml` (only the two style-LoRA lines removed) |
| Per-seed records (prompt, validity, iterations, files) | `runs/main/<task>_<arm>/records.jsonl` |
| Maryam's code | https://github.com/deeptestai/genai_tigs_diversity (local clone `~/repos/maryam_src/`) |

Operate: conda env `dptig`; tests `python -m unittest discover -s tests`. One run:
`python -m dptig.run --config configs/<task>.yaml --method {fp,dp,dp-paper} --out runs/main/<task>_<arm> --num-seeds N`
(resumes from `records.jsonl`). Long runs pinned to E-cores (`taskset -c 16-31`): the i9-13900KF crashes on P-cores.
