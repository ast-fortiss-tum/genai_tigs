# Work log history (full, chronological; superseded by WORKLOG.md as of 2026-11-26)

Newest entries first. Every piece of work adds an entry here: what was done, decisions and deviations from the
paper/legacy code, what was verified vs. not, and what is open.

**Goal.** Reimplement the paper's extension (DP-TIG: LLM-guided target-descriptor prompts + the same SD/GA search,
evaluated against FP-TIG on CIFAR-10, ImageNet pizza/teddy and CelebA-HQ) by reusing this repo's code. The authors'
extension code/models are not available.

**Status at a glance** (updated 2026-11-18)

| Phase | Scope | State |
|---|---|---|
| 0 | Refactor legacy SD TIG into reusable `dptig/` package (FP-TIG), configs, tests | done; runs on CUDA (RTX 4090) |
| 1 | Reproduce FP-TIG numbers (paper Table 2, FP rows) | **done for CIFAR-10** (30 seeds match Table 2); settings from a 2x2 grid: `delta_scale 2.0`, `logit_margin` (= legacy code) |
| 2 | DP-TIG: LLM prompts, descriptors, providers, prompt cache | done; 100 cached prompts per task (CelebA: no descriptors yet) |
| 2b | LLM-free `dp-template` ablation arm | done; skipped automatically where identical to DP (pizza) |
| 3 | CelebA-HQ (classifier, LoRA, logit fitness) | **replicated** (authors' weights unavailable): classifier 91.3% on CelebA-HQ, LoRA seed validity 60/60; FP runs 15 seeds |
| 4 | Diversity metrics (CLIP/ResNet-50), statistics, MTurk assets | metrics/stats/analysis done and run on real images; MTurk + label preservation todo (need human data) |
| 5 | Full experiment (100 latents x {FP,DP} x {low,high} x 4 tasks) | 30 seeds x 3 arms x 4 tasks done 2026-11-26 (entries (17)-(22)); **`scripts/queue_100.sh` extending to 100** (entry (22)); `runs/main/` |

## QUESTIONS FOR THE 2026-11-18 MEETING (Andrea + V. Riccio)
Evidence: entries (6)-(11) below and `python -m dptig.summarize runs/main`. Numbers are from our reimplementation
(15 seeds per task/arm, CIFAR-10 FP at 30), preliminary; no FP-vs-DP difference is significant yet.

**Paper / method (co-authors)**
1. **Diversity scale vs Table 3.** Our Eq. 6 (mean of 1 - cosine similarity over all distinct image pairs, checked
   against a naive loop) gives D ~0.15-0.30 (CLIP and ResNet-50, all tasks). Table 3 reports ~0.8-0.95. D = 0.95 would
   mean same-class images are nearly orthogonal in CLIP space, which is implausible. *How was Table 3 computed?*
   (Different normalisation, features, pairs, or a scaled score?) Blocks any comparison with Table 3.
   Related: what is one diversity "score" for the paired t-test? We assume 30 random subsets of 20 images (entry 2026-11-15 (2)).
2. **Iteration-1 "failures" from the guidance switch.** Seeds use guidance 3.5, mutants 1.4 (Sec. 4.1.1). In 25-35%
   of valid seeds, in every arm, the very first mutant generation is already misclassified: the label flips because
   of the guidance change, not because of the search (e.g. CIFAR-10 FP at 30 seeds: 6-7 of 28). This lowers mean
   iterations for all arms. *Exclude, report separately, or generate seeds at the mutation guidance?*
3. **The LLM mostly reproduces the template.** DP prompt == `dp-template` prompt (case-insensitive) for 100/100 pizza,
   58/100 CIFAR-10, 28/100 teddy latents (only 3 / 40 / 9 distinct DP texts). Where identical, results are identical
   (pipeline is deterministic). So far `dp-template` ~ DP on every metric. This supports the remark that the LLM is a
   combinatorial step. *Keep "LLM-guided" framing, make prompts more varied (temperature, more descriptors), or
   reframe the contribution around descriptors rather than the LLM?*
4. **Preliminary direction of the results contradicts the paper.** At 15 seeds DP's D is lower than FP's in 9/12
   comparisons (paper: DP clearly more diverse), DP loses more seeds on CIFAR-10 (11/15 vs 14/15) and teddy (8/15 vs
   11/15; paper: DP more valid seeds), no iteration difference (Mann-Whitney p >= 0.34). The CIFAR-10 test at 30 seeds
   (first one with enough images for the diversity t-test) is expected ~14:00 today. *How do we proceed if it holds?*
5. **Algorithm 1 / Eq. 3 vs the code that produced Table 2.** Our 2x2 grid (entry (6)) says Table 2 matches the
   legacy code (delta = 2x the extent, raw-logit margin), not the paper text (1x, softmax margin). FP at 30 seeds with
   legacy settings matches Table 2 (low: 89% fail / 78 it vs 89.66% / 85.63). *Fix the text, or rerun with the
   paper's settings?* Ask Maryam to confirm.

**Data / setup (Andrea)**
6. **CelebA-HQ LoRA bias.** Our retrained LoRA's "eye-glasses" seeds are almost all men with sunglasses (many
   dark-skinned or black-and-white photo style); "curtain-bangs" seeds are mostly blond women (CelebA skew of the 38
   training images per concept). Affects diversity and what failures look like. *Retrain on images balanced by
   gender and eyeglasses-vs-sunglasses (~1 h GPU)?* Also still ask Maryam for the original CelebA weights.
7. **CelebA DP descriptors** are not given in the paper ("attribute-specific constraints"). Proposal: derive candidates
   with `dptig/descriptors.py` (BLIP captions of generated seeds), co-authors pick 3 per attribute. Until then CelebA
   runs FP only.
8. **Priorities for the GPU.** Queue now: CIFAR-10 DP to 30 (~14:00), then pizza/teddy FP+DP to 30, CelebA FP to 30
   (~10 h more), then 50 and 100. Full 100-seed experiment ~8 GPU-days on this box. *Same order, or change (e.g.
   settle questions 1-3 first, as they may change what we run)?*
9. **Machine.** i9-13900KF with BIOS F6 (2023): random crashes on P-cores; runs are pinned to E-cores (no crash in
   ~22 h). Recommend a BIOS update + CPU stress test before the long run.

**Not answerable by us:** MTurk validity / label preservation (RQ4-5) need a new human study.

## REPRODUCTION STATUS BY RQ (2026-11-26 12:30; 30 seeds for all 4 tasks x 3 arms = 30% of the paper's 100)
Arms: FP, DP (ours), dp-paper (Maryam's DP setup, entry (17)); all paired on the same 30 latents. Teddy FP = rerun with
the corrected trigger (entry (17)). CelebA (Maryam's LoRA, our classifier/GA): 30 seeds per arm, entry (22). `scripts/queue_100.sh` extends all to 100. Settings: delta_scale 2.0,
logit_margin (entry (6)). Analyses: newest `runs/main/analysis/<task>_fp_vs_<arm>_n30_*.json`; entries (20)-(21).
RQ6 = Table-3 cluster score (Maryam's metric), ResNet-50 primary (entry (18)), CLIP secondary; "DP>FP a/10, sig b/10"
counts over 10 KMeans seeds (the score is unstable across seeds, entry (17)).

| RQ | Paper's claim | Status | Result at 30 seeds (FP / DP / dp-paper) |
|---|---|---|---|
| **RQ1** Seed generation (% valid seeds) | DP as good or better | Done, 4 tasks | CelebA 100 / 100 / 100% (no difference). CIFAR-10 93 / 83 / 83% (p=0.42 both; paper DP 84 vs FP 87). Pizza 77 / 60 / 83% (p=0.27 / 0.75; paper 85 vs 73). **Teddy 93 / 50 / 97%: DP p=0.0004, significant, against the paper** (92 vs 87); dp-paper p=1.0. Our DP loses seeds on all 3 tasks (rejected teddy seeds are mostly fine bears labelled as the furniture from the descriptor or as dog breeds, `runs/main/invalid_seeds/`); dp-paper does not |
| **RQ2** Effectiveness (% failures found) | DP matches or beats FP | Done, 4 tasks | **Agrees**: ~100% of valid seeds in every arm, task and level, except CelebA low (FP 17/30, DP 20/30, dp-paper 20/30; p=0.60). FP matches Table 2 |
| **RQ3** Efficiency (iterations to first failure, low level mean) | DP generally fewer | Done, 4 tasks | CelebA 125.6 / 127.2 / 140.8 (p=0.94 / 0.60; high 34.8 / 32.6 / 29.9, n.s.). CIFAR-10 77.9 / 68.5 / 65.2 (p=0.50 / 0.53; paper DP 74.7 vs FP 85.6, same direction, n.s.). Pizza 66.1 / 56.9 / **121.1** (p=0.83 / **0.009, d=0.80**; paper DP 123 vs FP 84: **dp-paper reproduces it**, ours does not). Teddy 56.3 / 45.2 / 48.6 (p=0.50 / 0.29; paper DP faster, same direction, n.s.). High level: same directions, only pizza dp-paper near significance (p=0.05) |
| **RQ4** Validity (human, MTurk) | DP more valid inputs | **Not started** | Needs a new MTurk study |
| **RQ5** Label preservation (human) | Mixed | **Not started** | Same MTurk study |
| **RQ6** Image diversity (Table-3, ResNet-50) | DP more diverse | Done, 4 tasks | **Teddy DP: more diverse** (overall 0.72 -> 0.91, DP>FP 9/10, sig 3/10; low sig 5/10). Everything else n.s. and direction unstable: CIFAR-10 DP high 0.93 -> 0.82 (DP>FP 0/10, sig 1/10), dp-paper 3/10; pizza DP overall 7/10 (sig 1/10), dp-paper high 1/10; teddy dp-paper ~equal (0.88 vs 0.88). CelebA: DP low slightly higher (0.83 -> 0.85, DP>FP 10/10, sig 5/10), dp-paper consistently *lower* (low 0.83 -> 0.73, DP>FP 0/10, sig 1/10). CLIP: only pizza dp-paper low is robust (0.50 -> 0.75, sig 10/10) |

- **Solid:** the FP baseline (reproduces Table 2's FP rows on CIFAR-10, pizza, teddy); RQ2.
- **Against the paper:** RQ1 for our DP (teddy significant); RQ6 not robust (only teddy-ours and pizza-dp-paper-CLIP).
- **Two DP setups, two trade-offs:** ours varies the scene more (more diverse on teddy) but the classifier rejects
  more seeds; Maryam's keeps seeds and behaves like FP (3 distinct prompts each on teddy and pizza), except that it
  reproduces the paper's slower search on pizza.
- **CelebA** shows no FP-vs-DP difference on RQ1-RQ3; RQ6 mixed (ours slightly more diverse at low, dp-paper less).
- **Missing:** 100 seeds (`scripts/queue_100.sh`, ~4-5 GPU-days from 2026-11-26), the human study (RQ4/RQ5).

## RESUME HERE (2026-11-18, GPU machine)
State: `main` has local commits (not pushed). Env: conda env `dptig` (`~/miniforge3`); kohya env `kohya` for LoRA
training. 51 tests pass (`python -m unittest discover -s tests`). Long runs: pin to E-cores (`taskset -c 16-31`).
- **2026-11-26: `scripts/queue_100.sh` running (entry 22; `setsid nohup ./scripts/queue_100.sh >> runs/main/queue_100.out 2>&1 < /dev/null &`); restart it the same way if it dies (it resumes).** `scripts/paper_queue.sh` finished 2026-11-26 12:07. Old queue:
  `PIN="taskset -c 16-31" ./scripts/overnight.sh`; progress in `runs/main/status.log`, analyses in
  `runs/main/analysis/`, summary table: `python -m dptig.summarize runs/main`.
- Next after the meeting: act on the questions above (diversity definition, iteration-1 handling, prompt variety,
  CelebA LoRA rebalancing + descriptors), then continue Phase 5. MTurk assets remain (Phase 4).

---

## 2026-11-26 (22): CelebA at 30 seeds; PAPER QUEUE DONE; extension to the paper's 100 seeds
`scripts/paper_queue.sh` finished 12:07 ("PAPER QUEUE DONE"): all 4 tasks x {FP, DP, dp-paper} at 30 seeds.
CelebA analyses `celebahq_fp_vs_dp_n30_1206.json`, `celebahq_fp_vs_dp-paper_n30_1207.json` (Maryam's LoRA, our
classifier and GA):
- RQ1: 30/30 valid in every arm. RQ2: high 30/30 everywhere; low FP 17, DP 20, dp-paper 20 of 30 (p=0.60).
- RQ3 low mean (median): FP 125.6 (107), DP 127.2 (131), dp-paper 140.8 (146); MW p=0.94 / 0.60. High 34.8 / 32.6 /
  29.9, n.s. A third of low-level searches hit the 250-iteration cap without a failure.
- RQ6 Table-3 ResNet: DP low 0.83 -> 0.85 (DP>FP 10/10, sig 5/10), overall 9/10 (sig 2/10); dp-paper lower at all
  levels (low 0.83 -> 0.73, DP>FP 0/10; overall 0/10). CLIP: no robust effect.
- **No FP-vs-DP difference on CelebA** for RQ1-RQ3; RQ6 small and arm-dependent.

**100 seeds.** The paper used 100 latents per task (Sec. 5, "For each task, we generated 100 initial latent vectors";
Maryam's generators: `imgs_to_samp = 100`; Table 2's percentages, e.g. CIFAR-10 DP 92.86% = 78/84 valid). Ours: 30.
`scripts/queue_100.sh` appends seeds 30-99 to all 12 runs (resume from records.jsonl; seed n -> latent base_seed+n,
prompt n from the 100-entry `prompts/*.jsonl`, so arms stay paired), rounds 50 then 100, CIFAR-10 / pizza / teddy
first, CelebA last; analyses after each task per round. ~4-5 GPU-days. FP/DP code paths unchanged since the
2026-11-17 runs (`9759dd6` only added dp-paper; teddy invalid seeds regenerated bit-identically on 2026-11-25).
**Configs and generation code must not change while it runs.**

## 2026-11-25 (21): pizza / CIFAR-10 dp-paper at 30 seeds; Table-3 added for CIFAR-10 / pizza FP vs DP
`imagenet_pizza_fp_vs_dp-paper_n30_1908.json`, `cifar10_fp_vs_dp-paper_n30_2208.json`, and (run by hand, the queue
never re-analyses FP vs DP) `cifar10_fp_vs_dp_n30_2207.json`, `imagenet_pizza_fp_vs_dp_n30_2209.json`. Status table
above rewritten with all 30-seed results.
- **Pizza dp-paper reproduces the paper's RQ3**: low-level mean 121.1 vs FP 66.1 iterations (MW p=0.009, d=0.80;
  paper 123 vs 84); high 17.4 vs 10.9 (p=0.05). Our DP does not (56.9, p=0.83). Seeds 25/30 vs FP 23/30 (p=0.75).
  RQ6 ResNet n.s., direction unstable; CLIP low dp-paper more diverse in 10/10 KMeans seeds, all significant.
- **CIFAR-10 dp-paper**: 25/30 valid (same as our DP), iterations 65.2 vs 77.9 (p=0.53), Table-3 ResNet no
  difference (DP>FP 1-3/10, sig 0/10).
- **FP vs our DP, Table-3** (previously only Eq. 6): CIFAR-10 ResNet high DP lower (0.82 vs 0.93, DP>FP 0/10,
  sig 1/10); pizza ResNet overall DP slightly higher (0.73 vs 0.68, 7/10, sig 1/10). No robust effect.
- Queue: CIFAR-10 dp-paper done 22:08; CelebA fp/dp/dp-paper 15 -> 30 running.

## 2026-11-25 (20): ImageNet teddy at 30 seeds with the corrected FP trigger -- FP vs DP, FP vs dp-paper
Analyses `runs/main/analysis/imagenet_teddy_fp_vs_dp_n30_1439.json` and `..._fp_vs_dp-paper_n30_1606.json`. FP is the
rerun with `1toy_bear` (entry (17)); these replace the teddy numbers in entries (11)-(15) and the RQ status table.
Table-3 = Maryam's cluster score, 10 KMeans seeds; D shown for seed 0, "DP>FP" / "sig" = count over the 10 seeds.

| | FP | DP (ours) | dp-paper |
|---|---|---|---|
| RQ1 valid seeds | 28/30 | **15/30** (Fisher p=0.0004) | 29/30 (p=1.0) |
| RQ2 failures (low / high) | 28/28 / 28/28 | 15/15 / 15/15 | 29/29 / 29/29 |
| RQ3 iterations vs FP (MW) | | low p=0.50 d=-0.23, high p=0.18 d=-0.53 | low p=0.29 d=-0.14, high p=0.14 d=-0.13 |
| RQ6 ResNet low: D, DP>FP, sig | 0.70 / 0.81 | 0.92, 10/10, 5/10 | 0.80, 3/10, 0/10 |
| RQ6 ResNet high | 0.74 / 0.87 | 0.90, 10/10, 2/10 | 0.88, 9/10, 0/10 |
| RQ6 ResNet overall | 0.72 / 0.88 | 0.91, 9/10, 3/10 | 0.89, 8/10, 0/10 |

(FP D differs per comparison: the cluster score depends on the paired arm's images, cf. entry (17).)
CLIP (secondary): FP vs dp-paper leans FP-more-diverse (low 0.82 vs 0.73, DP>FP 1/10), significant in 1-3/10 seeds.

- **RQ1 against the paper, now stronger:** with the correct FP trigger our DP keeps half its seeds (p=0.0004; was
  p=0.013 vs the weakened FP). Paper: DP 92 vs FP 87.
- **dp-paper behaves like FP:** no seed loss, same failures, slightly (n.s.) fewer iterations, no diversity gain.
  Its teddy prompts have only 3 distinct texts and the style LoRA weight is 0.01, so little changes from FP.
- Neither DP variant reproduces "as valid and more diverse": ours is more diverse (ResNet, paper direction, robust in
  direction, significant in a minority of KMeans seeds) but loses seeds; Maryam's keeps seeds but adds no diversity.
- 15-seed CelebA (preliminary, analyses `celebahq_fp_vs_dp*_n15_131*.json`): no significant difference on any RQ;
  ResNet low DP>FP 10/10 KMeans seeds (sig 1/10) vs dp, 7/10 (sig 5/10, tiny gap 0.56 vs 0.58) vs dp-paper; low-level
  arms have only 9-10 failure images.

## 2026-11-25 (19): Machine went down overnight; paper queue resumed
Hard shutdown at ~07:20 (no clean-shutdown record; last run log write 07:18, user journal ends 07:05). Cause unknown:
power loss vs. the known CPU instability (queue was already pinned to E-cores 16-31); kernel log not readable without
`adm`/`systemd-journal` group.

State at the crash (15-seed round of `scripts/paper_queue.sh`): teddy FP rerun, teddy/pizza/CIFAR-10 dp-paper,
CelebA fp and CelebA dp all 15/15 with analyses (non-CelebA) written; **CelebA dp-paper 6/15**. CelebA analyses run
only after all three CelebA arms, so none yet.

Restarted 10:20 with the same command (`setsid nohup ./scripts/paper_queue.sh >> runs/main/paper_queue.out 2>&1 &`):
it re-ran the four finished analyses (identical inputs) and resumed CelebA dp-paper at seed 6 (10:22). Remaining:
9 CelebA seeds (~3 h), then the 30-seed round (~30 h). Disk: 66 GB free (93% used).

## 2026-11-24 (18): RQ6 decision -- ResNet-50 is the reported metric
Andrea: compute both CLIP and ResNet-50 (analyses keep doing so), but the paper will most likely report **ResNet-50
only** for RQ6. CLIP stays in the analysis JSONs as a secondary check. (So far ResNet is also the only feature space
with a result robust to the KMeans seed: teddy, entry (17) follow-up.)

## 2026-11-24 (17): Decisions applied -- dp-paper arm, CelebA on Maryam's LoRA, Table-3 metric; queue launched
Andrea's decisions on entry (16): run **both** DP arms, switch CelebA to **her LoRA**, adopt her **cluster metric**.

**Code**
- New arm **`dp-paper`** (= Maryam's DP scripts): her per-task instruction verbatim (`paper_dp.instruction` in configs),
  Llama-3 chat header, plain completion (temp 0.5, top-p 0.95, seed n, stop newline, max_tokens 16 = llama-cpp
  default she relied on), first line starting "A photo of"; style LoRA merged with her adapter weights
  (`paper_dp.style_lora/adapter_weights`; CIFAR-10 0.7/0.3, pizza 0.5/0.5, teddy 0.01/0.3). Same latents and class
  (+ descriptor) per seed as fp/dp, so all arms are paired. **Deviations:** she skipped a latent when the LLM output had
  no "A photo of" line; we retry with a shifted seed (max 5), then template fallback (flagged). Her class/style sequence
  came from `random.choice`; ours from the shared per-latent choice (pairing). Her instruction whitespace is stripped.
- `dptig.metrics.cluster_diversity` + `analyze --table3 --view {cifar10,imagenet,celeba} --kmeans-seeds N`: her
  Table-3 score (CLIP L2 / ResNet-50 V2 raw, float32, KMeans K=2..12, paired t over K). `--view` embeds the classifier
  input as she saved it (CIFAR 32x32 nearest; ImageNet 256->crop 224, her per-image min-max rescale not reproduced).
  Only failure images are used (she also saved the best non-failure image; ~all searches fail, so negligible).
- 56 tests pass (`tests/test_paper_setup.py` new). llama-cpp-python 0.3.2 built with CUDA in env `dptig` (first load
  JIT-compiles CUDA kernels for minutes; later loads ~30 s, ~0.7 s per prompt).

**Configs**
- **Teddy FP trigger fixed:** `A photo of 1toy_bear teddy_bear` (LoRA training caption per safetensors metadata and the
  authors' `INTB_sd_rq1.py`). Since Phase 0 we used `1teddy_toy teddy_bear` (typo in
  `documentation/sd_ft_train_param_settings.md`). Old teddy FP archived to `runs/main/old_imagenet_teddy_fp_wrongtrigger`;
  teddy RQ results in entries (11)-(15) are therefore against a weakened FP baseline. Teddy dp/dp-template unaffected.
- **CelebA:** Maryam's LoRA, prompts "A photo of <attr> person"; descriptors for dp (smile type / bangs colour / glasses
  colour). Kept: our classifier and GA (clamp, x2). Old CelebA FP archived to `runs/main/old_celebahq_fp_ourlora`.

**Prompts** (`prompts/*_dp-paper.jsonl`, `prompts/celebahq_dp.jsonl`, 100 each): dp-paper 0 fallbacks; distinct texts
CIFAR-10 56, pizza 3, teddy 3, CelebA 5. Her CIFAR-10 instruction ("include the exact phrase: {phrase} at the end")
makes Llama write e.g. "A photo of a ship on road at the end." -- faithful to her setup, kept. CelebA dp: 2 fallbacks, 23 distinct.

**Table-3 metric is unstable (important for the paper).** CIFAR-10 FP vs DP (30 seeds), same images, KMeans seeds
0-9: p ranges 0.08-0.80 (CLIP low), 0.013-0.97 (ResNet low), 0.03-0.52 (ResNet high); direction flips (DP>FP in
8/10 / 0/10 / 3/10 depending on condition); at most 1/10 seeds gives p<0.05. Even image order changes results (the
entry (16) script, sorted filenames: ResNet high p=0.012; record order: p=0.134). Combined with n=6 non-independent K
values, Table 3's significance claims are not robust. analyses now record all 10 seeds.

**Queue** (`scripts/paper_queue.sh`, detached; log `runs/main/status.log`): rounds 15 then 30 seeds: teddy FP rerun,
dp-paper for teddy/pizza/CIFAR-10, CelebA fp/dp/dp-paper; analyses after each run (Eq. 6 + Table-3, 10 KMeans seeds).
Estimate from past s/seed: ~10 h for the non-CelebA part at 30, CelebA ~20 min/seed/arm -> ~30 h; total ~40 h.

---

## 2026-11-24 (16): Maryam's code and weights received -- what they settle
Source: https://github.com/deeptestai/genai_tigs_diversity (cloned to `~/repos/maryam_src/`, not vendored) + the 3 Drive
zips linked in its README. Her generators are single-config scripts (one task/level per file), so settings below are
what the files contain; the "low"/"high" value may be edited by hand between runs.

**Weights (now in `weights/`, gitignored)**
- Concept LoRAs (CIFAR-10, pizza, teddy) and CIFAR-10 classifier: **byte-identical** (sha256) to ours -> FP baseline confirmed.
- New: style LoRAs `weights/lora/style/{cifar10,pizza,teddy}_style-*.safetensors` (trigger tokens: grsxgrass/rdpxroad/
  wtrsxstyle; plate_style/pepperoni_style/slice_appearance; bed/chair/table); CelebA LoRA
  `weights/lora/celebahq_maryam-000002.safetensors` (rank 128, 4500 imgs, triggers "smiling-face person",
  "curtain-bangs person", "eye-glasses person", reg. class "person"); CelebA classifier
  `weights/classifiers/celeba_maryam/` (ResNet-50, same as ours; load with `backbone.` prefix stripped). Checked: loads, target attribute present on 21/21 of our CelebA seeds (ours: 21/21).
- Removed: the downloaded zips (~0.9 GB; re-download with `gdown <id>`, ids in her README).

**Answers to the meeting questions (entry list above)**
1. **Table 3 diversity is NOT Eq. 6.** `diversity/compute_diversity_*.py`: KMeans (n_init=10, seed 0) on the union of
   FP_LOW/FP_HIGH/DP_LOW/DP_HIGH embeddings for K in {2,4,...,12}; per group D = coverage (occupied clusters / K) x
   normalised Shannon entropy of the cluster histogram. CLIP ViT-B/32 L2-normalised; ResNet-50 IMAGENET1K_V2 raw.
   `paired-ttest.py` then pairs the **6 K values** (n=6) FP vs DP. Applied to our 30-seed images
   (`scripts/analysis/maryam_cluster_diversity.py`): CIFAR-10 0.93-0.96, teddy 0.80-0.88, pizza 0.46-0.84 -> **Table 3
   scale reproduced; the mismatch was the metric.** FP vs DP with her metric: no significant difference except CIFAR-10
   ResNet HIGH/OVERALL (FP more diverse, p=0.012/0.023); pizza DP higher (n.s.). Methodological concern: the 6 K values
   are not independent samples, so the t-test p-values are not meaningful as written.
5. **Delta and fitness:** raw-logit margin (matches our `logit_margin`); CIFAR-10 file has 0.02183 = range/1000 x 2,
   pizza/teddy 0.002156 = range/10000 x 2 -> **delta_scale 2.0 confirmed**. Adaptive step x2 on stall, reset otherwise,
   not reset between seeds; clamp to bounds (as legacy). Guidance 3.5 seed / 1.4 mutants confirmed.
7. **CelebA DP descriptors:** smile {soft smile, open-mouth smile}, bangs colour {brown, blonde}, glasses colour
   {black, brown, transparent}; the LLM picks one ("A photo of a person with [descriptor] [attribute]").
3. **LLM = template by construction for pizza/teddy:** her instructions dictate "A photo of a pizza {style_phrase}" /
   "A photo of teddy bear sit on a {bed|chair|table}". CIFAR-10 instruction differs from Fig. 3 (class+style, phrase at
   the end). One LLM call per latent, no retry; invalid output -> latent skipped.

**New discrepancies (not in the paper; contradict the 2026-11-13 (3) "no style LoRA" answer)**
- **DP arms merge a style LoRA** with the concept LoRA: CIFAR-10 0.7/0.3, pizza 0.5/0.5, **teddy 0.01/0.3** (concept
  LoRA practically off). FP (legacy) uses the concept LoRA only -> FP vs DP differ in prompt AND weights (confound).
  Style trigger tokens never appear in the DP prompts.
- **CelebA GA differs:** single `celebsty` LoRA, prompts "A photo of <attr> person", fitness = target logit (same as
  ours), **no clamping**, step **x0.75 on stall** (not x2); bounds/deltas come from `celeb_sd_params` (not in the repo:
  ask Maryam). FP reseeds the latent generator per seed (seed+n), DP draws latents sequentially from seed 0, so CelebA
  FP/DP latents are not paired.
- Saved images used for diversity: CIFAR-10 = 32x32 classifier input; ImageNet = 224 crop, min-max rescaled; CelebA =
  224x224 de-normalised. Best image is saved even when no failure was found.
- RQ4/RQ5: her repo contains the MTurk batches and answers (`evaluation_results/mturk-evaluation/`) -> these RQs can be
  reanalysed from existing human data instead of a new study.

**Not done / decisions for Andrea before resuming runs:** (a) DP with style LoRA (paper setup) vs without (clean
comparison) -- or both; (b) switch CelebA to her LoRA/classifier/prompts/GA variant (needs `celeb_sd_params`);
(c) adopt her cluster metric as the Table-3 metric in `dptig.metrics` (keep Eq. 6 alongside). No runs launched.

---

## 2026-11-18 (15): All runs STOPPED (18:40) -- waiting for Maryam's code
Andrea's decision: stop the experiment until we have Maryam's original code/weights; otherwise we risk spending
GPU-days on a setup that differs from the one behind the paper (settings, diversity definition, CelebA models).
- Stopped: `scripts/overnight.sh` and the running CelebA FP run (seed 20 in progress, lost; resumable), the
  30-minute progress job. GPU idle.
- State at stop: CIFAR-10 / pizza / teddy FP+DP at **30 seeds**, dp-template at 15 (CIFAR-10, teddy; pizza skipped),
  CelebA FP at **20**. All results in `runs/main/` (records + failure images), analyses in `runs/main/analysis/`.
- **To resume**: `PIN="taskset -c 16-31" ./scripts/overnight.sh` (it skips everything already done; first step is
  CelebA FP to 30). Change configs first if Maryam's code says so (delta_scale, fitness, guidance, diversity).
- What to ask Maryam: the meeting questions above, in particular (1) the code that produced Table 2/3 (settings,
  Eq. 6 / diversity score), (5) delta and fitness actually used, (6) original CelebA classifier + LoRA.

- Final results table at the stop (`python -m dptig.summarize runs/main`; fail = failures found / searches on valid
  seeds; it=1 = failures at iteration 1; paper = Table 2):

| task | arm | seeds valid | low: fail | low: mean (median) it | low: it=1 | high: fail | high: mean (median) it | high: it=1 | paper %seeds / low fail%, it / high fail%, it |
|---|---|---|---|---|---|---|---|---|---|
| celebahq | fp | 20/20 | 9/20 | 121.1 (116) | 1 | 20/20 | 28.8 (27) | 1 | 94 / 24.73, 18.22 / 91.47, 56.08 |
| cifar10 | fp | 28/30 | 25/28 | 77.9 (64) | 6 | 28/28 | 16.5 (10) | 7 | 87 / 89.66, 85.63 / 100, 14.18 |
| cifar10 | dp | 25/30 | 22/25 | 68.5 (38) | 8 | 25/25 | 13.5 (9) | 9 | 84 / 92.86, 74.73 / 100, 9.89 |
| cifar10 | dp-template | 11/15 | 10/11 | 78.1 (68) | 4 | 11/11 | 12.2 (9) | 4 |  |
| imagenet_pizza | fp | 23/30 | 23/23 | 66.1 (51) | 4 | 23/23 | 10.9 (7) | 5 | 73 / 97.26, 83.6 / 100, 12.53 |
| imagenet_pizza | dp | 18/30 | 18/18 | 56.9 (50) | 3 | 18/18 | 9.6 (8) | 4 | 85 / 88.24, 123.28 / 100, 20.14 |
| imagenet_teddy | fp | 25/30 | 25/25 | 38.2 (23) | 7 | 25/25 | 4.6 (2) | 10 | 87 / 98.85, 48.45 / 100, 6.63 |
| imagenet_teddy | dp | 15/30 | 15/15 | 45.2 (39) | 3 | 15/15 | 4.0 (3) | 6 | 92 / 98.91, 40.79 / 100, 4.88 |
| imagenet_teddy | dp-template | 9/15 | 9/9 | 50.9 (44) | 1 | 9/9 | 4.8 (4) | 4 |  |

- CelebA FP (20 seeds, our retrained models): low level 9/20 failures, the last 6 low-level searches all hit the
  250-iteration cap (eyeglasses/smiling/bangs alike); high level 20/20. Its rate is approaching the paper's 25%.
- Disk at stop: 68 GB free. Kept for a possible CelebA LoRA retrain: kohya env (`~/miniforge3/envs/kohya`) and the fp32
  SD weights in the HF cache (~9 GB together); delete them if Maryam's CelebA weights arrive.

## 2026-11-18 (14): ImageNet teddy FP vs DP at 30 seeds -- first significant difference (RQ1, against the paper)
`runs/main/analysis/imagenet_teddy_fp_vs_dp_n30_1628.json`:

| | DP | FP | test | paper DP vs FP |
|---|---|---|---|---|
| seeds valid (RQ1) | **15/30 (50%)** | **25/30 (83%)** | **Fisher p=0.013** | 92 vs 87 |
| failures low / high (RQ2) | 15/15, 15/15 | 25/25, 25/25 | p=1.0 | 98.91/100 vs 98.85/100 |
| mean (median) iters low (RQ3) | 45.2 (39) | 38.2 (23) | MW p=0.53 | 40.79 vs 48.45 |
| mean (median) iters high | 4.0 (3) | 4.6 (2) | MW p=0.98 | 4.88 vs 6.63 |
| CLIP D low / high (RQ6) | 0.273 / 0.274 | 0.271 / 0.264 | no test (15 DP images) | DP higher |
| ResNet D low / high | 0.279 / 0.297 | 0.294 / 0.295 | no test | DP higher |

- **RQ1, significant, opposite to the paper:** DP teddy prompts ("on a bed", "sitting on a chair", ...) lose half
  the seeds (classifier predicts e.g. class 191/260 instead of teddy). Fewer valid seeds also means fewer failure
  images for RQ6 (only 15).
- RQ3: no difference. RQ6: about even (DP higher in 2/4, descriptive).
- Teddy FP reproduces Table 2's FP row (83% seeds vs 87; 100% failures; high iters 4.6 vs 6.63). Iteration-1 failures
  are frequent for teddy FP (7 low / 10 high of 25).
- Queue: CelebA FP to 30 started 16:29 (~4.5 h), end of the 30-seed round ~21:00.

## 2026-11-18 (13): ImageNet pizza FP vs DP at 30 seeds
`runs/main/analysis/imagenet_pizza_fp_vs_dp_n30_1520.json`:

| | DP | FP | test | paper DP vs FP |
|---|---|---|---|---|
| seeds valid (RQ1) | 18/30 (60%) | 23/30 (77%) | Fisher p=0.27 | 85 vs 73 |
| failures low / high (RQ2) | 18/18, 18/18 | 23/23, 23/23 | p=1.0 | 88.24/100 vs 97.26/100 |
| mean (median) iters low (RQ3) | 56.9 (50) | 66.1 (51) | MW p=0.83 | 123.28 vs 83.60 |
| mean (median) iters high | 9.6 (8) | 10.9 (7) | MW p=0.87 | 20.14 vs 12.53 |
| CLIP D low / high (RQ6) | 0.167 / 0.193 | 0.151 / 0.182 | no test (18 DP images <= m) | DP higher |
| ResNet D low / high | 0.201 / 0.237 | 0.182 / 0.230 | no test | DP higher |

- Pizza FP reproduces Table 2's FP row (77% seeds vs 73; 100% failures; high iters 10.9 vs 12.53).
- RQ6: pizza goes **the paper's way** (DP more diverse in 4/4, descriptive), unlike CIFAR-10 (entry (12)) -> the
  diversity effect is task-dependent so far. Pizza DP uses only 3 distinct prompts (the descriptors themselves).
- RQ1/RQ3: pizza **contradicts** the paper: DP loses more seeds and is not slower (paper: DP 85% seeds, 123 iters).
- Next: teddy FP/DP to 30 (started 15:21), then CelebA FP to 30.

## 2026-11-18 (12): CIFAR-10 FP vs DP at 30 seeds (first diversity test with enough images)
`runs/main/analysis/cifar10_fp_vs_dp_n30_1300.json`:

| | DP | FP | test | paper DP vs FP |
|---|---|---|---|---|
| seeds valid (RQ1) | 25/30 (83%) | 28/30 (93%) | Fisher p=0.42 | 84 vs 87 |
| low: failures (RQ2) | 22/25 | 25/28 | p=1.0 | 92.86 vs 89.66 |
| low: mean (median) iters (RQ3) | 68.5 (38) | 77.9 (64) | MW p=0.50, d=-0.12 | 74.73 vs 85.63 |
| high: mean (median) iters (RQ3) | 13.5 (9) | 16.5 (10) | MW p=0.56, d=-0.16 | 9.89 vs 14.18 |
| CLIP D low (RQ6) | 0.236 | 0.243 | paired t p=0.0008, d=-0.68 | DP higher |
| ResNet D low | 0.329 | 0.325 | p=0.08 | DP higher |
| CLIP D high | 0.250 | 0.249 | p=0.61 | DP higher |
| ResNet D high | 0.307 | 0.328 | p<0.001, d=-1.6 | DP higher |

- RQ1/RQ3 now go **in the paper's direction** (DP ~10% fewer iterations, almost the same gap as Table 2), not
  significant. At 15 seeds RQ3 pointed the other way -> 15-seed directions were noise.
- RQ6 **contradicts the paper**: DP never more diverse; significantly less in 2/4 comparisons.
- **Caveat (important):** diversity p-values come from k=30 subsets of m=20 images drawn from only 22-28 images per
  arm. The subsets overlap almost entirely, so they are not independent and the paired t-test overstates
  significance. Direction is reliable, the p-values are not. Needs the co-authors' definition of one diversity score
  (question 1); alternatives: one D per run repeat, bootstrap CI of the difference, or per-class D.
- CLIP vs ResNet diversity correlation r=0.02 (Pearson) / 0.03 (Spearman) at both levels: the two measures do not
  agree here (the paper reports their correlation as consistency evidence).
- Iteration-1 failures: DP 8 (low) / 9 (high) of 25, FP 6 / 7 of 28.

## 2026-11-18 (11): Overnight results, 15 seeds per task x arm (delta_scale 2.0, logit_margin)
Queue ran 17:56 -> 08:09 with **no crash** (E-core pinning, ~19 h crash-free in total). 30-seed round started 08:09.
`python -m dptig.summarize runs/main` (new) gives:

| task | arm | seeds valid | low: fail | low: mean (median) it | low: it=1 | high: fail | high: mean (median) it | high: it=1 | paper %seeds / low fail%, it / high fail%, it |
|---|---|---|---|---|---|---|---|---|---|
| celebahq | fp | 15/15 | 9/15 | 121.1 (116) | 1 | 15/15 | 26.9 (23) | 1 | 94 / 24.73, 18.22 / 91.47, 56.08 |
| cifar10 | fp | 14/15 | 13/14 | 78.8 (67) | 3 | 14/14 | 11.1 (9) | 4 | 87 / 89.66, 85.63 / 100, 14.18 |
| cifar10 | dp | 11/15 | 11/11 | 91.1 (71) | 4 | 11/11 | 12.4 (9) | 4 | 84 / 92.86, 74.73 / 100, 9.89 |
| cifar10 | dp-template | 11/15 | 10/11 | 78.1 (68) | 4 | 11/11 | 12.2 (9) | 4 |  |
| imagenet_pizza | fp | 11/15 | 11/11 | 63.1 (25) | 3 | 11/11 | 11.1 (4) | 3 | 73 / 97.26, 83.6 / 100, 12.53 |
| imagenet_pizza | dp | 10/15 | 10/10 | 52.7 (37) | 3 | 10/10 | 10.0 (7) | 4 | 85 / 88.24, 123.28 / 100, 20.14 |
| imagenet_teddy | fp | 11/15 | 11/11 | 45.7 (28) | 3 | 11/11 | 5.0 (4) | 4 | 87 / 98.85, 48.45 / 100, 6.63 |
| imagenet_teddy | dp | 8/15 | 8/8 | 60.1 (54) | 0 | 8/8 | 5.0 (4) | 3 | 92 / 98.91, 40.79 / 100, 4.88 |
| imagenet_teddy | dp-template | 9/15 | 9/9 | 50.9 (44) | 1 | 9/9 | 4.8 (4) | 4 |  |

(fail = failures found / searches on valid seeds; it=1 = failures already at iteration 1; paper = Table 2.)

FP vs DP tests (`runs/main/analysis/*_n15_*.json`): **no significant difference anywhere** (seeds: Fisher p 0.33 /
1.00 / 0.45; iterations: Mann-Whitney p 0.34-1.00, |d| <= 0.25). Diversity still descriptive (<= 20 images per arm):

| task | level | CLIP D: DP / FP | ResNet D: DP / FP |
|---|---|---|---|
| cifar10 | low | 0.253 / 0.259 | 0.262 / 0.300 |
| cifar10 | high | 0.247 / 0.266 | 0.271 / 0.280 |
| pizza | low | 0.176 / 0.155 | 0.199 / 0.155 |
| pizza | high | 0.173 / 0.199 | 0.218 / 0.219 |
| teddy | low | 0.262 / 0.297 | 0.265 / 0.303 |
| teddy | high | 0.266 / 0.273 | 0.296 / 0.302 |

Findings so far (n=15, preliminary):
1. **DP is not more diverse than FP**: DP's D is lower in 9 of 12 comparisons (higher only for pizza at the low
   level). Paper Table 3 claims DP clearly more diverse (and on a ~0.8-0.95 scale vs our ~0.15-0.30, see (10)).
2. **DP loses more seeds** on CIFAR-10 (11/15 vs 14/15; animals "in water") and teddy (8/15 vs 11/15); paper reports DP
   with *more* valid seeds for pizza/teddy.
3. **Iteration-1 failures are common in every arm** (~25-35% of valid seeds): mutants at guidance 1.4 lose the label
   immediately, so these "failures" come from the seed/mutation guidance switch, not from the search. They pull mean
   iterations down equally in all arms. Worth reporting/excluding; ask co-authors.
4. FP vs paper: CIFAR-10 / pizza / teddy FP failure rates and high-level iterations match Table 2 closely
   (e.g. CIFAR high 11.1 vs 14.18, teddy high 5.0 vs 6.63); low-level iterations are lower than the paper (it=1 cases).
5. CelebA FP (our retrained models): low level 9/15 failures (paper 25%), high 15/15 (paper 91%), mean high iterations
   26.9 vs 56.1. Eyeglasses and smiling resist the low step (4 of 6 low-level misses), bangs is easier.
6. dp-template behaves like DP (expected: identical prompts on 58% CIFAR / 28% teddy latents, results reproduce
   exactly when the prompt is identical).

## 2026-11-17 (10): First CIFAR-10 DP results; two fixes; Eq. 6 scale question
- CIFAR-10 DP (5 seeds, same latents as FP): **3/5 seeds valid** (FP 5/5); rejected = "a deer in water", "a frog in
  water". All 3 valid DP seeds fail at both levels. Iterations DP vs FP (low/high): ship 71/9 vs 64/10, ship 189/24 vs
  189/15, automobile 65/9 vs 165/17. Too few to conclude.
- **DP prompt == dp-template prompt** (case-insensitive) for 58/100 CIFAR-10, **100/100 pizza**, 28/100 teddy latents
  (Llama reproduces the template). On those latents the two arms are the same experiment (identical results seen:
  ship 71/9 in both). The LLM-vs-template ablation can only differ where prompts differ; pizza's ablation is void.
  -> `scripts/overnight.sh` now skips dp-template when all prompts in the range are identical (pizza). Relevant to the
  co-authors' framing question (entry 2026-11-13 (3)): with these prompts the LLM adds little beyond the template.
- **Bug fixed (analysis):** with fewer failure images than m=20, every subsample is the whole set -> identical scores
  -> paired t ~1e15, p=0 (nonsense in the first two analysis files, moved to `runs/main/analysis/old_degenerate/`).
  Now: full-set D reported with `insufficient: true` and no test; `stats.paired_t` returns NaN when differences are
  constant. Tests added (50 pass). Also `tests/test_core` delta test updated for delta_scale 2.0 (scaled step equals the
  legacy `init_perturbation` 0.00218342552185059 exactly).
- **Question for co-authors (Table 3 scale):** our Eq. 6 values are ~0.23-0.31 (CLIP and ResNet, CIFAR-10), the paper
  reports ~0.8-0.95. Our code is Eq. 6 literally (mean 1-cos over distinct pairs, verified vs a naive loop). 0.95 would
  mean nearly orthogonal embeddings for same-class images, implausible for CLIP. Ask how Table 3 was computed.
- Pizza seed check: 16/20 = 80% (paper FP 73%).
- Queue restarted at 19:11 without losing work (old bash parent stopped, running pizza FP left to finish; new queue
  waits for it).

## 2026-11-17 (9): CelebA-HQ LoRA trained; seed check 60/60
- LoRA (kohya v21.8.9, recovered recipe): 8550 steps, ~36 min on the 4090, final loss ~0.14. Kept epoch 5 (used) and
  the final epoch-6 file as fallback; epochs 1-4 deleted.
- Seed check (FP prompts, guidance 3.5, 20 per concept): **20/20 smiling, 20/20 bangs, 20/20 eyeglasses = 100% valid**
  (paper 93-94%). Images are clearly faces with the target attribute.
- **Bias to note:** "eye-glasses" seeds are almost all men with sunglasses, many dark-skinned and/or black-and-white
  photo style -- the LoRA amplified the skew of the CelebA eyeglasses subset. "curtain-bangs" seeds are mostly blond women.
  Matters for diversity (Table 3) and for what failures look like; discuss before the paper. Possible fix: balance
  the LoRA training images by Male / Eyeglasses-vs-sunglasses. kohya env + fp32 SD weights kept until decided.
- CelebA FP joins the overnight queue (gate: seed validity >= 0.5).

## 2026-11-17 (8): Disk cleanup (52 -> 70 GB free)
Removed (all re-creatable): `~/data/celeba_packed` (11 GB; rebuild = download flwrlabs/celeba + `dptig.celeba_classifier
prepare`; only needed to retrain the classifier), CelebAMask-HQ zip (extracted images kept in `~/data/celebamask_hq`),
classifier resume checkpoint `last.pt` (final `resnet50_celeba40.pth` + `metrics.json` kept), pip/conda caches,
Miniforge installer. NB `scripts/celeba_replicate.sh` step 1 would now fail if re-run from scratch; steps 3+ skip
because their outputs exist.
Planned once the CelebA seed check passes: drop LoRA epochs other than 5 (and 6 as fallback), kohya env (5.5 GB) and
the fp32 SD weights in the HF cache (only kohya uses them) -- only if no LoRA retraining is needed.

## 2026-11-17 (7): Defaults set from the grid; overnight queue launched
- **Defaults now `delta_scale: 2.0`, `fitness: logit_margin`** in all task configs (= legacy code, closest to
  Table 2; Andrea did not object, "keep crunching"). Reversible: only runs after this point use it; the per-record
  `delta` field shows which. To be confirmed with Maryam (which code produced Table 2).
- CelebA classifier (ours): CelebA test 91.9% mean acc, **CelebA-HQ test 91.3%** (Smiling 93.7, Bangs 96.4,
  Eyeglasses 99.8) -> transfers to the HQ domain. Training 5 epochs x ~130 s.
- LoRA images after the classifier filter: pools 7857 / 1129 / 455 (smiling / bangs / glasses), 38 picked each;
  visually clean. Eyeglasses picks skew male + sunglasses (CelebA bias) -- may show up in what the GA finds.
- `scripts/overnight.sh`: waits for the CelebA pipeline, then round 1 = 5 seeds for every task x {fp, dp, dp-template}
  (+ seed checks for pizza/teddy, CelebA FP if seed validity >= 0.5), then FP and DP grow together to 15/30/50/100
  seeds (dp-template up to 15), with an FP-vs-arm analysis (CPU, diversity on) after each step. CIFAR-10 FP reuses
  the grid's logit_d2 run (identical settings). Output `runs/main/`, progress `runs/main/status.log`.

## 2026-11-17 (6): Phase 1 grid result (CIFAR-10 FP-TIG, 5 seeds x 4 configs, same latents)
No crash in 3.5 h of E-core-pinned running (vs. crashes every 1-25 min on all cores) -> supports the CPU hypothesis.

| config | low: fail | mean (median) it | high: fail | mean (median) it | GPU min |
|---|---|---|---|---|---|
| logit_d1 (default) | 4/5 | 105.4 (106) | 5/5 | 28.4 (22) | 61 |
| logit_d2 (= legacy code) | 5/5 | 93.4 (64) | 5/5 | 9.4 (10) | 48 |
| softmax_d1 (= paper text) | 5/5 | 108.2 (78) | 5/5 | 24.6 (20) | 62 |
| softmax_d2 | 5/5 | 106.6 (84) | 5/5 | 10.8 (12) | 54 |
| **paper FP** | 89.66% | 85.63 | 100% | 14.18 | |

- Seeds valid 5/5 everywhere (paper 87%). Seed 0 (deer) fails at iteration 1 in every config (guidance switch, entry (2)).
- **delta_scale:** high level, d2 needs fewer iterations than d1 for **all 8** non-trivial paired seeds (e.g. auto 17
  vs 82). Paper's 14.18 sits near d2 (9-11), far from d1 (25-28). Low level: no clear effect, all near the paper.
  -> evidence that the paper's numbers come from the legacy code (2x delta).
- **fitness:** logit vs softmax margin indistinguishable at n=5 (same failure criterion, only ranking differs).
- Caveat: 5 seeds; directional only. Waiting on Maryam to confirm which code produced Table 2.

## 2026-11-17 (5): CelebA-HQ replication prepared (runs after the grid)
Andrea asks Maryam for the original CelebA-HQ weights; meanwhile we replicate them so Phase 3 is not blocked.
If her weights arrive, prefer them (Table 2 comparability) and keep ours as a check.
- **LoRA recipe recovered** from the safetensors metadata of the authors' LoRAs: bmaltais/kohya_ss **v21.8.9**
  (commit ed4e3b02), rank 96 / alpha 48, AdamW8bit, lr 1e-4 (UNet) / 5e-5 (TE), cosine, 10% warmup, batch 2, fp16,
  noise offset 0.1, caption dropout 0.1, shuffle caption, 6 epochs, epoch-5 checkpoint used. Pizza/teddy: 38 images
  x 25 repeats, no regularisation; CIFAR-10: 37 x 25 per class + 925 reg. per class. **Captions = trigger phrase only**
  (ss_tag_frequency), not BLIP sentences as the doc says.
- kohya installed at that commit in `~/repos/kohya_ss`, conda env `kohya` (torch 2.0.1+cu118, xformers 0.0.21,
  bitsandbytes 0.41.1, diffusers 0.18.2, transformers 4.30.2; training deps only, no GUI).
- Data (in `~/data`, not in git): official CelebAMask-HQ zip (`liusq/CelebAMask-HQ`, 30k CelebA-HQ images +
  attribute annotations + mapping to CelebA ids; sha256 verified) and `flwrlabs/celeba` (aligned CelebA, official
  split 162770/19867/19962). `huggan/CelebA-faces-with-attributes` was rejected: **11 of its 132 parquet shards are
  truncated on the hub** (sha256 matches the hub, so not a local/CPU problem; deterministic on P- and E-cores).
- New code: `dptig/celeba_classifier.py` (prepare/train; ResNet-50 IMAGENET1K_V1, fc->40, Adam 1e-4 cosine, 5 epochs,
  AMP; eval on CelebA test and on CelebA-HQ images whose source is in the CelebA test split), `dptig/celeba_lora_data.py`
  (38 images/concept, target attribute present and the other two absent, no Blurry, source outside the test split,
  **classifier label-noise filter** p>0.9 / p<0.1: an unfiltered pick contained an "Eyeglasses" face without glasses),
  `scripts/train_celeba_lora.sh` (recovered hyperparameters), `dptig/seed_check.py` (seed validity per class, any task),
  classifier kind `celeba_resnet50`, `configs/celebahq.yaml` (Eq. 4 `target_logit`; Smiling=31, Bangs=5, Eyeglasses=15;
  FP prompts "A photo of <trigger>"; bounds = ImageNet configs).
  `scripts/celeba_replicate.sh` runs it all, idempotent, waits for the grid before using the GPU, pinned to E-cores.
- Tests: `tests/test_celeba.py` (pack/prepare round-trip, classifier kind, selection rules). 48 tests pass.
- **Open:** CelebA DP descriptors (paper: "attribute-specific constraints", not listed) -> pick with BLIP on generated
  seeds, confirm with co-authors; `delta_scale` in celebahq.yaml to follow the grid outcome.

## 2026-11-17 (4): Segfault in pure Python -> suspect CPU (i9-13900KF), grid pinned to E-cores
- After the tgate fix, logit_d1 crashed with `Fatal Python error: Segmentation fault` (faulthandler) inside
  `torch.nn.Module.named_modules` (pure Python, via diffusers `scale_lora_layers`) during a GA batch.
  Together with the empty-closure-cell NameError and the silent deaths: crashes at **different places**, all looking
  like memory corruption. A software bug would usually crash in the same place.
- Machine: **i9-13900KF** (Raptor Lake; known Vmin-shift degradation -> random crashes under load), board Z790 UD AX,
  **BIOS F6 (2023-07-24), predates Intel's fixes**. OS microcode is 0x133 (stops further degradation, cannot undo it).
  No EDAC counters, no access to kernel logs. **Hypothesis, not proven.**
- Test without root: grid relaunched pinned to the E-cores (`PIN="taskset -c 16-31" ./runs_grid.sh`; CPUs 0-15 are
  P-cores). If the crashes stop, that supports the CPU hypothesis. tgate patch kept regardless (bit-identical output).
- Launcher bug fixed: exit codes in attempts.log were always 0 (`$(date)` reset `$?`).
- **For Andrea:** consider a BIOS update (Gigabyte Z790 UD AX, latest with Intel 0x12B+ microcode and "Intel Default
  Settings") and a stress test (e.g. OCCT / y-cruncher / Prime95) to check whether the CPU is degraded.

## 2026-11-17 (3): Grid crashes, TGate fix, robust launcher
- First grid launch died early in every config (logit_d1 after 3 seeds, the others after 1). softmax_d1 died with
  `NameError: free variable 'self' referenced before assignment` inside `tgate/tgate_utils.py` (attention forward),
  at the first `seed_image` after a GA run. logit_d1/logit_d2 stopped with **no traceback** (exit code lost: the old
  launcher piped through grep/tee without pipefail; no access to kernel logs). Not reproducible on demand: 12 rounds of
  seed+3x25 batches ran clean, and a fresh logit_d2 2-seed run completed (seed 1: low F@80, high F@10).
- Cause (best explanation, not proven): tgate 0.1.1 re-wraps every `Attention.forward` in a new closure over `self`
  at every denoising step (module<->closure cycles); occasionally the closure cell is found empty.
- **Fix:** `dptig/tgate_patch.py`: one persistent bound-method forward per Attention module, per-step values stored as
  attributes, same `tgate_processor` and bookkeeping. On by default in `SDGenerator` (`patch_tgate=False` = upstream).
  `tests/test_tgate_patch_gpu.py`: **bit-identical** images vs upstream (seed image + 4-image batch), and checks the
  patched forward is installed. 43 tests pass. Seeds finished before the fix are kept (identical generator output).
- `runs_grid.sh` rewritten: full logs incl. tracebacks, `PYTHONFAULTHANDLER=1`, exit code per attempt in
  `runs/grid/attempts.log`, re-launches a config (resume) up to 3x until it has N records.
- Timing (measured, logit_d1): ~5.4 s per GA generation of 25 images; seed 1 (106+22 gens) 690 s, seed 2 (47+13) 326 s.
- Note: the silent deaths are still unexplained; if `attempts.log` shows non-zero exits with no traceback, suspect
  the OOM killer / GPU memory (23.5 of 24 GB in use during the GA).

## 2026-11-17 (2): First end-to-end CUDA run; Phase 1 grid started
- `dptig.run` CIFAR-10 FP, 1 seed: full path (SD fp16 variant + LoRA + TGate/DeepCache + VGG classifier + GA) runs
  on CUDA with no code changes. Seed 0 ('deer', valid seed) failed at **iteration 1 at both levels** (pred cat,
  margin about -20), 12 s total.
- Seed (guidance 3.5) and mutants (guidance 1.4) differ visibly even at delta=0.001: the guidance switch alone can
  flip the label. Same as legacy (`tig_sd_cifar10.py` l.133/163) and paper Sec. 4.1.1, so not a bug, but it inflates
  iteration-1 failures. **To watch:** fraction of seeds failing at iteration 1 vs paper FP (Iter. 85.63 low / 14.18 high).
- Phase 1 grid launched (`runs_grid.sh`, configs in `configs/grid/`): {logit,softmax}_margin x delta_scale {1,2},
  5 seeds each, output `runs/grid/` (gitignored). Seed 0 of logit_d1 reused from the run above.
  Rough estimate 3-4 h total (unmeasured; based on ~100 generations/seed at a few s each).

## 2026-11-17: New Linux GPU machine set up (RTX 4090, 24 GB)
- Env: miniforge at `~/miniforge3`, conda env `dptig` (Python 3.10), torch 2.3.1+cu121 (driver CUDA 13.2 OK), other
  pins from `requirements-dptig.txt`. `llama-cpp-python` not installed yet (only needed to regenerate prompts).
- 42 tests pass (1 skipped: needs `weights/`).
- **Configs changed:** `base_model` -> `stable-diffusion-v1-5/stable-diffusion-v1-5` (the `runwayml/` repo is gone
  from the hub; same weights). Legacy scripts under `evaluation_results/`/`experiments/` still name `runwayml/`, untouched.
- Base SD 1.5 smoke test on CUDA (fp16, no LoRA, no TGate): 25 images x 50 steps in 23 s (~0.9 s/image), peak 15.6 GB.
  Output looks right. dptig generator/LoRA/classifier path not run yet.
- **Blocked:** `weights/` (LoRAs, classifiers) not on this machine yet; Phase 1 starts once copied.

## 2026-11-15 (3): Resume notes written before moving to the GPU machine (superseded)
State: `main` pushed (7c903a3 + this entry). 42 tests pass in conda env `dptig` (run `python -m unittest discover -s tests`;
pytest is not installed). Dev Mac is for coding/tests only, no experiment runs. Follow `SETUP.md` on the new machine
(copy `weights/`, install `requirements-dptig.txt`; CUDA path untested, expect to fix small things).

Do next, in order:
1. **Phase 1:** CIFAR-10 FP-TIG, `--num-seeds 5`, time one seed (record it here), compare with paper Table 2 FP rows.
   Settle `search.delta_scale` (1.0 vs legacy 2.0) and `fitness` (`logit_margin` vs `softmax_margin`).
2. Run DP and `dp-template` with the same seeds; run `python -m dptig.analyze --fp ... --dp ... --diversity`
   on real output (first real-image test of the CLIP/ResNet extractors and of `analyze`, which is only
   unit-tested on synthetic records).
3. Review prompt diversity: only 40/9/3 distinct DP prompts (CIFAR-10/teddy/pizza); consider higher LLM temperature
   or more descriptors if the DP effect is weak.
4. **Waiting on people:** Maryam (CelebA-HQ classifier + LoRA, details/links for existing weights); co-authors
   (definition of one diversity score, see the Phase 4 entry; wording of `template_phrases` in `configs/`).
5. Remaining Phase 4: MTurk assets/analysis and label-preservation stats (need human data). Then Phase 3, Phase 5.

Unverified so far: anything running Stable Diffusion end-to-end on GPU; real Llama fallback behaviour is fine (0/300).

## 2026-11-15 (2): Phase 4 (partial), diversity metrics + statistics + comparison CLI
- `dptig/metrics.py`: Eq. 6 mean pairwise cosine distance; CLIP ViT-B/32 (HF `openai/clip-vit-base-patch32`, not
  open_clip, to avoid a new dependency) and ResNet-50 (ImageNet V1, fc removed -> 2048-d). `dptig/stats.py`: Fisher,
  Mann-Whitney + Cohen's d, paired t + d_z, Pearson/Spearman. `dptig/analyze.py`: `python -m dptig.analyze --fp DIR --dp DIR [--diversity]`.
- **Assumption (paper silent):** what one diversity "score" is. The paired t-test needs several per condition, so we
  draw k=30 random subsets of m=20 failure-inducing images (same index sets for both arms) and pair by subset. Confirm
  with co-authors; alternatives: per-latent GA population, or one score per run repeat.
- Paired t-test d is d_z (mean diff / SD diff); Mann-Whitney d is pooled-SD Cohen's d. Paper does not specify.
- Verified: 42 unit tests pass (metric properties, naive-loop equivalence, stats, analyze on synthetic records).
  Real CLIP/ResNet extractors smoke-tested on 6 random-noise images: CLIP 512-d, ResNet 2048-d, both load and run on CPU (weights downloaded, ResNet 98 MB). Scores are meaningless on noise; not yet run on real generated images.
- **Not done:** MTurk assets/analysis, label-preservation stats (needs human data), real-data run.

## 2026-11-15: Llama fallback rate measured from the pre-generated prompts (no new runs)
- From `prompts/*.jsonl` (100 each): **0 fallbacks** in all three tasks. First-attempt success: CIFAR-10 78/100
  (9 needed all 5 attempts but still passed), teddy 89/100, pizza 100/100. So the validator + retry works; CIFAR-10
  is the hard case (odd pairs such as "ship on the road").
- **Observation, to review:** few distinct prompts per task: CIFAR-10 40, teddy 9, pizza 3 (per-request seed changes
  sampling but T=0.5 gives near-identical text, esp. for 3 fixed descriptors). Low textual diversity may shrink the
  FP vs DP gap; consider higher temperature / more descriptors if the effect is weak in Phase 5.

## 2026-11-13 (4): Added the LLM-free `dp-template` arm  (commit 21b3d95)
- Prompt = `A photo of a <category> <phrase>`, same target x descriptor combinations as DP-TIG, no LLM, no cache.
  Selectable with `--method dp-template`; records are tagged `dp-template`.
- Motivation: V. Riccio's remark that the LLM step is just a combinatorial application of contextual information. This
  arm is the ablation that tests it (LLM vs. template).
- **My wording, please review:** `template_phrases` in `configs/` (cifar10: "in water" / "on grass" / "on road";
  teddy: "on a bed" / "on a table" / "on a chair"). The paper only gives bare keywords for these. Pizza uses the
  paper's phrases. The LLM arm is unaffected by these.
- Tests: arm is paired with FP/DP (same class/descriptor per latent index) and all prompts pass the validator. 32 tests pass.

## 2026-11-13 (3): Co-author clarifications (via chat, relayed)
- "Merged concept and style LoRA adapters" in Algorithm 1 = just the concept LoRA. No style LoRA is needed
  (no deviation to report).
- CIFAR-10 descriptors (water/grass/road) are sampled uniformly over all 10x3 combinations (Eq. 1), incl. odd pairs.
  Matches the implementation.
- LoRAs/classifiers were trained by Maryam; she should provide details/links. **Open:** do CelebA-HQ weights exist?
- Suggestion to drop the LLM framing in the paper (see entry 4 above).

## 2026-11-13 (2): Phase 2, DP-TIG prompt generation  (commit 6b8a394)
- `dptig/llm_prompt.py`: Fig. 3 instruction text; llama.cpp backend (Llama-3-8B-Instruct-32k Q4_K_M, T=0.5,
  top-p=0.95, per-request seed); constraint validation (starts "A photo of", <12 words, contains category and
  descriptor); retry with fresh sampling seed (max 5); JSONL cache keyed by (category, descriptor, seed);
  lazy model load (GPU box can run from the cache without the LLM).
- `DiversePromptProvider`: class per latent identical to FP's (paired arms); descriptor uniform, deterministic.
- `dptig/gen_prompts.py`: pre-generate prompts without a GPU. `dptig/descriptors.py`: BLIP caption -> ranked
  candidate terms (final shortlist is manual, as in the paper).
- **Choices where the paper is silent:** if the LLM fails all retries, a template prompt is used and flagged
  `llm_fallback: true` in the record. "Under 12 words" is read as <= 11. Pizza descriptors are shown to the LLM as the
  paper's phrases (on a plate / with pepperoni topping / as a slice of pizza); validation checks the keyword.
- **Not verified:** real Llama output quality / fallback rate (model + `llama-cpp-python` not installed yet).

## 2026-11-13 (1): Phase 0, `dptig/` package from the legacy scripts  (commit 6b8a394)
- Weights unpacked to `weights/` (gitignored): `lora/` (MNIST, SVHN, CIFAR-10, pizza, teddy), `classifiers/`
  (CIFAR-10, SVHN). Zips archived in `weights/archive/`. `GENAI_TIGS_WEIGHTS` overrides the location.
- Extracted from `experiments/*/tig_sd_*.py`: GA (`ga.py`), fitness, classifiers (+ exact legacy preprocessing),
  SD/LoRA/TGate wrapper, per-task runner with resume, YAML configs. Legacy code untouched.
- Runner also logs **rejected seeds** (needed for RQ1; the legacy scripts did not).
- **Legacy code vs. paper, defaults follow the paper unless noted (to settle in Phase 1):**
  1. Legacy effectively used delta = 2x (`init_perturbation` = 2x the extent); paper Alg. 1 uses 1x.
     Default 1x. `search.delta_scale: 2.0` reproduces legacy.
  2. Legacy fitness = margin on **raw logits**; paper Eq. 3 says softmax. Default `logit_margin` (matches code);
     `softmax_margin` follows the paper.
  3. Legacy never reset the perturbation step between seeds; we reset per seed (paper).
  4. Legacy `random.choice` was unseeded; class choice is now seeded per latent index.
- Verified: 13 unit tests (fitness equals the legacy function, GA behaviour incl. adaptive delta/clamping/
  determinism, end-to-end runner with fake generator/classifier, CIFAR-10 weights load into the copied VGGNet).
- **Not verified:** anything that needs Stable Diffusion (no GPU / diffusers on the dev machine).

## 2026-11-13 (3): MPS support, Llama smoke test, Mac timing  (commit after fd77450)
- Committed: device-independent RNG (CPU generator for latents/GA noise, so seeds match on CUDA/MPS/CPU; latents are
  NOT bit-identical to the legacy CUDA-generator scripts), configurable SD dtype, MPS sub-batching + attention slicing,
  `fallback_text` (grammatical template phrase if the LLM fails all retries), pinned deps, `prompts/*.jsonl` (100 each).
- Llama smoke test OK: Llama-3-8B-Instruct-32k Q4_K_M in `weights/llm/` loads, 1 prompt in ~6 s, first attempt, no fallback.
  Fallback rate over many prompts still unmeasured. NB `--llm-model` is relative to `weights/`.
- Mac (M-series, 32 GB, MPS) timing, CIFAR-10 FP-TIG, 1 seed: seed image ~10 s, but GA generations of 25 images took
  50-150 s per denoising step (swap ~19/20 GB used, probably memory pressure; unconfirmed). Not usable for real runs.
- **Decision:** no runs on the Mac. Experiments will be run on another machine (set up by Andrea).
- Setup for a new machine written up in `SETUP.md` (env, weights to copy, prompts, run commands). CUDA untested.
- Tests: 33 pass in conda env `dptig` (base python has no torch/diffusers).

## Open questions / next
- ~~Run FP-TIG on the other machine~~ done (GPU machine, entries from 2026-11-17).
- ~~Ask Maryam for her code/weights~~ received 2026-11-24 (entry (16)).
- **Proposed extension (2026-11-26, after the 100-seed queue): does FP vs DP hold with a modern generator?**
  Not a replacement for SD 1.5: the replication must stay on SD 1.5 + the paper's LoRAs to be comparable with
  Tables 2-3. Hardware check (RTX 4090 24 GB, 31 GB RAM): SD 3.5 Medium (2.5 B) fits as is; SD 3.5 Large (8 B) and
  Flux.1 (12 B) need fp8/NF4 weights and T5 offload; weights ~20-35 GB disk. Estimated (not measured) cost at 512x512
  vs SD 1.5's ~0.2 s/image: SD3.5-M / Flux-schnell 3-5x, SD3.5-L ~10x, Flux-dev 15-20x; one seed = ~5,000 images,
  so CelebA would go from ~20 min to hours per seed. Needed: (a) no concept LoRAs (modern models draw teddy/pizza
  without them; SD 1.5 LoRAs do not transfer), FP = plain fixed prompt, DP = same prompts + descriptors; (b) GA
  recalibration: 16-channel flow-matching latents, Flux-dev has no CFG, so delta bounds/divisors and seed/mutation
  guidance from entry (6) do not carry over; TGate does not support SD3/Flux (to be confirmed). Plan: SD 3.5 Medium
  (Flux-schnell as second), teddy + pizza, 30 seeds, short calibration grid first; ~2-4 days incl. setup. Licences:
  both gated on Hugging Face; Flux-dev non-commercial (fine for research).
- ~~Measure the Llama fallback rate~~ done 2026-11-15 (0/300).
- Phase 4: metrics/stats/CLI done; MTurk assets and analysis remain.

Not in the repo: the paper PDF (`docs/`, unpublished preprint).


---

# Moved from WORKLOG.md on 2026-12-02 (WORKLOG rewritten as a summary for review)

## (from WORKLOG) 3. Results at 30 seeds

Paper values: Table 2 (DP vs FP, 100 seeds). Ours: FP / DP / dp-paper. Iterations = mean over failing searches.
p-values: FP vs DP, FP vs dp-paper.

**RQ1 seed validity (% of seeds the classifier labels correctly)**
| Task | Paper DP / FP | Ours FP / DP / dp-paper | p |
|---|---|---|---|
| CIFAR-10 | 84 / 87 | 93 / 83 / 83 | 0.42 / 0.42 |
| Pizza | 85 / 73 | 77 / 60 / 83 | 0.27 / 0.75 |
| Teddy | 92 / 87 | 93 / **50** / 97 | **0.0004** / 1.0 |
| CelebA | 93 / 94 | 100 / 100 / 100 | 1 / 1 |

**RQ2 effectiveness (% of valid seeds with a failure), low level** (high level: 100% everywhere, CelebA paper 96 / 91)
| Task | Paper DP / FP | Ours FP / DP / dp-paper | p |
|---|---|---|---|
| CIFAR-10 | 92.9 / 89.7 | 89 / 88 / 84 | n.s. |
| Pizza | 88.2 / 97.3 | 100 / 100 / 100 | 1 |
| Teddy | 98.9 / 98.9 | 100 / 100 / 100 | 1 |
| CelebA | 18.3 / 24.7 | 57 / 67 / 67 | 0.60 |

**RQ3 iterations to first failure, low level** (high level: same directions, all n.s. except pizza dp-paper p=0.05)
| Task | Paper DP / FP | Ours FP / DP / dp-paper | p (d) |
|---|---|---|---|
| CIFAR-10 | 74.7 / 85.6 | 77.9 / 68.5 / 65.2 | 0.50 / 0.53 |
| Pizza | 123.3 / 83.6 | 66.1 / 56.9 / **121.1** | 0.83 / **0.009 (d=0.80)** |
| Teddy | 40.8 / 48.5 | 56.3 / 45.2 / 48.6 | 0.50 / 0.29 |
| CelebA | 8.8 / 18.2 | 125.6 / 127.2 / 140.8 | 0.94 / 0.60 |

**RQ6 diversity, Table-3 metric, ResNet-50, overall (low + high).** D at KMeans seed 0 (FP -> DP), then "DP > FP in
a/10 KMeans seeds, significant in b/10"
| Task | FP vs DP | FP vs dp-paper |
|---|---|---|
| CIFAR-10 | 0.93 -> 0.92, 1/10, 0/10 (high: 0.93 -> 0.82, 0/10) | 0.96 -> 0.97, 3/10, 0/10 |
| Pizza | 0.68 -> 0.73, 7/10, 1/10 | 0.60 -> 0.53, 6/10, 1/10 |
| Teddy | **0.72 -> 0.91, 9/10, 3/10** (low: 10/10, sig 5/10) | 0.88 -> 0.88, 8/10, 0/10 |
| CelebA | 0.92 -> 0.93, 9/10, 2/10 (low: 10/10, sig 5/10) | 0.93 -> 0.91, 0/10, 1/10 |

CLIP: the only robust effect is pizza dp-paper, low level (0.50 -> 0.75, significant in 10/10). Analysis files:
`runs/main/analysis/<task>_fp_vs_<arm>_n30_*.json` (newest per pair).

**What this says**
- **FP reproduces Table 2** on CIFAR-10, pizza and teddy (e.g. CIFAR-10 low 89% / 78 it vs 89.66% / 85.63). The
  baseline is sound; differences come from DP.
- **Neither DP setup reproduces "DP is as valid and more diverse".** Our DP is more diverse on teddy (and slightly
  on CelebA low) but loses seeds, significantly on teddy. Maryam's DP keeps its seeds but behaves like FP; it
  reproduces the paper's one large RQ3 effect (pizza, DP much slower: 121 vs 66 it; paper 123 vs 84).
- **RQ2 agrees** with the paper on CIFAR-10 / pizza / teddy (~100% everywhere).
- **CelebA does not match the paper's FP numbers**: we find failures far more often at the low level (57-67% vs
  18-25%) but need ~7x more iterations (126 vs 18). Most likely the GA differences above (clamping, step policy,
  unknown `celeb_sd_params`); not resolvable without that file.
- No significant result at 30 seeds is in the paper's favour except pizza RQ3 with dp-paper.

## (from WORKLOG) 3b. Results at 50 seeds (CIFAR-10, pizza, teddy; superseded by section 3c)

Same layout as section 3 (FP / DP / dp-paper; p: FP vs DP, FP vs dp-paper). Files:
`runs/main/analysis/<task>_fp_vs_<arm>_n50_*.json`, per-arm clustering `runs/main/analysis/<task>_t3_separate_n50.json`.

**RQ1 seed validity (%)**
| Task | Ours FP / DP / dp-paper | p |
|---|---|---|
| CIFAR-10 | 94 / 86 / 90 | 0.32 / 0.72 |
| Pizza | 78 / 58 / 86 | 0.053 / 0.44 |
| Teddy | 90 / **54** / 94 | **0.0001** / 0.72 |

**RQ2 effectiveness, low level (%)** (high level: 100% everywhere)
| Task | Ours FP / DP / dp-paper | p |
|---|---|---|
| CIFAR-10 | 91 / 88 / 87 | 0.73 / 0.52 |
| Pizza | 97 / 100 / 95 | 1 / 1 |
| Teddy | 100 / 100 / 100 | 1 / 1 |

**RQ3 iterations to first failure, low level**
| Task | Ours FP / DP / dp-paper | p (d) |
|---|---|---|
| CIFAR-10 | 72 / 63 / 60 | 0.36 / 0.25 |
| Pizza | 74 / 73 / **121** | 0.89 / **0.006 (d=0.70)** |
| Teddy | 54 / 34 / 38 | 0.09 (d=-0.45) / 0.055 (d=-0.33) |

High level: teddy DP and dp-paper are significantly *faster* than FP (p=0.047, d=-0.58; p=0.017, d=-0.29), the
opposite of the paper's direction; pizza dp-paper slower (p=0.07).

**RQ6 diversity, Table-3 metric, ResNet-50, overall.** Mean D over 10 KMeans seeds (FP -> arm), "arm > FP in a/10
seeds, significant (in either direction) in b/10". *Joint* = authors' procedure (KMeans on FP + arm pooled);
*per-arm* = each arm clustered on its own (`scripts/t3_separate.py`).
| Task / arm | Joint | Per-arm |
|---|---|---|
| CIFAR-10 DP | 0.95 -> 0.95, 3/10, 1/10 | 0.95 -> 0.95, 6/10, 0/10 |
| CIFAR-10 dp-paper | 0.96 -> 0.96, 6/10, 2/10 | 0.95 -> 0.95, 4/10, 0/10 |
| Pizza DP | 0.87 -> 0.84, 2/10, 1/10 | 0.85 -> 0.79, 0/10, 2/10 |
| Pizza dp-paper | **0.47 -> 0.71, 10/10, 10/10** | 0.85 -> 0.73, **0/10**, 1/10 |
| Teddy DP | 0.80 -> 0.87, 9/10, 2/10 | 0.86 -> 0.80, **0/10**, 0/10 |
| Teddy dp-paper | 0.86 -> 0.85, 3/10, 1/10 | 0.86 -> 0.88, 7/10, 2/10 |

CLIP, per-arm: the only case where DP is consistently higher is CIFAR-10 (DP 10/10, sig 1/10; dp-paper 10/10, sig
5/10, 0.94 -> 0.97). Pizza dp-paper joint CLIP (FP 0.71 -> 0.85, sig 8/10) also drops to 0.92 -> 0.86 per-arm.

**What this says**
- RQ1-RQ3 at 50 seeds confirm the 30-seed picture: our DP loses seeds (teddy, nearly pizza), dp-paper does not; RQ2
  ~100% in all arms; the only paper-direction RQ3 effect is pizza dp-paper (121 vs 74, paper 123 vs 84), now
  stronger; teddy goes the other way.
- **The one strong diversity result (pizza dp-paper, 10/10 significant) is an artefact of the joint clustering.** The
  same FP images score 0.87 when clustered with DP and 0.47 when clustered with dp-paper. dp-paper's style LoRA
  gives its images a distinct look, so the pooled KMeans partly separates the arms and FP lands in few clusters.
  Clustered separately, dp-paper is *less* diverse than FP (0.73 vs 0.85). Teddy DP's joint advantage also
  reverses per-arm. See issue 8.

## (from WORKLOG) Log 2026-11-26 .. 2026-12-02, entries (23)-(30)

- **2026-11-26** WORKLOG condensed to the current state for review; full history moved to
  `docs/worklog_history.md` (entries (1)-(22)). `scripts/queue_100.sh` running.
- **2026-11-27** 50-seed results for CIFAR-10, pizza and teddy (section 3b). Per-arm Table-3 clustering
  (`scripts/t3_separate.py`, CPU) shows the pizza dp-paper diversity effect is an artefact of the joint clustering
  (issue 8). CelebA at 50 running.
- **2026-11-27 (23)** Plan until 2026-12-02, `scripts/queue_weekend.sh` replaces `queue_100.sh` (stopped by hand;
  its CelebA dp-paper run to 50 was left to finish). Two additions:
  1. **New arm `dp-paper-nostyle`** (`configs/<task>_nostyle.yaml`): dp-paper prompts (same cache, same latents) on
     FP's weights (concept LoRA at 1.0, no style LoRA). Separates the prompt effect from the style-LoRA confound
     (issue 2). CIFAR-10 / pizza / teddy only (CelebA dp-paper has no style LoRA).
  2. **Pre-registered RQ6 test** (`scripts/div_perm.py`), fixed now, before the results it produces are read, and
     the only diversity test used to answer "is DP more diverse?" from here on. Primary: Eq. 6 (mean pairwise
     cosine distance), ResNet-50 V2 features of the classifier input, failure images of valid seeds, per level,
     each arm vs FP; two-sided permutation test on D_arm - D_FP (10k), 95% bootstrap CI over images; Holm per arm
     over all task x level tests. Secondary: same with CLIP. Replaces the paired t over overlapping subsamples
     (Eq. 6 above) and over the 6 K values (Table 3), whose samples are not independent (issue 1). (A smoke test on
     teddy was run while writing the script; phase 0 recomputes it unchanged.)
  - **Correction (RQ4/RQ5):** the MTurk study in Maryam's repo asked workers for the category / attributes of the
    paper's images, i.e. validity and label preservation. It says nothing about diversity, so it cannot support
    RQ6.
- **2026-11-27 (23b)** RQ4/RQ5 reanalysed from the raw MTurk answers (issue 9): CelebA high matches Table 2
  exactly; CelebA low and pizza DP do not (pizza label preservation 61.5 / 52.1% vs the paper's 85.3%); the raw
  answers for CIFAR-10, teddy and pizza FP are not in Maryam's repo.
- **2026-11-28 (24) Phase 0 done** (CelebA at 50 + pre-registered RQ6 test on all 50-seed data;
  [docs/auto_results.md](docs/auto_results.md)).
  - **CelebA at 50:** RQ1-RQ3 no difference in either arm (validity 98% everywhere; low-level effectiveness 71 / 71 /
    69%; iterations p >= 0.49). Per-arm Table-3 clustering: FP >= both DP arms, 0/10 significant.
  - **Pre-registered RQ6 test (Eq. 6, permutation, Holm over 8 task x level tests per arm):**
    - **Our DP: 0/16 significant** (ResNet primary and CLIP). All 8 ResNet differences are positive but small
      (+0.002 to +0.041) with CIs including 0. The clean DP arm is not measurably more diverse than FP on any task.
    - **dp-paper:** larger on ImageNet only (ResNet pizza +0.15 / +0.13, teddy +0.05 / +0.06; raw p 0.007-0.018),
      but **no primary (ResNet) test survives Holm** (smallest 0.054). Secondary CLIP: pizza low survives (Holm
      0.0096). Nothing on CIFAR-10 or CelebA, the two tasks where dp-paper's style LoRA is weak (CIFAR-10 0.3) or absent
      (CelebA).
    - Eq. 6 (pairwise spread) and per-arm Table-3 (cluster coverage) disagree on pizza dp-paper: more spread but
      fewer evenly filled clusters. Consistent with a style LoRA that adds a distinct look rather than variety.
  - Phase A next (dp-paper-nostyle, CIFAR-10 39/50 at 00:47) decides whether the ImageNet dp-paper effect is the
    prompts or the style LoRA.
- **2026-11-28 (25) Phase A done: dp-paper-nostyle at 50 (CIFAR-10, pizza, teddy). The dp-paper effects are the
  style LoRA, not the prompts.**
  - **Pizza:** Maryam's dp-paper prompts are word-for-word our DP prompts ("A photo of a pizza on a plate", 50/50
    seeds), so the no-style arm = our DP arm (same prompt, weights, latents) and reproduced it **bit-identically**
    (validity 58%, iterations 73, every diversity value; also a determinism check). On pizza, dp-paper vs DP
    differ only in the style LoRA, so **all of dp-paper's pizza effects come from the style LoRA**: the RQ3 slowdown
    (121 vs 74 it, p=0.006 -> 73, p=0.89), the RQ6 gain (ResNet +0.15 / +0.13 -> +0.02 / +0.02, p ~0.6; CLIP pizza
    low +0.083, Holm 0.0096 -> -0.006, p=0.57) and the higher seed validity (86% -> 58%).
  - **Teddy** (prompts differ from our DP, same as dp-paper): without the style LoRA (dp-paper's concept LoRA was at
    0.01, here 1.0) the ResNet gain shrinks from +0.05 / +0.06 (raw p 0.016 / 0.012) to +0.03 / +0.01 (p 0.26 /
    0.69), and seed validity falls to 64% (FP 90%, p=0.004), like our DP (54%). The faster search at the high level
    stays (7 -> 4 it, p=0.047), as in our DP.
  - **CIFAR-10:** nothing in either arm (all p >= 0.33).
  - **Pre-registered RQ6 test, dp-paper-nostyle: 0/12 significant** (ResNet and CLIP, raw p >= 0.26).
    Per-arm Table-3 clustering agrees: no-style never higher than FP on pizza or teddy ResNet (0/10, 1/10 seeds).
  - **So with FP's weights, no DP prompt variant (ours or Maryam's) is more diverse than FP on any task under the
    pre-registered test.** The only diversity, efficiency and validity differences in Maryam's DP runs come from the
    style LoRA (issue 2). Next: phase B (all arms to 100), started 07:29.
- **2026-11-29 (26) Phase B, CIFAR-10 at 100 seeds** (paper's N): the 50-seed picture holds. RQ1 validity FP 90% /
  DP 81% / dp-paper 86% (p=0.11 / 0.51); RQ2 low 94 / 91 / 91%; RQ3 low 69 / 61 / 54 it (p=0.38 / 0.066, both arms
  slightly faster, n.s.). Pre-registered RQ6 test: all 8 CIFAR-10 tests n.s. (raw p >= 0.30; differences <= 0.009,
  CIs within +-0.04). The paper's CIFAR-10 claims hold for effectiveness, not for diversity. Pizza to 100 running.
- **2026-11-30 (27) Phase B, pizza at 100 seeds.** Our DP: no difference from FP in anything (validity 77 / 65%,
  p=0.086; RQ3 75 / 71 it; RQ6 all 4 tests p >= 0.52, differences <= 0.008). dp-paper keeps its style-LoRA effects
  and they firm up: RQ3 slower at both levels (low 75 -> 120 it, p=6e-5; high 13 -> 19, p=0.0014); RQ6 ResNet +0.093 /
  +0.079 (raw p 0.006 / 0.024, Holm 0.050 / 0.12, primary still not significant after correction), CLIP low +0.061
  (Holm 0.0008). Since pizza dp-paper and our DP share every prompt (entry (25)), these are pure style-LoRA effects.
  Note: phase C will rerun pizza nostyle to 100, which is by construction identical to pizza DP at 100 (a second
  determinism check, ~5 GPU-h). Teddy to 100 running.
- **2026-11-30 (28) Phase B done: CIFAR-10, pizza, teddy at the paper's 100 seeds.**
  - **Teddy:** our DP loses seeds massively (validity 91 -> 57%, p=4e-8; descriptor furniture labelled instead of the
    bear, issue 4); dp-paper does not (93%). RQ2 100% everywhere; RQ3 both DP arms slightly faster (46 -> 32 / 36 it,
    p=0.053 / 0.097).
  - **Pre-registered RQ6 test at 100 seeds (Holm over the 6 tests at 100 + CelebA's 2 at 50, per arm):**
    - **Our DP: 0/12 significant.** Largest effect teddy low ResNet +0.034 (raw p=0.05, Holm 0.40).
    - **dp-paper: primary ResNet now significant in 3/6** (pizza low +0.093, Holm 0.038; teddy low +0.050, Holm
      0.013; teddy high +0.062, Holm 0.0008); CIFAR-10 nothing. CLIP: pizza low only.
  - So the only arm with a robust diversity gain is the one with the style LoRA. For pizza it is proven to be the
    LoRA (identical prompts, entry (25)); for teddy, the nostyle arm at 50 lost it (+0.03 / +0.01, n.s.), and phase C
    (nostyle to 100, running since 04:45) gives the same-N comparison. Then phase D (CelebA to 100).
- **2026-11-30 (29) Phase C done: dp-paper-nostyle at 100 seeds. The style-LoRA confound is confirmed on every task.**
  - **Pizza:** nostyle = our DP **record for record (100/100 identical)**, as predicted (same prompts and weights):
    the pipeline is deterministic, and dp-paper's pizza effects (RQ3 120 vs 75 it, p=6e-5; ResNet +0.093, Holm 0.038;
    CLIP +0.061, Holm 0.0008) are entirely the style LoRA.
  - **Teddy:** dp-paper's ResNet gain (+0.050 / +0.062, Holm 0.013 / 0.0008) shrinks to +0.026 / +0.018 without the
    style LoRA (Holm 0.67 / 1). Seed validity drops from 93% to 60% (FP 91%, p=4e-7). Her style LoRA (with the concept
    LoRA at 0.01) both adds diversity and protects validity; her prompts alone do neither.
  - **CIFAR-10:** no effect with or without the style LoRA.
  - **Pre-registered RQ6, dp-paper-nostyle at 100: 0/12 significant** (raw p >= 0.11).
  - Section 1 now has the bottom line. Phase D (CelebA fp / dp / dp-paper to 100) started 16:36, ~30 h.
- **2026-12-02 (30) Phase D done: CelebA at 100 seeds; queue_weekend finished (16:50).**
  - CelebA: no difference in anything. Validity 98 / 98 / 97%; low-level effectiveness 59 / 63 / 65% (p=0.66 /
    0.46); iterations 112 / 117 / 116 (p >= 0.79). Pre-registered RQ6: 0/8 significant (raw p >= 0.31); dp-paper,
    which has no style LoRA on CelebA, is if anything slightly *less* diverse (ResNet low -0.028, CLIP -0.013 / -0.010).
  - **Final tally, pre-registered RQ6 at 100 seeds:** our DP 0/16, dp-paper-nostyle 0/12, dp-paper 4/16 (ResNet
    pizza low, teddy low / high; CLIP pizza low), all four on ImageNet where it uses the style LoRA, all shown to
    vanish without it (entries (25), (29)). CelebA is a fourth task where dp-paper has no style LoRA and no effect.
  - Open (section 5): ask Maryam for the Table-2 RQ4/RQ5 script and the missing MTurk answers (issue 9); decide the
    framing (replication / negative result vs. style LoRA as the diversity mechanism). Optional SD 3.5 extension
    still not started.

## 2026-12-02: RQ6 primary metric corrected (moved here from the review WORKLOG discussion)
- The Eq. 6 test of entry (23) had been made primary against the 2026-11-24 decision to use Maryam's Table-3 cluster
  metric. Corrected: Table-3 joint cluster coverage is primary, tested with a permutation over image labels on fixed
  clusterings, averaged over 10 KMeans seeds, Holm (`scripts/t3_perm.py`, post hoc). Result at 100 seeds: 0
  significant after Holm in every arm; pizza dp-paper +0.29 (raw p 0.014, Holm 0.11), gone without the style LoRA.
- The per-arm clustering check of 2026-11-27 (`scripts/t3_separate.py`, issue 8 "joint-clustering artefact") was
  wrong as a coverage measure: KMeans fit on one arm's images makes coverage 1 by construction. Issue 8 is withdrawn;
  the joint metric is sound, only its statistics (paired t over K, single KMeans seed) are fragile.

### (31) 2026-12-04: fp-style control (FP prompt + dp-paper's style LoRA), pizza and teddy, 100 seeds
Runs: `scripts/queue_fpstyle.sh` (teddy 2026-12-02 17:48 -> 12-03 03:47; pizza -> 12-04 05:50), configs
`configs/imagenet_{pizza,teddy}_fpstyle.yaml` (`sd_for('fp')` verified equal to the original `sd_for('dp-paper')`).
Analysis: `scripts/t3_perm.py` with ref fp-style / arm dp-paper and ref fp / arm fp-style on both tasks (Holm over the
4 tests per feature). Results and reading in WORKLOG section 5: the style LoRA alone reproduces every dp-paper effect;
with it held fixed, DP prompts add no coverage on pizza and lower it on teddy. A teddy-only run of the same tests
(2026-12-03, `t3perm_*_teddy_n100.json`) gave identical raw p up to permutation noise.

### (32) 2026-12-04: CLIP zero-shot proxy of label preservation, all configurations, 100 seeds
`scripts/clip_proxy.py` (CLIP ViT-L/14, classifier-input view, E-cores). Agreement on failures: DP = FP everywhere;
FP+S < FP on teddy (Holm 0.014 / 0.007); pizza differences n.s. The proxy is more lenient than the human assessors
(CIFAR-10, teddy, pizza DP+S) and is reported in the paper as a label-preservation proxy only (RQ6, `tab:proxy`).
`paper_tables.py` now shows runs with fewer than 100 records as pending (a partial CIFAR-10 FP+S run had leaked into
`tab_variants`; the packaged zip was not affected).

### (33) 2026-12-05: CIFAR-10 FP+S and teddy FP+S concept-1.0 (c1), 100 seeds each
Queue `queue_draft.sh` done. CIFAR-10: style adapter has no diversity effect (ceiling). With CIFAR-10 added to the Holm
family, FP+S vs FP is significant in 0/12 tests (pizza low Holm 0.058). Teddy c1 (concept 1.0 + style 0.3) has LOWER
coverage than FP at the low step (Holm 0.015 ResNet, 0.031 CLIP) and no label loss: the teddy FP+S effect came from
dropping the concept adapter. Draft headline needs reframing; text not yet updated (WORKLOG section 5).

### (34) 2026-12-07: paper reframed (diversity vs label preservation), pizza concept-1.0 control queued
Andrea chose the reframing. Paper text and tables updated (FP+S_c1 column; pizza pending); two first-draft build errors
fixed (stale DP-TIG seed claim kept live; empty boxes in the clean build). `queue_pizza_c1.sh` started 15:00.


### (35) 2026-12-08: pizza concept-1.0 (c1) control, 100 seeds
Pizza c1 vs FP: coverage +0.23 CLIP low (Holm 0.044), -0.20 ResNet high (Holm 0.028), others n.s.; seeds, effectiveness,
iterations and CLIP label agreement = FP. The style adapter alone has no consistent diversity effect; the pizza seed
gain and slowdown of FP+S come from the reduced concept weight. Paper pending items for pizza replaced.

### (36) 2026-12-08: Maryam's `celeb_sd_params.py` received (finding 8 explained)
Step sizes equal ours within 1.2% (range from 1000 N(0,1) latents, init 2 x range/10^4 or /10^3; mutation step resets
to the init step after every improvement, so `LOW_SIZE`/`HIGH_SIZE` are never used; bounds unused because her clamp is
commented out). The CelebA mismatch with Table 2 comes from her stall policy (x0.75 instead of the paper's x2), which
freezes stalled searches: fewer failures at the low step, found in few iterations. Our runs follow the paper's Alg. 1;
no rerun needed for the revision's within-study comparisons.

### (37) 2026-12-09: CelebA check run with Maryam's CelebA GA (30 seeds)
x0.75 on stall + no clamp + her steps: low-step effectiveness 13% (Table 2: 18-25%; ours 57%, p=0.0009), high 73%
(ours 100%). Explains the effectiveness mismatch; Table 2's ~18 iterations are not reproduced (56 / 70). Not in the paper.

### (38) 2026-12-10: concept weight without style adapter (fp-clow), teddy and pizza, 100 seeds each
Concept LoRA alone at its +S weight (teddy 0.01, pizza 0.5). Coverage vs FP: higher in 7/8 task x level x feature cells
(Holm-significant: CLIP teddy low/high, pizza low ResNet/CLIP); FP+S vs fp-clow: no difference in any test. CLIP label
agreement drops on teddy as with FP+S. Confirms the paper's central claim: diversity and label loss both come from the
concept weight; the style adds nothing. Caveat: on pizza, fp-clow explains only part of FP+S's seed gain (85 vs 92 vs
77) and slowdown (95 vs 122 vs 75 low-step iterations); RQ4 wording to be refined after submission.

### (39) 2026-12-10: paper de-emphasises the LLM (Vincenzo), submission files updated
Framing: the prompt is one of two mechanisms that *deliver* variation (text vs weights); the LLM only writes the prompts.
Edited from Andrea's Overleaf export (`paper/overleaf_latest.zip` -> `paper/ol/`, originals in `paper/ol_orig/`, changed
files in `paper/ol_changed.zip`): abstract, introduction, background (LLM subsection hidden), approach (DP condensed,
"Varied prompt"), results (new RQ1 paragraph "How much of the prompt reaches the images" = CLIP descriptor test and
seed-image coverage of WORKLOG item 8; external-validity threat on the limited delivered variation), discussion 7.1,
conclusion, cover letter, highlights. Title kept as Andrea's: "Investigating Diversity Mechanisms in Diffusion-Based
Test Input Generation". Paper stays out of git.

