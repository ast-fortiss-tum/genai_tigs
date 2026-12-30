"""RQ6 primary test (WORKLOG, 2026-12-02): the paper's Table-3 metric with a permutation test.

Metric (Maryam's compute_diversity_*.py, Andrea's decision of 2026-11-24): KMeans(K, n_init=10, random_state=s) on
the union of FP_low, FP_high, ARM_low, ARM_high features (ResNet-50 V2 raw / CLIP L2, classifier-input view);
per group D_K = coverage x normalised entropy; D = mean over K = 2, 4, ..., 12.
Test: statistic T = mean over 10 KMeans seeds of (D_arm - D_fp) for one level. Null: the clusterings are fixed
(they do not depend on the labels); the FP / arm labels of that level's images are permuted (group sizes kept),
the same permutation applied to all 10 clusterings; 5,000 permutations, two-sided. Holm per arm and feature space
over all task x level tests. POST HOC: chosen on 2026-12-02 after the Table-3 means were seen (WORKLOG section 2).

Usage (repo root, CPU): python scripts/t3_perm.py <N> <out.json> [ref_arm] [arm1,arm2] [task1,task2]
(defaults: ref fp, arms dp,dp-paper,dp-paper-nostyle, all 4 tasks; "fp"/"arm" below = ref / compared arm)
Sensitivity (WORKLOG item 11, 2026-12-15): T3_MIN_ITER=2 keeps only failures found at iteration >= 2 in every group
(drops the iteration-1 failures, i.e. seeds that were already near the boundary). Default 1 = all failures (paper).
Modern DMs (2026-12-30): T3_RUNS=runs/modern, ref flux_fp, arm flux_dp (directories runs/modern/<task>_<model>_<arm>)."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.cluster import KMeans
from dptig.metrics import ClipExtractor, ResNetExtractor, K_LIST, load_images, paper_view

N, out = int(sys.argv[1]), sys.argv[2]
REF = sys.argv[3] if len(sys.argv) > 3 else "fp"
M = Path(os.environ.get("T3_RUNS", "runs/main"))   # T3_RUNS=runs/modern, arms <model>_<arm> (e.g. flux_fp, flux_dp)
TASKS = {"cifar10": "cifar10", "imagenet_pizza": "imagenet", "imagenet_teddy": "imagenet", "celebahq": "celeba"}
ARMS = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("dp", "dp-paper", "dp-paper-nostyle")
if len(sys.argv) > 5:
    TASKS = {t: TASKS[t] for t in sys.argv[5].split(",")}
LEVELS, SEEDS, NPERM = ("low", "high"), range(10), 5000
MIN_ITER = int(os.environ.get("T3_MIN_ITER", "1"))
# T3_EXCLUDE=<file>: one failure-image path per line to leave out (e.g. CLIP-flagged noise images, 2026-12-30)
EXCL = set(Path(os.environ["T3_EXCLUDE"]).read_text().split()) if os.environ.get("T3_EXCLUDE") else set()


def recs(t, a):
    f = M / f"{t}_{a}" / "records.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def files(t, a, n, lv):
    return [M / f"{t}_{a}" / r["runs"][lv]["file"] for r in recs(t, a)[:n]
            if r["seed_ok"] and lv in r["runs"] and r["runs"][lv]["failed"]
            and r["runs"][lv].get("iterations", MIN_ITER) >= MIN_ITER
            and str(M / f"{t}_{a}" / r["runs"][lv]["file"]) not in EXCL]


def D(lab_rows, mask):
    """lab_rows: (n_kmeans_seeds, n_K, n_images) labels; mask: images of one group -> mean over K of cov x ent, per seed."""
    res = np.zeros(lab_rows.shape[0])
    for ki, k in enumerate(K_LIST):
        l = lab_rows[:, ki, :][:, mask]
        c = np.stack([np.bincount(row, minlength=k) for row in l]).astype(float)
        p = c / c.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1) / np.log2(k)
        res += (c > 0).sum(1) / k * ent
    return res / len(K_LIST)


def holm(ps):
    order, outp, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        outp[i] = run
    return outp


exts = (("resnet50", ResNetExtractor("cpu", "IMAGENET1K_V2"), False), ("clip", ClipExtractor("cpu"), True))
results, rng = [], np.random.default_rng(0)
for t, view in TASKS.items():
    cache = {}
    for a in ARMS:
        n = min(N, len(recs(t, REF)), len(recs(t, a)))
        if n < N:
            continue
        for en, ext, l2 in exts:
            def feats(arm, lv):
                key = (en, arm, lv)
                if key not in cache:
                    z = ext([paper_view(i, view) for i in load_images(files(t, arm, n, lv))]).astype(np.float32)
                    cache[key] = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9) if l2 else z
                return cache[key]
            groups = [("fp", "low"), ("fp", "high"), ("arm", "low"), ("arm", "high")]
            Z = [feats(REF if g == "fp" else a, lv) for g, lv in groups]
            gid = np.concatenate([np.full(len(z), i) for i, z in enumerate(Z)])
            z = np.vstack(Z)
            lab = np.stack([np.stack([KMeans(n_clusters=k, n_init=10, random_state=s).fit(z).labels_ for k in K_LIST])
                            for s in SEEDS])                              # (seeds, K, images)
            for li, lv in enumerate(LEVELS):
                i_fp, i_arm = np.where(gid == li)[0], np.where(gid == 2 + li)[0]
                pool, na = np.concatenate([i_arm, i_fp]), len(i_arm)
                sub = lab[:, :, pool]                                        # restrict to this level's images
                is_arm = np.zeros(len(pool), bool); is_arm[:na] = True
                d_arm, d_fp = D(sub, is_arm), D(sub, ~is_arm)
                obs = float(np.mean(d_arm - d_fp))
                null = np.empty(NPERM)
                for k in range(NPERM):
                    m = np.zeros(len(pool), bool); m[rng.choice(len(pool), na, replace=False)] = True
                    null[k] = np.mean(D(sub, m) - D(sub, ~m))
                p = float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (NPERM + 1))
                results.append(dict(task=t, ref=REF, arm=a, level=lv, feature=en, n_seeds=n, n_fp=len(i_fp), n_arm=na,
                                    D_fp=float(d_fp.mean()), D_arm=float(d_arm.mean()), diff=obs,
                                    arm_higher_seeds=int((d_arm > d_fp).sum()), p=p))
                print(f"{t:15s} {a:17s} {lv:4s} {en:8s} FP {d_fp.mean():.3f} arm {d_arm.mean():.3f} "
                      f"diff {obs:+.3f} higher {int((d_arm > d_fp).sum())}/10 p={p:.4f}", flush=True)
for a in ARMS:
    for en in ("resnet50", "clip"):
        R = [r for r in results if r["arm"] == a and r["feature"] == en]
        for r, ph in zip(R, holm([r["p"] for r in R])):
            r["p_holm"] = ph
json.dump(dict(N=N, ref=REF, min_iter=MIN_ITER, excluded=len(EXCL), method=__doc__, results=results), open(out, "w"), indent=1)
