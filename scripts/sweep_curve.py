"""Concept-weight sweep curve (WORKLOG section 5 item 11): FP with the concept LoRA at weight w, no style adapter.

Per task (teddy, pizza) and weight w in {1.0 = fp, 0.75, 0.5, 0.25, 0.1, 0.01}, where available
(fp-clow is 0.01 for teddy and 0.5 for pizza; pizza has no cw050 run):
  coverage    t3_perm diff vs FP (Table-3 metric, ResNet-50 V2 and CLIP), with p (uncorrected), per level;
              optionally the iteration>=2 sensitivity (T3_MIN_ITER=2 runs, if present);
  label       CLIP ViT-L/14 zero-shot top-1 agreement with the expected class (scripts/clip_proxy.py), per level;
  search      valid seeds, iteration-1 failures (% of valid seeds), median iterations, distinct predicted classes.
Inputs: runs/main/analysis/t3perm_{cw,fpclow}_vs_fp_<t>_n100.json, clip_proxy_sweep_n100.json, records.jsonl.
Output: runs/main/analysis/sweep_curve.{json,md,png}.  Usage (repo root): python scripts/sweep_curve.py"""
import json
from pathlib import Path
import numpy as np

A, M = Path("runs/main/analysis"), Path("runs/main")
N = 100
WEIGHTS = {"imagenet_teddy": {"fp": 1.0, "fp-cw075": .75, "fp-cw050": .5, "fp-cw025": .25, "fp-cw010": .1, "fp-clow": .01},
           "imagenet_pizza": {"fp": 1.0, "fp-cw075": .75, "fp-clow": .5, "fp-cw025": .25, "fp-cw010": .1},
           "cifar10": {"fp": 1.0, "fp-clow": .7, "fp-cw035": .35, "fp-cw010": .1}}   # CIFAR-10 added 2026-12-30
SHORT = {"imagenet_teddy": "teddy", "imagenet_pizza": "pizza", "cifar10": "cifar10"}


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def t3(task, miniter=False):
    out = {}
    names = ([f"t3perm_sweep_miniter2_{SHORT[task]}_n100.json"] if miniter else
             [f"t3perm_cw_vs_fp_{SHORT[task]}_n100.json", f"t3perm_fpclow_vs_fp_{SHORT[task]}_n100.json"])
    for n in names:
        d = load(A / n)
        for r in (d or {}).get("results", []):
            if r["task"] == task:
                out[(r["arm"], r["level"], r["feature"])] = r
    return out


clip = (load(A / "clip_proxy_dec30_n100.json") or load(A / "clip_proxy_dec15_n100.json")
        or load(A / "clip_proxy_sweep_n100.json"))["summary"]
rows = []
for task, ws in WEIGHTS.items():
    cov, cov2 = t3(task), t3(task, True)
    for arm, w in ws.items():
        recs = [json.loads(l) for l in (M / f"{task}_{arm}" / "records.jsonl").read_text().splitlines() if l.strip()][:N]
        ok = [r for r in recs if r["seed_ok"]]
        row = dict(task=SHORT[task], arm=arm, weight=w, seeds=len(recs), valid=len(ok))
        for lv in ("low", "high"):
            f = [r["runs"][lv] for r in ok if lv in r["runs"] and r["runs"][lv]["failed"]]
            it = [x["iterations"] for x in f]
            row[lv] = dict(fail=len(f), iter1_pct=100 * sum(i == 1 for i in it) / max(1, len(ok)),
                           median_iter=float(np.median(it)) if it else None, classes=len({x["pred"] for x in f}),
                           label_pct=clip.get(task, {}).get(arm, {}).get(lv, {}).get("rate"))
            for feat in ("resnet50", "clip"):
                for tag, src in (("", cov), ("_it2", cov2)):
                    r = src.get((arm, lv, feat))
                    row[lv][f"cov_{feat}{tag}"] = (0.0, None) if arm == "fp" and not tag else \
                        ((round(r["diff"], 4), r["p"]) if r else None)
        rows.append(row)

A.joinpath("sweep_curve.json").write_text(json.dumps(rows, indent=1))


def fmt(c):
    return "-" if c is None else f"{c[0]:+.3f}" + ("" if c[1] is None else f" ({c[1]:.3g})")


md = ["| task | w | valid | level | cov ResNet (p) | cov CLIP (p) | cov ResNet it>=2 (p) | CLIP label % | it-1 % | median it | classes |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    for lv in ("low", "high"):
        x = r[lv]
        lab = "-" if x["label_pct"] is None else f"{x['label_pct']:.1f}"
        md.append(f"| {r['task']} | {r['weight']} | {r['valid']}/{r['seeds']} | {lv} | {fmt(x['cov_resnet50'])} | "
                  f"{fmt(x['cov_clip'])} | {fmt(x['cov_resnet50_it2'])} | {lab} | "
                  f"{x['iter1_pct']:.0f} | {x['median_iter']} | {x['classes']} |")
A.joinpath("sweep_curve.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"teddy": "#257de0", "pizza": "#f47230", "cifar10": "#00b894"}   # categorical slots 1-3 in fixed order
LS = {"low": "-", "high": "--"}
panels = [("coverage diff vs FP (ResNet-50)", lambda x: (x["cov_resnet50"] or (None,))[0]),
          ("CLIP label agreement (%)", lambda x: x["label_pct"]),
          ("iteration-1 failures (% of valid seeds)", lambda x: x["iter1_pct"])]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
for ax, (title, get) in zip(axs, panels):
    for t in ("teddy", "pizza", "cifar10"):
        for lv in ("low", "high"):
            pts = sorted((r["weight"], get(r[lv])) for r in rows if r["task"] == t and get(r[lv]) is not None)
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, LS[lv], color=COL[t], lw=2, marker="o", ms=5, label=f"{t} {lv}")
    ax.set_xscale("log"); ax.set_xticks([.01, .1, .25, .5, 1]); ax.set_xticklabels(["0.01", "0.1", "0.25", "0.5", "1"])
    ax.minorticks_off()
    ax.invert_xaxis(); ax.set_xlabel("concept LoRA weight"); ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=.25, lw=.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].axhline(0, color="#888", lw=.8)
axs[0].legend(frameon=False, fontsize=8)
fig.savefig(A / "sweep_curve.png", dpi=150)
print("wrote", A / "sweep_curve.png")
