"""Automated validity / label-preservation proxy (WORKLOG plan of 2026-12-04, option b): zero-shot CLIP agreement with
the expected label, for the seed image and the misclassification-inducing images of every configuration.

Model: CLIP ViT-L/14 (openai/clip-vit-large-patch14), deliberately not the ViT-B/32 used as a diversity feature space.
Images: the classifier-input view (dptig.metrics.paper_view), i.e. what the classifier under test saw.
Zero-shot heads (text embeddings averaged over templates, L2-normalised):
  cifar10  : 10 classes, the 7 ImageNet templates recommended by Radford et al.; agree = top-1 is the expected class.
  imagenet : 1000 classes (torchvision ImageNet names), same templates; agree = top-1 (top-5 also stored).
  celeba   : binary per target attribute (Bangs 5, Eyeglasses 15, Smiling 31), attribute present vs absent prompts;
             agree = present scores higher than absent.
Comparisons: Fisher's exact test on agreement counts per task x level, Holm within each contrast over task x level.
Per-image results are cached in runs/main/analysis/clip_proxy/<task>_<arm>.json (recomputed when the run grows).

Usage (repo root, CPU, E-cores): taskset -c 16-31 python scripts/clip_proxy.py [N=100] [out.json]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import torch
from scipy import stats as st
from dptig.metrics import load_images, paper_view

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"runs/main/analysis/clip_proxy_n{N}.json")
M = Path("runs/main")
CACHE = M / "analysis" / "clip_proxy"
MODEL = "openai/clip-vit-large-patch14"
TASKS = {"cifar10": "cifar10", "imagenet_pizza": "imagenet", "imagenet_teddy": "imagenet", "celebahq": "celeba"}
ARMS = ("fp", "dp-paper-nostyle", "fp-style", "dp-paper", "dp", "fp-style-c1", "fp-clow",
        "fp-cw075", "fp-cw050", "fp-cw035", "fp-cw025", "fp-cw010",   # concept-weight sweep (WORKLOG items 6, 11)
        "fp-g14", "fp-style-g14", "fp-clow-g14", "dp-g14")   # single guidance 1.4 for seeds and mutants (item 11)
# paper name -> arm, per task (CelebA has no style adapter: DP = dp-paper there)
VAR = {"FP": "fp", "DP": "dp-paper-nostyle", "FP+S": "fp-style", "DP+S": "dp-paper", "DP-F3": "dp",
       "FP+S(c1)": "fp-style-c1", "FP(clow)": "fp-clow",   # FP(clow): concept adapter alone at the +S weight
       **{f"FP(cw0.{w[1:]})": f"fp-cw{w}" for w in ("075", "050", "035", "025", "010")},   # concept adapter alone
       "FP@1.4": "fp-g14", "FP+S@1.4": "fp-style-g14", "FP(clow)@1.4": "fp-clow-g14", "DP-F3@1.4": "dp-g14"}
CONTRASTS = [("DP", "FP"), ("FP+S", "FP"), ("DP+S", "FP+S"), ("DP+S", "FP"), ("DP-F3", "FP"), ("FP+S(c1)", "FP"),
             ("FP(clow)", "FP"), ("FP+S", "FP(clow)")] + [(f"FP(cw0.{w[1:]})", "FP") for w in ("075", "050", "035", "025", "010")] \
    + [("FP+S@1.4", "FP@1.4"), ("FP(clow)@1.4", "FP@1.4"), ("DP-F3@1.4", "FP@1.4"), ("FP+S@1.4", "FP(clow)@1.4"),
       ("FP@1.4", "FP"), ("FP+S@1.4", "FP+S")]
LEVELS = ("seed", "low", "high")
CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TEMPLATES = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.",
             "a {} in a video game.", "art of the {}.", "a photo of the small {}."]
CELEBA = {5: ("a photo of a person with bangs.", "a photo of a person with a fringe.",
              "a photo of a person without bangs.", "a photo of a person with a bare forehead."),
          15: ("a photo of a person wearing eyeglasses.", "a photo of a person wearing glasses.",
               "a photo of a person without eyeglasses.", "a photo of a person not wearing glasses."),
          31: ("a photo of a smiling person.", "a photo of a person smiling.",
               "a photo of a person with a neutral expression.", "a photo of a person who is not smiling.")}


def arm_of(t, v):
    if t == "celebahq":
        return {"FP": "fp", "DP": "dp-paper", "DP-F3": "dp"}.get(v)
    if (v == "FP+S(c1)" or v.endswith("@1.4")) and not t.startswith("imagenet"):
        return None      # FP(clow) and the sweep exist for CIFAR-10 too since 2026-12-14; missing runs are skipped
    return VAR[v]


def recs(t, a):
    f = M / f"{t}_{a}" / "records.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()][:N] if f.exists() else []


def items(t, a):
    """(key, level, path, expected) for the seed image and each failure image of the first N records."""
    out = []
    for r in recs(t, a):
        if not r["seed_ok"]:
            continue
        s = sorted((M / f"{t}_{a}" / "seeds").glob(f"seed_{r['n']}_X*.png"))
        assert len(s) == 1, (t, a, r["n"], s)
        out.append((f"{r['n']}/seed", "seed", s[0], r["expected"]))
        for lv in ("low", "high"):
            x = r["runs"].get(lv)
            if x and x["failed"]:
                out.append((f"{r['n']}/{lv}", lv, M / f"{t}_{a}" / x["file"], r["expected"]))
    return out


torch.set_num_threads(14)        # E-cores 16-31 are shared with the GPU job's feeder thread: do not oversubscribe
from transformers import CLIPModel, CLIPProcessor
model = CLIPModel.from_pretrained(MODEL).eval()
proc = CLIPProcessor.from_pretrained(MODEL)


@torch.no_grad()
def text_emb(prompts):
    z = []
    for i in range(0, len(prompts), 256):
        x = proc(text=prompts[i:i + 256], return_tensors="pt", padding=True)
        z.append(model.get_text_features(**x))
    z = torch.cat(z)
    return z / z.norm(dim=-1, keepdim=True)


@torch.no_grad()
def image_emb(imgs):
    z = []
    for i in range(0, len(imgs), 32):
        x = proc(images=[im.convert("RGB") for im in imgs[i:i + 32]], return_tensors="pt")["pixel_values"]
        z.append(model.get_image_features(pixel_values=x))
    z = torch.cat(z)
    return z / z.norm(dim=-1, keepdim=True)


def class_head(names, tag):
    f = CACHE / f"head_{tag}.pt"
    if f.exists():
        return torch.load(f)
    CACHE.mkdir(parents=True, exist_ok=True)
    z = text_emb([tp.format(n) for n in names for tp in TEMPLATES]).view(len(names), len(TEMPLATES), -1).mean(1)
    w = z / z.norm(dim=-1, keepdim=True)
    torch.save(w, f)
    print("text head", tag, tuple(w.shape), flush=True)
    return w


_heads = {}


def head(view):
    if view not in _heads:
        if view == "cifar10":
            _heads[view] = class_head(CIFAR, "cifar10")
        elif view == "imagenet":
            import torchvision
            _heads[view] = class_head(torchvision.models.ResNet50_Weights.IMAGENET1K_V2.meta["categories"], "imagenet")
        else:
            h = {}
            for attr, p in CELEBA.items():
                pos, neg = text_emb(list(p[:2])).mean(0), text_emb(list(p[2:])).mean(0)
                h[attr] = torch.stack([pos / pos.norm(), neg / neg.norm()])
            _heads[view] = h
    return _heads[view]


def score(t, view, a):
    its = items(t, a)
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / f"{t}_{a}.json"
    if cf.exists():
        c = json.loads(cf.read_text())
        if c["model"] == MODEL and sorted(c["images"]) == sorted(k for k, *_ in its):
            return c["images"]
    z = image_emb([paper_view(im, view) for im in load_images([p for _, _, p, _ in its])])
    res = {}
    for (k, lv, p, e), zi in zip(its, z):
        if view == "celeba":
            lg = 100.0 * head(view)[e] @ zi
            pr = lg.softmax(0)
            res[k] = dict(level=lv, file=str(p), agree=bool(pr[0] > pr[1]), p_expected=float(pr[0]))
        else:
            lg = 100.0 * head(view) @ zi
            pr, top = lg.softmax(0), lg.topk(5).indices.tolist()
            res[k] = dict(level=lv, file=str(p), agree=top[0] == e, top5=e in top, top1=top[0], p_expected=float(pr[e]))
    cf.write_text(json.dumps(dict(model=MODEL, images=res)))
    return res


def holm(ps):
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


summary, skipped = {}, []
for t, view in TASKS.items():
    for a in ARMS:
        if len(recs(t, a)) < N:
            if (M / f"{t}_{a}").exists():
                skipped.append(f"{t}_{a} ({len(recs(t, a))}/{N})")
            continue
        res = score(t, view, a)
        for lv in LEVELS:
            g = [v for v in res.values() if v["level"] == lv]
            k = sum(v["agree"] for v in g)
            d = dict(n=len(g), agree=k, rate=100 * k / len(g) if g else None)
            if view != "celeba":
                d["top5"] = sum(v["top5"] for v in g)
            summary.setdefault(t, {}).setdefault(a, {})[lv] = d
        print(t, a, {lv: (summary[t][a][lv]["agree"], summary[t][a][lv]["n"]) for lv in LEVELS}, flush=True)

tests = []
for va, vb in CONTRASTS:
    rows = []
    for t in TASKS:
        a, b = arm_of(t, va), arm_of(t, vb)
        if not a or not b or a not in summary.get(t, {}) or b not in summary.get(t, {}):
            continue
        for lv in LEVELS:
            x, y = summary[t][a][lv], summary[t][b][lv]
            p = st.fisher_exact([[x["agree"], x["n"] - x["agree"]], [y["agree"], y["n"] - y["agree"]]])[1]
            rows.append(dict(contrast=f"{va} vs {vb}", task=t, level=lv, a=a, b=b, rate_a=x["rate"], rate_b=y["rate"],
                             p=p))
    fail = [r for r in rows if r["level"] != "seed"]       # Holm over task x {low, high}; seeds reported raw
    for r, h in zip(fail, holm([r["p"] for r in fail]) if fail else []):
        r["p_holm"] = h
    tests += rows

OUT.write_text(json.dumps(dict(model=MODEL, n=N, summary=summary, tests=tests, skipped=skipped), indent=1))
print("skipped (incomplete):", skipped)
for r in tests:
    if r["level"] != "seed":
        print(f"{r['contrast']:16s} {r['task']:15s} {r['level']:4s} {r['rate_a']:6.1f} vs {r['rate_b']:6.1f}  "
              f"p={r['p']:.3g} holm={r['p_holm']:.3g}")
print("CLIP_PROXY DONE", OUT)
