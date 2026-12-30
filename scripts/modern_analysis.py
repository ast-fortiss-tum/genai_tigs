"""Modern-DM pilot analysis (WORKLOG section 5 items 9 and 11): FLUX.1-schnell and SD 3.5 Large Turbo vs SD 1.5.

Per model x task x arm (FP / DP), over the run records:
  seeds      valid seeds in the run, plus seed validity on 100 latents from the smoke test (runs/modern/smoke/);
  failures   failure rate per level over valid seeds, iteration-1 failures, median iterations, distinct predicted classes;
  noise      CLIP ViT-L/14 zero-shot, 2-way: "noise" prompts vs "photo of <class>" prompts; a failure image is noise
             when the noise side wins. Validated against the visual labels of the FLUX low-level failures (2026-12-11);
  label      CLIP ViT-L/14 1000-way ImageNet zero-shot: top-1 = expected class (same head as scripts/clip_proxy.py);
  descriptor DP only: CLIP 3-way among "a photo of a <class> <phrase>" for the task's three descriptors; recovered when
             the record's descriptor wins (chance 33%). Control: FP images of the same seed index scored against the
             descriptor DP used for that index (what an image ignoring the prompt gets);
  dispersion mean pairwise cosine distance of ResNet-50 (V1, penultimate) features, DP vs FP, per level, with a
             two-sided permutation p (5,000 label permutations). Coverage needs more than 10 seeds (scale-up).
SD 1.5 is included for reference (runs/main/<task>_{fp,dp}, first N_SD seeds; prompt-only DP, same prompts per index).
Scale-up rule (Andrea 2026-12-14): >= 80% valid seeds, <= 20% noise failures, descriptor recovery clearly above chance.

Usage (repo root, CPU, E-cores): taskset -c 16-31 python scripts/modern_analysis.py [out.json] [N_SD=100]"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import torch
import yaml
from scipy import stats as st
from dptig.metrics import ResNetExtractor, load_images, paper_view

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/modern/analysis/modern_analysis.json")
N_SD = int(sys.argv[2]) if len(sys.argv) > 2 else 100
MODEL = "openai/clip-vit-large-patch14"
TASKS = ("imagenet_teddy", "imagenet_pizza")
MODELS = {"sd15": None, "flux": "flux", "sd35": "sd35"}
TEMPLATES = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.",
             "a {} in a video game.", "art of the {}.", "a photo of the small {}."]
NOISE = ["random noise.", "a noisy static pattern.", "an abstract texture of colorful pixels.", "television static."]
PILOT = 10                 # visual noise labels exist for the 10 pilot seeds only (n = 0..9)
VISUAL_NOISE = {("flux", "imagenet_teddy", "fp", n) for n in (1, 6, 7, 8)} | {("flux", "imagenet_teddy", "dp", 7)}

torch.set_num_threads(14)
from transformers import CLIPModel, CLIPProcessor
clip = CLIPModel.from_pretrained(MODEL).eval()
proc = CLIPProcessor.from_pretrained(MODEL)
resnet = ResNetExtractor("cpu")


@torch.no_grad()
def temb(prompts):
    z = clip.get_text_features(**proc(text=prompts, return_tensors="pt", padding=True))
    return z / z.norm(dim=-1, keepdim=True)


@torch.no_grad()
def iemb(imgs):
    z = []
    for i in range(0, len(imgs), 32):
        x = proc(images=[im.convert("RGB") for im in imgs[i:i + 32]], return_tensors="pt")["pixel_values"]
        z.append(clip.get_image_features(pixel_values=x))
    z = torch.cat(z)
    return z / z.norm(dim=-1, keepdim=True)


import torchvision
NAMES = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
_cache = Path("runs/main/analysis/clip_proxy/head_imagenet.pt")
if _cache.exists():
    IMNET = torch.load(_cache)
else:
    z = torch.cat([temb([tp.format(n) for tp in TEMPLATES]).mean(0, keepdim=True) for n in NAMES])
    IMNET = z / z.norm(dim=-1, keepdim=True)


def task_cfg(task):
    c = yaml.safe_load(open(f"configs/modern/{task}_flux.yaml"))["classes"][0]
    return c["label"], c["name"], c["descriptors"], c.get("template_phrases") or c.get("descriptor_phrases")


def run_dir(model, task, arm):
    return Path(f"runs/main/{task}_{arm}") if model == "sd15" else Path(f"runs/modern/{task}_{model}_{arm}")


def records(model, task, arm):
    f = run_dir(model, task, arm) / "records.jsonl"
    rs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return rs[:N_SD] if model == "sd15" else rs


def images(model, task, arm, rs):
    d, out = run_dir(model, task, arm), []
    for r in rs:
        if not r["seed_ok"]:
            continue
        s = sorted((d / "seeds").glob(f"seed_{r['n']}_X*.png"))
        out.append((r["n"], "seed", s[0], r))
        for lv in ("low", "high"):
            x = r["runs"].get(lv)
            if x and x["failed"]:
                out.append((r["n"], lv, d / x["file"], r))
    return out


def mean_pdist(f):
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    s = f @ f.T
    n = len(f)
    return float((1 - s)[np.triu_indices(n, 1)].mean()) if n > 1 else float("nan")


def perm_disp(fa, fb, k=5000, seed=0):
    obs = mean_pdist(fa) - mean_pdist(fb)
    allf, na, rng, c = np.concatenate([fa, fb]), len(fa), np.random.default_rng(seed), 0
    for _ in range(k):
        i = rng.permutation(len(allf))
        c += abs(mean_pdist(allf[i[:na]]) - mean_pdist(allf[i[na:]])) >= abs(obs) - 1e-12
    return obs, (c + 1) / (k + 1)


res, noise_check = {}, []
for task in TASKS:
    label, name, descs, phrases = task_cfg(task)
    dhead = temb([f"a photo of a {name} {phrases[d]}." for d in descs])
    nhead = torch.stack([temb(NOISE).mean(0), temb([f"a photo of a {name}.", f"a photo of the {name}."]).mean(0)])
    nhead = nhead / nhead.norm(dim=-1, keepdim=True)
    for model in MODELS:
        per_arm, feats, dp_desc = {}, {}, {}
        for arm in ("dp", "fp"):                   # dp first: its descriptors are the FP control's targets
            rs = records(model, task, arm)
            if not rs:
                continue
            its = images(model, task, arm, rs)
            pil = load_images([p for _, _, p, _ in its])
            z = iemb([paper_view(im, "imagenet") for im in pil])
            top1 = (100 * z @ IMNET.T).argmax(1).tolist()
            is_noise = ((100 * z @ nhead.T).softmax(1)[:, 0] > 0.5).tolist()
            dwin = (z @ dhead.T).argmax(1).tolist()
            fr = resnet([im.convert("RGB") for im in pil])
            if arm == "dp":
                dp_desc = {r["n"]: r["descriptor"] for r in rs}
            a = dict(seeds=len(rs), valid=sum(r["seed_ok"] for r in rs))
            sm = Path(f"runs/modern/smoke/{task}_{model}.json")
            if sm.exists():
                a["smoke_valid"] = json.loads(sm.read_text())["arms"][arm]["valid"]
            for lv in ("seed", "low", "high"):
                idx = [i for i, it in enumerate(its) if it[1] == lv]
                g = dict(n=len(idx), label_agree=sum(top1[i] == label for i in idx))
                if lv != "seed":
                    it_ = [its[i][3]["runs"][lv]["iterations"] for i in idx]
                    g.update(fail_rate=len(idx) / max(1, a["valid"]), iter1=sum(v == 1 for v in it_),
                             median_iter=float(np.median(it_)) if it_ else None,
                             classes=len({its[i][3]["runs"][lv]["pred"] for i in idx}),
                             noise=sum(is_noise[i] for i in idx))
                    for i in idx:
                        if model in ("flux", "sd35") or lv == "low":
                            vis = ((model, task, arm, its[i][0]) in VISUAL_NOISE
                                   if model == "flux" and lv == "low" and its[i][0] < PILOT else None)
                            noise_check.append(dict(model=model, task=task, arm=arm, n=its[i][0], level=lv,
                                                    clip_noise=bool(is_noise[i]), visual_noise=vis))
                tgt = [(i, dp_desc.get(its[i][0])) for i in idx]
                tgt = [(i, d) for i, d in tgt if d in descs]
                if tgt:
                    g["desc_n"] = len(tgt)
                    g["desc_recovered"] = sum(dwin[i] == descs.index(d) for i, d in tgt)
                a[lv] = g
                feats[(arm, lv)] = fr[idx]
            per_arm[arm] = a
        disp = {}
        for lv in ("seed", "low", "high"):
            if ("dp", lv) in feats and ("fp", lv) in feats and len(feats[("dp", lv)]) > 2 and len(feats[("fp", lv)]) > 2:
                d, p = perm_disp(feats[("dp", lv)], feats[("fp", lv)])
                disp[lv] = dict(dp=mean_pdist(feats[("dp", lv)]), fp=mean_pdist(feats[("fp", lv)]), diff=d, p=p)
        res.setdefault(task, {})[model] = dict(arms=per_arm, dispersion_dp_vs_fp=disp)
        print(task, model, json.dumps(per_arm), json.dumps(disp), flush=True)

# scale-up rule per modern model, pooled over tasks and arms
rule = {}
for model in ("flux", "sd35"):
    sv = sn = fl = nz = dr = dn = 0
    for task in TASKS:
        for arm, a in res[task][model]["arms"].items():
            sv += a.get("smoke_valid", 0); sn += 100 if "smoke_valid" in a else 0
            for lv in ("low", "high"):
                fl += a[lv]["n"]; nz += a[lv]["noise"]
            if arm == "dp":
                for lv in ("seed", "low", "high"):
                    dr += a[lv].get("desc_recovered", 0); dn += a[lv].get("desc_n", 0)
    rule[model] = dict(valid_pct=100 * sv / max(1, sn), noise_pct=100 * nz / max(1, fl),
                       desc_recovery_pct=100 * dr / max(1, dn), desc_n=dn,
                       desc_binom_p=st.binomtest(dr, dn, 1 / 3, alternative="greater").pvalue if dn else None)
    rule[model]["passes"] = bool(rule[model]["valid_pct"] >= 80 and rule[model]["noise_pct"] <= 20
                                 and rule[model]["desc_recovery_pct"] >= 50 and (rule[model]["desc_binom_p"] or 1) < 0.01)
vis = [c for c in noise_check if c["visual_noise"] is not None]
agree = sum(c["clip_noise"] == c["visual_noise"] for c in vis)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(dict(clip=MODEL, n_sd15=N_SD, results=res, scaleup_rule=rule,
                               noise_validation=dict(n=len(vis), agree=agree,
                                                     visual_noise=sum(c["visual_noise"] for c in vis),
                                                     clip_noise=sum(c["clip_noise"] for c in vis)),
                               noise_check=noise_check), indent=1))
print("noise check vs visual labels (FLUX low):", agree, "/", len(vis))
print(json.dumps(rule, indent=1))
