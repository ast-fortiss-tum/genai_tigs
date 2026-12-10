"""Modern-DM pilot, stage 0 (WORKLOG 2026-12-10): seed validity on N latents (FP and DP prompts), timing of one
search batch (25 mutants), and a contact sheet of the first 16 seeds per arm. Run in the dptig-modern env:
    python scripts/modern_smoke.py configs/modern/imagenet_teddy_flux.yaml [N=100]
Output: runs/modern/smoke/<task>_<model>.json and _<arm>.png"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, ".")
from dptig.config import load_config
from dptig.generator import pick_device
from dptig.generator_modern import ModernGenerator
from dptig.classifiers import load_classifier
from dptig.llm_prompt import build_prompt_generator
from dptig.prompts import make_provider

cfg_path, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
cfg = load_config(cfg_path); dev = pick_device()
model = cfg.sd["kind"].split("-")[0]
out = Path("runs/modern/smoke"); out.mkdir(parents=True, exist_ok=True)
t0 = time.time(); gen = ModernGenerator(cfg.sd, dev); clf = load_classifier(cfg.classifier, dev)
res = dict(config=cfg_path, load_s=round(time.time() - t0, 1), arms={})
print(f"loaded in {res['load_s']} s; GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
for arm in ("fp", "dp"):
    pg = build_prompt_generator(cfg.llm, Path(f"prompts/{cfg.name}_dp.jsonl")) if arm == "dp" else None
    prov = make_provider(arm, cfg, pg)
    ok, thumbs, prompts, t_img = 0, [], set(), []
    for n in range(N):
        sp = prov.get(n); prompts.add(sp.prompt)
        t = time.time(); img = gen.seed_image(sp.prompt, gen.latent(cfg.base_seed + n)); t_img.append(time.time() - t)
        good = int(np.argmax(clf.scores([img])[0])) == sp.expected_label
        ok += good
        if n < 16:
            thumbs.append(img.resize((192, 192)))
    sheet = Image.new("RGB", (4 * 192, 4 * 192))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % 4) * 192, (i // 4) * 192))
    sheet.save(out / f"{cfg.name}_{model}_{arm}.png")
    z = gen.latent(0).repeat(25, 1, 1, 1) + 0.01 * torch.randn(25, *gen.latent(0).shape[1:], device=dev, dtype=gen.dtype)
    torch.cuda.synchronize(); t = time.time(); gen.batch(sp.prompt, z); torch.cuda.synchronize()
    res["arms"][arm] = dict(valid=ok, n=N, distinct_prompts=len(prompts), s_per_seed_image=round(float(np.median(t_img[1:])), 3),
                            s_per_batch25=round(time.time() - t, 2), peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    print(cfg.name, model, arm, res["arms"][arm], flush=True)
(out / f"{cfg.name}_{model}.json").write_text(json.dumps(res, indent=1))
