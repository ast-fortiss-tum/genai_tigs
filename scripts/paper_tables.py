"""LaTeX tables for the revised paper (option 2: prompt x style-adapter design), written from runs/main.
Usage: python scripts/paper_tables.py <paper_dir>. Writes tab_variants.tex, tab_coverage.tex (ResNet-50),
tab_coverage_clip.tex and tab_coverage_full.tex (appendix). CPU, seconds; reads the t3_perm JSONs, no recomputation.
Variants: FP = fp, DP = dp-paper-nostyle (CelebA: dp-paper, which has no adapter), FP+S = fp-style, DP+S = dp-paper,
DP-F3 = dp (the Fig.-3 instruction, appendix). Significance: Fisher (seeds, misclassifications), Mann-Whitney U
(iterations, non-failing searches counted at the 250-iteration budget), all vs FP; coverage: t3_perm permutation p,
Holm within each contrast and feature over the task x level tests shown."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats as st
M, OUT = Path("runs/main"), Path(sys.argv[1])
A = M / "analysis"
TASKS = [("cifar10", "CIFAR-10"), ("imagenet_pizza", "ImageNet (Pizza)"), ("imagenet_teddy", "ImageNet (Teddy)"),
         ("celebahq", "CelebA-HQ")]
VAR = {"FP": "fp", "DP": "dp-paper-nostyle", "FP+S": "fp-style", "DP+S": "dp-paper"}
PEND = r"\pend"


C1 = "FP+S$_{c1}$"          # control: style adapter with the concept adapter at weight 1 (ImageNet tasks only)


def arm(t, v):
    if v == C1:
        return "fp-style-c1" if t.startswith("imagenet") else None
    if t == "celebahq" and v == "DP":
        return "dp-paper"
    if t == "celebahq" and v in ("FP+S", "DP+S"):
        return None
    return VAR.get(v, v)


def recs(t, a):
    """First 100 records; [] (shown as pending) while a run is incomplete."""
    f = M / f"{t}_{a}" / "records.jsonl"
    r = [json.loads(l) for l in f.read_text().splitlines() if l.strip()][:100] if a and f.exists() else []
    return r if len(r) == 100 else []


def holm(ps):
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def mark(s, p):
    return s + (r"$^{\dagger}$" if p < 0.05 else "")


# ---------------- RQ2 / RQ3 table ----------------
def stats_of(R, F):
    n, ok = len(R), sum(r["seed_ok"] for r in R)
    nf, okf = len(F), sum(r["seed_ok"] for r in F)
    out = {"seeds": (100 * ok / n, st.fisher_exact([[ok, n - ok], [okf, nf - okf]])[1])}
    for lv in ("low", "high"):
        g = [r["runs"][lv] for r in R if r["seed_ok"]]
        gf = [r["runs"][lv] for r in F if r["seed_ok"]]
        k, kf = sum(x["failed"] for x in g), sum(x["failed"] for x in gf)
        it = [x["iterations"] if x["failed"] else 250 for x in g]
        itf = [x["iterations"] if x["failed"] else 250 for x in gf]
        out[lv] = dict(eff=(100 * k / len(g), k, st.fisher_exact([[k, len(g) - k], [kf, len(gf) - kf]])[1]),
                       it=(np.mean(it), st.mannwhitneyu(it, itf).pvalue if R is not F else 1.0))
    return out


def variants_table(vs, label, caption):
    L = [r"\begin{table*}[t]", r"\caption{" + caption + "}", r"\label{" + label + "}", r"\centering\scriptsize",
         r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{ll" + "c" * 3 * len(vs) + "}",
         r"\toprule", r"\multirow{2}{*}{\textbf{Task}} & \multirow{2}{*}{$\delta_{\textit{init}}$} & " +
         " & ".join(r"\multicolumn{%d}{c}{\textbf{%s}}" % (len(vs), h) for h in ("\\% Seeds", "\\% Misclass. (\\#)", "Iter.")) + r" \\",
         " ".join(r"\cmidrule(lr){%d-%d}" % (3 + i * len(vs), 2 + (i + 1) * len(vs)) for i in range(3)),
         "&& " + " & ".join([r"\textbf{%s}" % v for v in vs] * 3) + r" \\", r"\midrule"]
    for t, name in TASKS:
        F = recs(t, "fp")
        S = {v: (stats_of(recs(t, arm(t, v)), F) if recs(t, arm(t, v)) else None) for v in vs}
        for li, lv in enumerate(("low", "high")):
            row = [r"\multirow{2}{*}{%s}" % name if li == 0 else "", lv.capitalize()]
            for v in vs:
                s = S[v]
                row.append((r"\multirow{2}{*}{%s}" % mark(f"{s['seeds'][0]:.0f}", s["seeds"][1]) if li == 0 else "") if s
                           else ((r"\multirow{2}{*}{%s}" % PEND if li == 0 else "") if arm(t, v) else "--"))
            for v in vs:
                s = S[v]
                row.append(mark(f"{s[lv]['eff'][0]:.1f} ({s[lv]['eff'][1]})", s[lv]["eff"][2]) if s else (PEND if arm(t, v) else "--"))
            for v in vs:
                s = S[v]
                row.append(mark(f"{s[lv]['it'][0]:.1f}", s[lv]["it"][1]) if s else (PEND if arm(t, v) else "--"))
            L.append(" & ".join(row) + r" \\")
        L.append(r"\midrule" if t != "celebahq" else r"\bottomrule")
    L += [r"\end{tabular}}", r"\end{table*}"]
    return "\n".join(L) + "\n"


# ---------------- coverage tables ----------------
def load(f):
    p = A / f
    return json.load(open(p))["results"] if p.exists() else []


main = load("t3perm_n100.json")
# pizza + teddy computed first (2026-12-04), CIFAR-10 after its fp-style run (2026-12-05); Holm below is over all tasks
fs_fp = load("t3perm_fpstyle_vs_fp_n100.json") + load("t3perm_fpstyle_vs_fp_cifar10_n100.json")
dps_fs = load("t3perm_dppaper_vs_fpstyle_n100.json") + load("t3perm_dppaper_vs_fpstyle_cifar10_n100.json")
c1_fp = load("t3perm_fpstylec1_vs_fp_teddy_n100.json") + load("t3perm_fpstylec1_vs_fp_pizza_n100.json")
PENDING = {(C1 + " vs FP", "imagenet_pizza")} if not (A / "t3perm_fpstylec1_vs_fp_pizza_n100.json").exists() else set()
CONTRASTS = [  # name, description, list of (task, result)
    ("DP vs FP", "prompt, no adapter",
     [r for r in main if (r["arm"] == "dp-paper-nostyle") or (r["arm"] == "dp-paper" and r["task"] == "celebahq")]),
    ("FP+S vs FP", "adapter, fixed prompt", fs_fp),
    (C1 + " vs FP", "style, concept weight 1", c1_fp),
    ("DP+S vs FP+S", "prompt, with adapter", dps_fs),
    ("DP+S vs FP", "both", [r for r in main if r["arm"] == "dp-paper" and r["task"] != "celebahq"]),
    ("DP-F3 vs FP", "Fig.-3 instruction, no adapter", [r for r in main if r["arm"] == "dp"]),
]
for _, _, R in CONTRASTS:
    for en in ("resnet50", "clip"):
        sub = [r for r in R if r["feature"] == en]
        for r, ph in zip(sub, holm([r["p"] for r in sub])):
            r["ph"] = ph


def cell(R, t, lv, en, full=False, name=""):
    x = [r for r in R if r["task"] == t and r["level"] == lv and r["feature"] == en]
    if not x:
        return PEND if (name, t) in PENDING else "--"
    r = x[0]
    s = (f"{r['D_fp']:.2f}$\\to${r['D_arm']:.2f}" if full else f"{r['diff']:+.2f}".replace("-0.00", "+0.00"))
    s = (r"\textbf{%s}" % s) if r["ph"] < 0.05 else s
    return s + (f" ({r['ph']:.2g})" if not full else f" ({r['p']:.2g}/{r['ph']:.2g})")


def cov_table(en, ncon, label, caption, full=False, star=True):
    C = CONTRASTS[:ncon]
    L = [r"\begin{table*}[t]" if star else r"\begin{table}[t]", r"\caption{" + caption + "}", r"\label{" + label + "}",
         r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{ll" + "c" * len(C) + "}", r"\toprule",
         r"\textbf{Task} & $\delta_{\textit{init}}$ & " + " & ".join(r"\makecell{\textbf{%s}\\(%s)}" % (n, d) for n, d, _ in C) + r" \\", r"\midrule"]
    for t, name in TASKS:
        for li, lv in enumerate(("low", "high")):
            L.append(" & ".join([r"\multirow{2}{*}{%s}" % name if li == 0 else "", lv.capitalize()] +
                                [cell(R, t, lv, en, full, n) for n, _, R in C]) + r" \\")
        L.append(r"\midrule" if t != "celebahq" else r"\bottomrule")
    L += [r"\end{tabular}}", r"\end{table*}" if star else r"\end{table}"]
    return "\n".join(L) + "\n"


cap_v = (r"Seed generation (RQ$_2$), effectiveness and efficiency (RQ$_3$) of the four control configurations, 100 initial "
         r"latent vectors per task, the same latent vectors in every configuration. FP: fixed prompt; DP: LLM-generated "
         r"target--descriptor prompt; +S: style adapter merged with the concept adapter. Iter.: mean iterations to the first "
         r"misclassification, searches without one counted at the budget (250). $^{\dagger}$: different from FP, "
         r"$p<0.05$ (Fisher's exact test for seeds and misclassifications, Mann--Whitney U for iterations). "
         r"FP+S$_{c1}$: control configuration, the style adapter with the concept adapter at full weight (ImageNet tasks). "
         r"--: configuration not run (no style adapter exists for CelebA-HQ).")
cap_c = (r"Effect of the control mechanisms on the diversity of misclassification-inducing inputs (RQ$_1$), ResNet-50 "
         r"features: difference in joint cluster coverage $\Delta D$ = $D$(second) $-$ $D$(first), with the Holm-adjusted "
         r"permutation $p$-value in brackets; \textbf{bold}: $p_{\textit{Holm}}<0.05$. Each column fits the clusters on "
         r"the inputs of the two configurations it compares. FP+S$_{c1}$: style adapter with the concept adapter at full "
         r"weight (ImageNet tasks). --: configuration not run (no style adapter exists for CelebA-HQ).")
OUT.joinpath("tab_variants.tex").write_text(variants_table(["FP", "DP", "FP+S", "DP+S", C1], "tab:variants", cap_v))
OUT.joinpath("tab_coverage.tex").write_text(cov_table("resnet50", 5, "tab:coverage", cap_c))
OUT.joinpath("tab_coverage_clip.tex").write_text(cov_table("clip", 5, "tab:coverage_clip", cap_c.replace("ResNet-50", "CLIP ViT-B/32").replace("(RQ$_1$)", "(RQ$_1$, secondary feature space)")))
OUT.joinpath("tab_coverage_full.tex").write_text(
    cov_table("resnet50", 6, "tab:coverage_full", r"Joint cluster coverage $D$ of both configurations ($D_{\textit{first}}\to D_{\textit{second}}$, ResNet-50) with raw / Holm-adjusted permutation $p$-values, including the alternative LLM instruction of \autoref{fig:prompt_generation} (DP-F3).", full=True)
    + cov_table("clip", 6, "tab:coverage_full_clip", r"As \autoref{tab:coverage_full}, CLIP ViT-B/32 features.", full=True))
print("ok")


# ---------------- Eq. 6 (secondary, appendix) ----------------
E = {}
for t, _ in TASKS:
    f = A / f"{t}_divperm_n100.json"
    if f.exists():
        for k, r in json.load(open(f))["results"].items():
            a, lv, en = k.split("|")
            E[(t, a, lv, en)] = dict(r)
EARMS = [("DP vs FP", "dp-paper-nostyle"), ("DP+S vs FP", "dp-paper"), ("DP-F3 vs FP", "dp")]
for _, a in EARMS:
    for en in ("resnet50", "clip"):
        ks = [k for k in E if k[1] == a and k[3] == en]
        for k, ph in zip(ks, holm([E[k]["p"] for k in ks])):
            E[k]["ph"] = ph
L = [r"\begin{table*}[t]", r"\caption{Mean pairwise cosine distance (\autoref{eq:diversity}) of the misclassification-inducing inputs, difference to FP with 95\% bootstrap confidence interval and Holm-adjusted permutation $p$-value; \textbf{bold}: $p_{\textit{Holm}}<0.05$. CelebA-HQ: DP = the LLM prompts without adapter (no style adapter exists). FP+S was not evaluated with this metric.}",
     r"\label{tab:eq6}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
     r"\begin{tabular}{ll" + "c" * 6 + "}", r"\toprule",
     r"& & \multicolumn{3}{c}{\textbf{ResNet-50}} & \multicolumn{3}{c}{\textbf{CLIP ViT-B/32}} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"\textbf{Task} & $\delta_{\textit{init}}$ & " + " & ".join([r"\textbf{%s}" % n for n, _ in EARMS] * 2) + r" \\", r"\midrule"]
for t, name in TASKS:
    for li, lv in enumerate(("low", "high")):
        row = [r"\multirow{2}{*}{%s}" % name if li == 0 else "", lv.capitalize()]
        for en in ("resnet50", "clip"):
            for _, a in EARMS:
                aa = "dp-paper" if (t == "celebahq" and a == "dp-paper-nostyle") else a
                r = E.get((t, aa, lv, en))
                if r is None or (t == "celebahq" and a == "dp-paper"):
                    row.append("--"); continue
                c = f"{r['diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] ({r['ph']:.2g})"
                row.append(r"\textbf{%s}" % c if r["ph"] < 0.05 else c)
        L.append(" & ".join(row) + r" \\")
    L.append(r"\midrule" if t != "celebahq" else r"\bottomrule")
L += [r"\end{tabular}}", r"\end{table*}"]
OUT.joinpath("tab_eq6.tex").write_text("\n".join(L) + "\n")
# ---------------- CLIP zero-shot proxy of label preservation (scripts/clip_proxy.py) ----------------
f = A / "clip_proxy_n100.json"
if f.exists():
    C = json.load(open(f))
    SUM = C["summary"]
    PH = {(r["task"], r["a"], r["level"]): r.get("p_holm", r["p"]) for r in C["tests"] if r["b"] == "fp"}
    PV = ["FP", "DP", "FP+S", "DP+S", C1]
    L = [r"\begin{table}[t]",
         r"\caption{Automated proxy of label preservation (RQ$_6$): \% of seeds and of misclassification-inducing inputs "
         r"to which zero-shot CLIP ViT-L/14 assigns the expected label (\# agreeing / \# inputs). $^{\dagger}$: different "
         r"from FP, Fisher's exact test, Holm-adjusted $p<0.05$ within each configuration over the task $\times$ "
         r"perturbation-step tests. FP+S$_{c1}$: style adapter with the concept adapter at full weight. --: configuration not run.}",
         r"\label{tab:proxy}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{ll" + "r" * len(PV) + "}", r"\toprule",
         r"\textbf{Task} & \textbf{Inputs} & " + " & ".join(r"\textbf{%s}" % v for v in PV) + r" \\", r"\midrule"]
    for t, name in TASKS:
        for li, lv in enumerate(("seed", "low", "high")):
            row = [name if li == 0 else "",
                   {"seed": "Seeds", "low": r"Low $\delta$", "high": r"High $\delta$"}[lv]]
            for v in PV:
                a = arm(t, v)
                s = SUM.get(t, {}).get(a, {}).get(lv) if a else None
                if a is None:
                    row.append("--")
                elif s is None:
                    row.append(PEND)
                else:
                    c = f"{s['rate']:.1f} ({s['agree']}/{s['n']})"
                    p = PH.get((t, a, lv), 1.0) if v != "FP" and lv != "seed" else 1.0
                    row.append(mark(c, p))
            L.append(" & ".join(row) + r" \\")
        L.append(r"\midrule" if t != "celebahq" else r"\bottomrule")
    L += [r"\end{tabular}", r"\end{table}"]
    OUT.joinpath("tab_proxy.tex").write_text("\n".join(L) + "\n")
    print("proxy ok")
# colour hooks for the change-tracked build
for f in ("tab_variants.tex", "tab_coverage.tex", "tab_coverage_clip.tex", "tab_coverage_full.tex", "tab_eq6.tex",
          "tab_proxy.tex"):
    q = OUT / f
    if q.exists():
        q.write_text(q.read_text().replace("\\centering\\scriptsize", "\\centering\\scriptsize\\newtablecolor"))
print("eq6 ok")
