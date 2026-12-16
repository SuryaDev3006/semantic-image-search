"""Turn research/results/*.json into paper/generated.tex (macros + tables) and paper/fig_*.pdf,
so the paper never drifts from the data.

    uv run python paper/make_assets.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parent.parent / "research" / "results"
LANG = {"en": "English", "hi": "Hindi", "te": "Telugu", "hinglish": "Hinglish", "tenglish": "Tenglish", "all": "All"}
NAME = {"B0": "Bzero", "B1": "Bone", "S1": "Sone", "S2": "Stwo", "S3": "Sthree", "S4": "Sfour", "S5": "Sfive", "S6": "Ssix"}
LABEL = {
    "B0": "B0 raw $\\rightarrow$ CLIP",
    "B1": "B1 raw $\\rightarrow$ M-CLIP",
    "S1": "S1 rewrite $\\rightarrow$ CLIP",
    "S2": "S2 rewrite + hard filters",
    "S3": "S3 rewrite + soft filters",
    "S4": "S4 rewrite + boost $\\rightarrow$ CLIP",
    "S5": "S5 rewrite $\\rightarrow$ M-CLIP",
    "S6": "S6 rewrite + boost $\\rightarrow$ M-CLIP",
}


PAPER = Path(__file__).parent
# Validated categorical palette (light mode); color follows the system, never its position.
COLOR = {"B0": "#257de0", "B1": "#f47230", "S1": "#00b894", "S2": "#f2a600", "S3": "#ee7fac", "S4": "#008a17", "S5": "#6a4ce2", "S6": "#ec4647"}
PLAIN = {"B0": "B0 raw → CLIP", "B1": "B1 raw → M-CLIP", "S1": "S1 rewrite → CLIP", "S2": "S2 rewrite + hard filters", "S3": "S3 rewrite + soft filters", "S4": "S4 rewrite + boost → CLIP", "S5": "S5 rewrite → M-CLIP", "S6": "S6 rewrite + boost → M-CLIP"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK2, "pdf.fonttype": 42,
})


def figures(test, tune):
    groups = [*test["langs"], "all"]
    systems = list(test["systems"])

    # 1. Recall@10 by query language, every system, 95% CI whiskers.
    fig, ax = plt.subplots(figsize=(7, 2.8))
    width = 0.8 / len(systems)
    for si, s in enumerate(systems):
        xs = [gi + (si - (len(systems) - 1) / 2) * width for gi in range(len(groups))]
        mean = [test["results"][s][g]["recall@10"][0] for g in groups]
        lo = [m - test["results"][s][g]["recall@10"][1] for m, g in zip(mean, groups)]
        hi = [test["results"][s][g]["recall@10"][2] - m for m, g in zip(mean, groups)]
        ax.bar(xs, mean, width * 0.9, color=COLOR[s], label=PLAIN[s], zorder=2)
        ax.errorbar(xs, mean, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=0, zorder=3)
    ax.set_xticks(range(len(groups)), [LANG[g] for g in groups])
    ax.set_ylabel("Recall@10")
    ax.legend(ncol=4, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.savefig(PAPER / "fig_recall_by_lang.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. Improvement path: the system step by step, all queries vs Indic-script queries.
    steps = [
        ("B0", "Baseline\n(B0)"),
        ("S1", "+ LLM\nrewrite\n(S1)"),
        ("S2", "+ hard\nfilters\n(S2)"),
        ("S4", "boost\ninstead\n(S4)"),
        ("S6", "+ multi-\nlingual\n(S6)"),
    ]
    series = [
        ("All queries", lambda s: test["results"][s]["all"]["recall@10"][0], "#257de0"),
        ("Hindi + Telugu script", lambda s: (test["results"][s]["hi"]["recall@10"][0] + test["results"][s]["te"]["recall@10"][0]) / 2, "#f47230"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for si, (label, value, color) in enumerate(series):
        xs = [i + (si - 0.5) * 0.36 for i in range(len(steps))]
        values = [value(s) for s, _ in steps]
        bars = ax.bar(xs, values, 0.33, color=color, label=label, zorder=2)
        if si == 0:
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=6.5, color=INK, padding=2)
    ax.axhline(test["results"]["B1"]["all"]["recall@10"][0], color=INK2, lw=0.8, ls="--", zorder=1, label="Multilingual CLIP alone (B1), all queries")
    ax.set_xticks(range(len(steps)), [name for _, name in steps], fontsize=6.5)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("Recall@10 (test)")
    ax.legend(ncol=2, fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.savefig(PAPER / "fig_improvement.pdf", bbox_inches="tight")
    plt.close(fig)


def tex(text):
    return str(text).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")


def score_table(m, metric, caption, label):
    groups = [*m["langs"], "all"]
    best = {g: max(m["results"][s][g][metric][0] for s in m["systems"]) for g in groups}
    lines = [
        "\\begin{table*}[t]\\centering\\small",
        f"\\resizebox{{\\textwidth}}{{!}}{{\\begin{{tabular}}{{l{'c' * len(groups)}}}\\toprule",
        "System & " + " & ".join(LANG[g] for g in groups) + " \\\\\\midrule",
    ]
    for s in m["systems"]:
        cells = []
        for g in groups:
            mean, lo, hi = m["results"][s][g][metric]
            value = f"{mean:.3f}"
            cells.append((f"\\textbf{{{value}}}" if mean == best[g] else value) + f"\\,{{\\scriptsize[{lo:.2f}, {hi:.2f}]}}")
        lines.append(f"{LABEL[s]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule\\end{tabular}}", f"\\caption{{{caption}}}\\label{{{label}}}", "\\end{table*}", ""]
    return "\n".join(lines)


def main():
    test = json.loads((RESULTS / "metrics-test.json").read_text(encoding="utf-8"))
    dev = json.loads((RESULTS / "metrics-dev.json").read_text(encoding="utf-8"))
    tune = json.loads((RESULTS / "tune.json").read_text())
    out = ["% Generated by paper/make_assets.py from research/results. Do not edit by hand.", ""]

    def macro(name, value):
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    macro("nQueries", f"{test['n_queries']:,}")
    macro("nTargets", test["n_targets"])
    macro("nDevQueries", f"{dev['n_queries']:,}")
    macro("nDevTargets", dev["n_targets"])
    macro("nCorpus", f"{test['corpus']:,}")
    macro("dupThreshold", test["dup_threshold"])
    macro("boostWeight", test["boost"]["weight"])
    macro("boostPool", test["boost"]["pool"])
    macro("boostWeightMclip", test["boost"]["weight_mclip"])
    macro("proposed", test["proposed"])
    macro("rewriteFailures", test["rewrite_failures"])
    for model, value in test["models"].items():
        macro(f"model{model.replace('_', '').title()}", tex(value))
    for s, n in NAME.items():
        for metric, short in (("recall@10", "R"), ("mrr@10", "MRR")):
            for split, m in (("", test), ("Dev", dev)):
                if s in m["results"]:
                    macro(f"{short}{split}{n}", f"{m['results'][s]['all'][metric][0]:.3f}")
                    indic = (m["results"][s]["hi"][metric][0] + m["results"][s]["te"][metric][0]) / 2
                    macro(f"{short}{split}Indic{n}", f"{indic:.3f}")
    for s in test["systems"]:  # per-language recall@10, e.g. \RBoneTe
        for g in test["langs"]:
            macro(f"R{NAME[s]}{g.title()}", f"{test['results'][s][g]['recall@10'][0]:.3f}")
    for comparison, by_metric in test["significance"]["all"].items():  # e.g. \dRBone, \pRBone: S6 minus B1
        other = NAME[comparison.split(" vs ")[1]]
        for metric, short in (("recall@10", "R"), ("mrr@10", "MRR")):
            p = by_metric[metric]["p"]
            macro(f"d{short}{other}", f"{by_metric[metric]['diff']:+.3f}")
            macro(f"p{short}{other}", "<0.001" if p < 0.001 else f"={p:.3f}")
    lat = test["latency_ms"]
    macro("latRewrite", f"{lat['rewrite']['p50'] / 1000:.1f}")
    macro("latRewriteHigh", f"{lat['rewrite']['p95'] / 1000:.1f}")
    macro("latClip", f"{lat['embed_clip']['p50']:.0f}")
    macro("latMclip", f"{lat['embed_mclip']['p50']:.0f}")
    macro("latSearch", f"{lat['search'][test['proposed']]['p50']:.0f}")
    consistency = test["filter_consistency_vs_en"].values()
    macro("consistencyLow", f"{100 * min(consistency):.0f}\\%")
    macro("consistencyHigh", f"{100 * max(consistency):.0f}\\%")
    errors = test["error_analysis"]
    macro("wrongFilterShare", f"{100 * errors['queries_with_wrong_filter']:.0f}\\%")
    for s in [s for s in ("S2", "S3", "S4") if s in errors]:
        macro(f"lost{NAME[s]}", errors[s]["lost_vs_S1"])
        macro(f"gained{NAME[s]}", errors[s]["gained_vs_S1"])
        share = errors[s]["lost_with_wrong_filter"]
        macro(f"lostWrong{NAME[s]}", f"{100 * share:.0f}\\%" if share is not None else "--")
    for field in ("product_type", "color"):
        precision = test["filters"]["all"][field]["precision"]
        macro(f"prec{field.replace('_', '').title()}", f"{100 * precision:.0f}\\%" if precision is not None else "--")
        macro(f"rate{field.replace('_', '').title()}", f"{100 * test['filters']['all'][field]['rate']:.0f}\\%")
    out.append("")
    main_tables, rest_tables = [], []

    main_tables.append(score_table(test, "recall@10", f"Recall@10 on the test split ({test['n_queries']} queries, {test['n_targets']} target products), with 95\\% cluster-bootstrap CIs. Best per column in bold.", "tab:recall"))
    main_tables.append(score_table(test, "mrr@10", "MRR@10 on the test split, with 95\\% cluster-bootstrap CIs.", "tab:mrr"))

    groups = [*test["langs"], "all"]
    sig = ["\\begin{table*}[t]\\centering\\small", f"\\resizebox{{\\textwidth}}{{!}}{{\\begin{{tabular}}{{l{'c' * len(groups)}}}\\toprule", "Comparison & " + " & ".join(LANG[g] for g in groups) + " \\\\\\midrule"]
    for comparison in test["significance"]["all"]:
        for metric in ("recall@10", "mrr@10"):
            cells = []
            for g in groups:
                d = test["significance"][g][comparison][metric]
                cell = f"{d['diff']:+.3f} (" + ("$<$0.001" if d["p"] < 0.001 else f"{d['p']:.3f}") + ")"
                cells.append(f"\\textbf{{{cell}}}" if d["p"] < 0.05 else cell)
            sig.append(f"{comparison} {metric} & " + " & ".join(cells) + " \\\\")
    sig += ["\\bottomrule\\end{tabular}}", "\\caption{Paired cluster-bootstrap tests on the test split: mean difference (two-sided $p$). Bold: $p<0.05$.}\\label{tab:sig}", "\\end{table*}", ""]
    main_tables.append("\n".join(sig))

    fields = ["product_type", "color"]
    flt = ["\\begin{table}[t]\\centering\\small", "\\begin{tabular}{lccccc}\\toprule", "Language & \\multicolumn{2}{c}{product\\_type} & \\multicolumn{2}{c}{color} & Consist. \\\\", " & rate & prec. & rate & prec. & vs en \\\\\\midrule"]
    for g in groups:
        f = test["filters"][g]
        consistency = test["filter_consistency_vs_en"].get(g)
        cells = [f"{f[x][k]:.2f}" if f[x][k] is not None else "--" for x in fields for k in ("rate", "precision")]
        flt.append(f"{LANG[g]} & " + " & ".join(cells) + f" & {consistency:.2f} \\\\" if consistency is not None else f"{LANG[g]} & " + " & ".join(cells) + " & -- \\\\")
    flt += ["\\bottomrule\\end{tabular}", "\\caption{Filter extraction on the test split. Rate: share of queries with the field extracted. Precision: extracted value equals the target's metadata. Consistency: filters identical to the English query's for the same product. Country and brand were never extracted.}\\label{tab:filters}", "\\end{table}", ""]
    rest_tables.append("\n".join(flt))

    dev_rows = ["\\begin{table}[t]\\centering\\small", "\\begin{tabular}{lcc}\\toprule", "System (dev split) & R@10 & MRR@10 \\\\\\midrule"]
    for s in dev["systems"]:
        dev_rows.append(f"{LABEL[s]} & {dev['results'][s]['all']['recall@10'][0]:.3f} & {dev['results'][s]['all']['mrr@10'][0]:.3f} \\\\")
    for name, system in (("clip", "S4"), ("mclip", "S6")):
        dev_rows.append(f"\\midrule\\multicolumn{{3}}{{l}}{{{system} boost weight $w$ (re-rank of top {tune[name]['pool']})}} \\\\")
        for row in tune[name]["grid"]:
            dev_rows.append(f"$w={row['weight']}$ & {row['recall@10']:.3f} & {row['mrr@10']:.3f} \\\\")
    dev_rows += ["\\bottomrule\\end{tabular}", f"\\caption{{Development split ({dev['n_queries']} queries, {dev['n_targets']} products) and the boost-weight grids. The $w$ maximising dev MRR@10 was fixed before the test run. Not used for headline claims.}}\\label{{tab:dev}}", "\\end{table}", ""]
    rest_tables.append("\n".join(dev_rows))

    lat = test["latency_ms"]
    lat_rows = ["\\begin{table}[t]\\centering\\small", "\\begin{tabular}{lrr}\\toprule", "Stage & p50 (ms) & p95 (ms) \\\\\\midrule"]
    stages = [("LLM rewrite + filters", lat["rewrite"]), ("CLIP text encoder (CPU)", lat["embed_clip"]), ("M-CLIP text encoder (CPU)", lat["embed_mclip"])]
    stages += [(f"Qdrant search, {s}", v) for s, v in lat["search"].items()]
    lat_rows += [f"{name} & {v['p50']:.0f} & {v['p95']:.0f} \\\\" for name, v in stages if v]
    lat_rows += ["\\bottomrule\\end{tabular}", "\\caption{Per-query latency on a laptop CPU against Qdrant Cloud.}\\label{tab:latency}", "\\end{table}", ""]
    rest_tables.append("\n".join(lat_rows))

    path = PAPER / "generated.tex"
    path.write_text("\n".join(out), encoding="utf-8")
    (PAPER / "tables_main.tex").write_text("\n".join(main_tables), encoding="utf-8")
    (PAPER / "tables_rest.tex").write_text("\n".join(rest_tables), encoding="utf-8")
    figures(test, tune)
    print(f"wrote {path} and {PAPER}/fig_*.pdf")


if __name__ == "__main__":
    main()
