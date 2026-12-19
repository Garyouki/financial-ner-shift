"""Stage 07: aggregate results into metrics, LaTeX tables and figures.

Reads results/*.jsonl produced by stages 04 and 06, writes:
  results/metrics_summary.csv       per model/seed/domain metrics
  results/signal_metrics.csv        per confidence-signal AUROC/ECE/AURC
  results/selective_f1.csv          selective F1 at each coverage
  paper/tables/*.tex                booktabs tables
  paper/figures/*.pdf               figures (also .png previews)

The entity-aware score C = a*conf_span + (1-a)*conf_type has its single
parameter a fit on fin_valid (per seed) by maximizing error-detection AUROC —
never on test (protocol per RESEARCH_PLAN.md §5.3).
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import (RESULTS, EXP_ROOT, DATA_PROC, load_config, write_manifest,
                    ece, auroc, risk_coverage, bio_to_spans, match_entities)

PAPER = EXP_ROOT / "outputs"
FIGS = PAPER / "figures"
TABLES = PAPER / "tables"

# fixed palette (validated, dataviz reference palette, light mode)
DOMAIN_COLORS = {"fin_test": "#2a78d6", "finer_ord_test": "#eb6834",
                 "tweetner7_test": "#1baf7a"}
DOMAIN_LABELS = {"fin_test": "FIN (in-domain)",
                 "finer_ord_test": "FiNER-ORD (near shift)",
                 "tweetner7_test": "TweetNER7 (far shift)"}
MODEL_COLORS = {"encoder": "#4a3aa7", "generative": "#008300"}
SIGNAL_COLORS = {"conf_seq": "#2a78d6", "conf_tokens": "#eb6834",
                 "conf_span": "#1baf7a", "conf_type": "#eda100",
                 "conf_sc": "#e87ba4", "conf_entity": "#4a3aa7"}
SIGNAL_LABELS = {"conf_seq": "Sequence prob.", "conf_tokens": "Token prob.",
                 "conf_span": "Span prob.", "conf_type": "Type prob.",
                 "conf_sc": "Self-consistency", "conf_entity": "Entity-aware (ours)"}
TEST_DOMAINS = ["fin_test", "finer_ord_test", "tweetner7_test"]
GEN_SIGNALS = ["conf_seq", "conf_tokens", "conf_span", "conf_type", "conf_sc", "conf_entity"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_frames():
    enc_e = pd.DataFrame(read_jsonl(RESULTS / "encoder_entities.jsonl"))
    enc_s = pd.DataFrame(read_jsonl(RESULTS / "encoder_sentences.jsonl"))
    gen_e, gen_s = [], []
    for p in sorted(RESULTS.glob("generative_entities_seed*.jsonl")):
        gen_e += read_jsonl(p)
    for p in sorted(RESULTS.glob("generative_sentences_seed*.jsonl")):
        gen_s += read_jsonl(p)
    return enc_e, enc_s, pd.DataFrame(gen_e), pd.DataFrame(gen_s)


def rescore_generative(gen_e, gen_s):
    """Recompute correctness and sentence tp/fp/fn with the current
    norm_text (punctuation-robust matching), from stored raw predictions."""
    gold_cache = {}
    for name in ["fin_valid", "fin_test", "finer_ord_test", "tweetner7_test"]:
        for r in map(json.loads, open(DATA_PROC / f"{name}.jsonl")):
            gold_cache[r["id"]] = [(" ".join(r["tokens"][a:b]), t)
                                   for a, b, t in bio_to_spans(r["tags"])]
    ent_groups = {k: g.index.tolist()
                  for k, g in gen_e.groupby(["seed", "domain", "sent_id"])}
    for i, srow in gen_s.iterrows():
        key = (srow["seed"], srow["domain"], srow["sent_id"])
        idx = ent_groups.get(key, [])
        pred = [(gen_e.at[j, "text"], gen_e.at[j, "type"]) for j in idx]
        gold = gold_cache[srow["sent_id"]]
        tp, fp, fn, matched = match_entities(gold, pred)
        for pos, j in enumerate(idx):
            gen_e.at[j, "correct"] = int(pos in matched)
        gen_s.at[i, "tp"], gen_s.at[i, "fp"], gen_s.at[i, "fn"] = tp, fp, fn
        gen_s.at[i, "sent_error"] = int(fp + fn > 0)
    return gen_e, gen_s


def fit_alpha(df_valid):
    """Grid-search a on fin_valid to maximize AUROC of a*span+(1-a)*type."""
    best_a, best = 0.5, -1
    for a in np.arange(0, 1.01, 0.05):
        s = a * df_valid["conf_span"] + (1 - a) * df_valid["conf_type"]
        v = auroc(s, 1 - df_valid["correct"])  # AUROC of detecting errors
        v = 1 - v if not np.isnan(v) else np.nan
        if not np.isnan(v) and v > best:
            best, best_a = v, float(a)
    return best_a


def micro_prf_from_sent(df):
    tp, fp, fn = df["tp"].sum(), df["fp"].sum(), df["fn"].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def selective_f1_curve(df, conf_col, coverages):
    d = df.sort_values(conf_col, ascending=False, kind="stable").reset_index(drop=True)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(d))))
        out[c] = micro_prf_from_sent(d.iloc[:k])[2]
    return out


def selective_precision_curve(ent_df, conf_col, coverages):
    """Entity-level selective precision: keep the top-c fraction of emitted
    entities ranked by conf_col; report precision of the kept set."""
    d = ent_df.sort_values(conf_col, ascending=False, kind="stable").reset_index(drop=True)
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(d))))
        out[c] = float(d.iloc[:k]["correct"].mean())
    return out


def main():
    cfg = load_config()
    coverages = cfg["selective"]["coverages"]
    n_bins = cfg["selective"]["ece_bins"]
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    enc_e, enc_s, gen_e, gen_s = load_frames()
    gen_e, gen_s = rescore_generative(gen_e, gen_s)
    gen_seeds = sorted(gen_e["seed"].unique())
    enc_seeds = sorted(enc_e["seed"].unique())

    # ----- entity-aware signal: fit alpha on fin_valid per seed -----
    alphas = {}
    for seed in gen_seeds:
        v = gen_e[(gen_e.seed == seed) & (gen_e.domain == "fin_valid")]
        alphas[int(seed)] = fit_alpha(v)
    gen_e["conf_entity"] = gen_e.apply(
        lambda r: alphas[r["seed"]] * r["conf_span"] +
                  (1 - alphas[r["seed"]]) * r["conf_type"], axis=1)
    # sentence-level entity-aware conf = min over entities (default 1.0)
    m = gen_e.groupby(["seed", "domain", "sent_id"])["conf_entity"].min()
    gen_s = gen_s.merge(m.rename("conf_min_entity"),
                        on=["seed", "domain", "sent_id"], how="left")
    # Sentences with no predicted entities: the model's claim is "no entities",
    # and its confidence in that claim is the sequence probability -- not 1.0.
    empty = gen_s["n_pred"] == 0
    for col in ["conf_min_entity", "conf_min_sc", "conf_min_span"]:
        if col in gen_s.columns:
            gen_s.loc[empty, col] = gen_s.loc[empty, "conf_seq"]
        else:
            gen_s[col] = gen_s["conf_seq"]
    gen_s["conf_min_entity"] = gen_s["conf_min_entity"].fillna(gen_s["conf_seq"])
    print("alphas:", alphas)

    # ================= metrics_summary =================
    rows = []
    for seed in gen_seeds:
        for dom in TEST_DOMAINS:
            ds = gen_s[(gen_s.seed == seed) & (gen_s.domain == dom)]
            de = gen_e[(gen_e.seed == seed) & (gen_e.domain == dom)]
            p, r, f = micro_prf_from_sent(ds)
            rows.append({
                "model": "generative", "seed": seed, "domain": dom,
                "precision": p, "recall": r, "f1": f,
                "hallucination_rate": de["hallucinated"].mean() if len(de) else 0,
                "invalid_json_rate": ds["invalid_json"].mean(),
                "ece_entity": ece(de["conf_entity"], de["correct"], n_bins),
                "ece_sc": ece(de["conf_sc"], de["correct"], n_bins),
                "auroc_entity": auroc(de["conf_entity"], de["correct"]),
                "auroc_sc": auroc(de["conf_sc"], de["correct"]),
                "aurc_sc": risk_coverage(ds["conf_min_sc"], ds["sent_error"])[2],
                "aurc_entity": risk_coverage(ds["conf_min_entity"], ds["sent_error"])[2],
            })
    for seed in enc_seeds:
        for dom in TEST_DOMAINS:
            ds = enc_s[(enc_s.seed == seed) & (enc_s.domain == dom)].copy()
            de = enc_e[(enc_e.seed == seed) & (enc_e.domain == dom) &
                       (enc_e.calib == "raw")]
            det = enc_e[(enc_e.seed == seed) & (enc_e.domain == dom) &
                        (enc_e.calib == "temp")]
            ds["tp"] = ds["n_gold"] - ds["n_missed"]
            ds["fp"] = ds["n_pred"] - ds["tp"]
            ds["fn"] = ds["n_missed"]
            p, r, f = micro_prf_from_sent(ds)
            rows.append({
                "model": "encoder", "seed": seed, "domain": dom,
                "precision": p, "recall": r, "f1": f,
                "hallucination_rate": np.nan, "invalid_json_rate": np.nan,
                "ece_entity": ece(de["conf_mean"], de["correct"], n_bins),
                "ece_sc": np.nan,
                "ece_temp": ece(det["conf_mean"], det["correct"], n_bins),
                "auroc_entity": auroc(de["conf_mean"], de["correct"]),
                "auroc_sc": np.nan,
                "aurc_sc": np.nan,
                "aurc_entity": risk_coverage(ds["sent_conf_msp"], ds["sent_error"])[2],
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "metrics_summary.csv", index=False)

    # ================= per-signal metrics (generative) =================
    sig_rows = []
    for seed in gen_seeds:
        for dom in ["fin_valid"] + TEST_DOMAINS:
            de = gen_e[(gen_e.seed == seed) & (gen_e.domain == dom)]
            ds = gen_s[(gen_s.seed == seed) & (gen_s.domain == dom)]
            for sig in GEN_SIGNALS:
                sent_col = {"conf_sc": "conf_min_sc", "conf_entity": "conf_min_entity",
                            "conf_seq": "conf_seq", "conf_tokens": "conf_tokens",
                            "conf_span": "conf_min_span"}.get(sig)
                if sent_col is None or sent_col not in ds.columns:
                    sent_col = "conf_seq"
                sig_rows.append({
                    "seed": seed, "domain": dom, "signal": sig,
                    "auroc": auroc(de[sig], de["correct"]),
                    "ece": ece(de[sig], de["correct"], n_bins),
                    "aurc": risk_coverage(ds[sent_col], ds["sent_error"])[2],
                })
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(RESULTS / "signal_metrics.csv", index=False)

    # ============ entity-level selective precision ============
    sel_rows = []
    for seed in gen_seeds:
        for dom in TEST_DOMAINS:
            de = gen_e[(gen_e.seed == seed) & (gen_e.domain == dom)]
            for sig in ["conf_seq", "conf_span", "conf_sc", "conf_entity"]:
                for c, p in selective_precision_curve(de, sig, coverages).items():
                    sel_rows.append({"model": "generative", "seed": seed, "domain": dom,
                                     "signal": sig, "coverage": c, "precision": p})
    for seed in enc_seeds:
        for dom in TEST_DOMAINS:
            de = enc_e[(enc_e.seed == seed) & (enc_e.domain == dom) &
                       (enc_e.calib == "raw")]
            for c, p in selective_precision_curve(de, "conf_mean", coverages).items():
                sel_rows.append({"model": "encoder", "seed": seed, "domain": dom,
                                 "signal": "msp", "coverage": c, "precision": p})
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(RESULTS / "selective_precision.csv", index=False)

    # ================= tables =================
    def ms(g, col, pct=True):
        m, s = g[col].mean(), g[col].std()
        scale, fmt = (100, ".1f") if pct else (1, ".3f")
        if np.isnan(m):
            return "--"
        if np.isnan(s):
            return f"{m*scale:{fmt}}"
        return f"{m*scale:{fmt}}$\\pm${s*scale:{fmt}}"

    # Table: main results
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Model & Domain & P & R & F1 & Halluc.\\% & ECE \\\\", "\\midrule"]
    for model in ["encoder", "generative"]:
        for dom in TEST_DOMAINS:
            g = summary[(summary.model == model) & (summary.domain == dom)]
            halluc = ms(g, "hallucination_rate") if model == "generative" else "--"
            lines.append(
                f"{model} & {DOMAIN_LABELS[dom].split(' (')[0]} & "
                f"{ms(g,'precision')} & {ms(g,'recall')} & {ms(g,'f1')} & "
                f"{halluc} & {ms(g,'ece_entity', pct=False)} \\\\")
        if model == "encoder":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "main_results.tex").write_text("\n".join(lines))

    # Table: signal comparison (test domains, mean over seeds)
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Signal & \\multicolumn{2}{c}{FIN} & \\multicolumn{2}{c}{FiNER-ORD} & \\multicolumn{2}{c}{TweetNER7} \\\\",
             " & AUROC & ECE & AUROC & ECE & AUROC & ECE \\\\", "\\midrule"]
    for sig in GEN_SIGNALS:
        cells = [SIGNAL_LABELS[sig]]
        for dom in TEST_DOMAINS:
            g = sig_df[(sig_df.signal == sig) & (sig_df.domain == dom)]
            cells.append(f"{g['auroc'].mean():.3f}")
            cells.append(f"{g['ece'].mean():.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "signal_comparison.tex").write_text("\n".join(lines))

    # Table: entity-level selective precision
    covs = [1.0, 0.8, 0.6]
    def fmt_pm(g, col, c):
        gc = g[g.coverage == c]
        m, s = gc[col].mean() * 100, gc[col].std() * 100
        return f"{m:.1f}" if np.isnan(s) else f"{m:.1f}$\\pm${s:.1f}"
    lines = ["\\begin{tabular}{llccc}", "\\toprule",
             "Domain & Signal & " + " & ".join(f"P@{int(c*100)}\\%" for c in covs) + " \\\\",
             "\\midrule"]
    for dom in TEST_DOMAINS:
        for sig, lbl in [("conf_seq", "Sequence prob."), ("conf_sc", "Self-consistency"),
                         ("conf_entity", "Entity-aware (ours)")]:
            g = sel_df[(sel_df.model == "generative") & (sel_df.domain == dom) &
                       (sel_df.signal == sig)]
            cells = [fmt_pm(g, "precision", c) for c in covs]
            lines.append(f"{DOMAIN_LABELS[dom].split(' (')[0]} & {lbl} & " +
                         " & ".join(cells) + " \\\\")
        lines.append("\\midrule" if dom != TEST_DOMAINS[-1] else "\\bottomrule")
    lines += ["\\end{tabular}"]
    (TABLES / "selective_precision.tex").write_text("\n".join(lines))

    # Table: dataset stats
    stats = json.load(open(EXP_ROOT / "data" / "processed" / "data_stats.json"))
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Split & Domain & Sent. & Ent. & PER & ORG & LOC \\\\", "\\midrule"]
    names = {"fin_train": ("Train", "FIN (filings)"), "fin_valid": ("Valid", "FIN (filings)"),
             "fin_test": ("Test", "FIN (filings)"),
             "finer_ord_test": ("Test", "FiNER-ORD (news)"),
             "tweetner7_test": ("Test", "TweetNER7 (tweets)")}
    for key, (sp, dm) in names.items():
        s = stats[key]
        bt = s["by_type"]
        lines.append(f"{sp} & {dm} & {s['sentences']} & {s['entities']} & "
                     f"{bt.get('PER',0)} & {bt.get('ORG',0)} & {bt.get('LOC',0)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / "datasets.tex").write_text("\n".join(lines))

    # ================= figures =================
    # F1 by domain (grouped bars, models)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(len(TEST_DOMAINS))
    w = 0.36
    for i, model in enumerate(["encoder", "generative"]):
        means = [summary[(summary.model == model) & (summary.domain == d)]["f1"].mean() * 100
                 for d in TEST_DOMAINS]
        stds = [summary[(summary.model == model) & (summary.domain == d)]["f1"].std() * 100
                for d in TEST_DOMAINS]
        label = "BERT encoder" if model == "encoder" else "Qwen2.5-0.5B LoRA"
        ax.bar(x + (i - 0.5) * w, means, w * 0.94, yerr=stds, capsize=2,
               color=MODEL_COLORS[model], label=label, edgecolor="none")
        for xi, m in zip(x + (i - 0.5) * w, means):
            ax.text(xi, m + 2.2, f"{m:.0f}", ha="center", fontsize=7.5,
                    color="#40403e")
    ax.set_xticks(x, [DOMAIN_LABELS[d].split(" (")[0] for d in TEST_DOMAINS])
    ax.set_ylabel("Micro F1 (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=7.5)
    fig.savefig(FIGS / "f1_by_domain.pdf")
    fig.savefig(FIGS / "f1_by_domain.png")
    plt.close(fig)

    # Risk-coverage curves (generative, best signal = entity-aware & sc)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (sig, col) in zip(axes, [("conf_sc", "conf_min_sc"),
                                     ("conf_entity", "conf_min_entity")]):
        for dom in TEST_DOMAINS:
            covs_all, risks_all = [], []
            for seed in gen_seeds:
                ds = gen_s[(gen_s.seed == seed) & (gen_s.domain == dom)]
                cov, risk, _ = risk_coverage(ds[col], ds["sent_error"])
                grid = np.linspace(0.05, 1.0, 60)
                risks_all.append(np.interp(grid, cov, risk))
            mean_risk = np.mean(risks_all, axis=0)
            ax.plot(grid * 100, mean_risk * 100, color=DOMAIN_COLORS[dom],
                    lw=2, label=DOMAIN_LABELS[dom])
        ax.set_xlabel("Coverage (%)")
        ax.set_title(SIGNAL_LABELS[sig], fontsize=9)
    axes[0].set_ylabel("Risk: sentences with errors (%)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.savefig(FIGS / "risk_coverage.pdf")
    fig.savefig(FIGS / "risk_coverage.png")
    plt.close(fig)

    # Reliability diagrams (generative, self-consistency)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, dom in zip(axes, TEST_DOMAINS):
        de = gen_e[gen_e.domain == dom]
        xs, ys, ns = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (de["conf_sc"] > lo) & (de["conf_sc"] <= hi + (hi == 1.0) * 1e-9)
            if m.sum() >= 5:
                xs.append((lo + hi) / 2)
                ys.append(de.loc[m, "correct"].mean())
                ns.append(m.sum())
        ax.plot([0, 1], [0, 1], color="#b5b4ac", lw=1, ls="--")
        ax.plot(xs, ys, color=DOMAIN_COLORS[dom], lw=2, marker="o", ms=4)
        ax.set_title(DOMAIN_LABELS[dom], fontsize=8.5)
        ax.set_xlabel("Self-consistency confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Empirical precision")
    fig.savefig(FIGS / "reliability.pdf")
    fig.savefig(FIGS / "reliability.png")
    plt.close(fig)

    # AUROC by signal (grouped bars per domain)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(TEST_DOMAINS))
    nsig = len(GEN_SIGNALS)
    w = 0.8 / nsig
    for i, sig in enumerate(GEN_SIGNALS):
        means = [sig_df[(sig_df.signal == sig) & (sig_df.domain == d)]["auroc"].mean()
                 for d in TEST_DOMAINS]
        ax.bar(x + (i - nsig / 2 + 0.5) * w, means, w * 0.9,
               color=SIGNAL_COLORS[sig], label=SIGNAL_LABELS[sig])
    ax.set_xticks(x, [DOMAIN_LABELS[d].split(" (")[0] for d in TEST_DOMAINS])
    ax.set_ylabel("Error-detection AUROC")
    ax.set_ylim(0.4, 1.0)
    ax.axhline(0.5, color="#b5b4ac", lw=1, ls="--")
    ax.legend(fontsize=6.8, ncol=3, loc="upper right")
    fig.savefig(FIGS / "auroc_signals.pdf")
    fig.savefig(FIGS / "auroc_signals.png")
    plt.close(fig)

    # Entity-level selective precision vs coverage
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, dom in zip(axes, TEST_DOMAINS):
        for sig, ls in [("conf_seq", ":"), ("conf_sc", "--"), ("conf_entity", "-")]:
            g = (sel_df[(sel_df.model == "generative") & (sel_df.domain == dom) &
                        (sel_df.signal == sig)]
                 .groupby("coverage")["precision"].mean().sort_index())
            ax.plot(g.index * 100, g.values * 100, ls=ls, lw=2,
                    color=DOMAIN_COLORS[dom], label=SIGNAL_LABELS[sig])
        ax.set_title(DOMAIN_LABELS[dom], fontsize=8.5)
        ax.set_xlabel("Entity coverage (%)")
        ax.set_ylim(0, 100)
        ax.invert_xaxis()
    axes[0].set_ylabel("Selective precision (%)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.savefig(FIGS / "selective_precision.pdf")
    fig.savefig(FIGS / "selective_precision.png")
    plt.close(fig)

    write_manifest("07_analysis", RESULTS,
                   inputs=sorted(RESULTS.glob("*.jsonl")),
                   extra={"alphas": alphas,
                          "n_gen_seeds": len(gen_seeds), "n_enc_seeds": len(enc_seeds)})
    print("analysis done; tables ->", TABLES, "; figures ->", FIGS)


if __name__ == "__main__":
    main()
