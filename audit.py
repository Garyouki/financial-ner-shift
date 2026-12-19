"""Compare per-seed NER F1 across matched test domains."""
import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean

DOMAINS = ("fin_test", "finer_ord_test", "tweetner7_test")
DEFAULT = Path(__file__).parent / "results/paper/metrics_summary.csv"


def summarize(rows):
    models = {}
    for row in rows:
        model, seed, domain = row["model"].strip(), int(row["seed"]), row["domain"]
        score = float(row["f1"])
        if not model or domain not in DOMAINS or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("expected a model, a test domain and F1 in [0,1]")
        pair = models.setdefault(model, {}).setdefault(seed, {})
        if domain in pair:
            raise ValueError(f"duplicate observation for {model}/{seed}/{domain}")
        pair[domain] = score
    if not models:
        raise ValueError("empty input")
    out = []
    for model, runs in sorted(models.items()):
        if any(set(r) != set(DOMAINS) for r in runs.values()):
            raise ValueError(f"incomplete domain pairing for {model}")
        for domain in DOMAINS:
            out.append(dict(model=model, seeds=sorted(runs), domain=domain,
                            f1=mean(r[domain] for r in runs.values()),
                            delta_pp=100 * mean(r[domain] - r[DOMAINS[0]] for r in runs.values())))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, default=DEFAULT, nargs="?")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as f:
            result = summarize(csv.DictReader(f))
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Model        N  Test domain        F1      Change vs FIN")
        for x in result:
            print(f"{x['model']:12} {len(x['seeds'])}  {x['domain']:17} "
                  f"{x['f1']:.3f}   {x['delta_pp']:+.2f} pp")
