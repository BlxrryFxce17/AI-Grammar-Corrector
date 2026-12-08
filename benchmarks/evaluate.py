import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BENCHMARKS = {"development": "development.tsv", "holdout": "holdout.tsv"}


def cases(split):
    with (Path(__file__).parent / BENCHMARKS[split]).open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source, delimiter="\t")


def summarize(outputs):
    totals = defaultdict(Counter)
    for row in outputs:
        stats = totals[row["category"]]
        stats["examples"] += 1
        stats["accepted"] += row["accepted"]
        stats["changed"] += row["changed"]
        stats["kept_correct_unchanged"] += row["clean"] and not row["changed"]
        stats["clean"] += row["clean"]
        stats["changed_unaccepted"] += row["changed"] and not row["accepted"]
    sum_row = Counter()
    for stats in totals.values():
        sum_row.update(stats)
    return {"overall": dict(sum_row), "by_category": {name: dict(row) for name, row in sorted(totals.items())}}


def evaluate(split, correct):
    out = []
    for row in cases(split):
        src = row["input"]
        refs = tuple(v.strip() for v in row["accepted"].split(" || "))
        value = correct(src).strip()
        out.append({
            "category": row["category"], "source": src, "references": refs, "output": value,
            "clean": src in refs, "changed": src != value, "accepted": value in refs,
        })
    return {"split": split, **summarize(out), "examples": out}


def main():
    parser = argparse.ArgumentParser(description="Exact matches to human-authored acceptable outputs; not an accuracy estimate.")
    parser.add_argument("--split", choices=BENCHMARKS, default="holdout")
    parser.add_argument("--mode", choices=["noop", "model", "guarded"], default="guarded")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "noop":
        correct = lambda text: text
    else:
        from grammar_core import correct_grammar
        correct = lambda text: correct_grammar(text, max_tokens=150, protect=args.mode == "guarded").text
    report = evaluate(args.split, correct)
    report["mode"] = args.mode
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}, indent=2))


if __name__ == "__main__":
    main()
