#!/usr/bin/env python3
"""Recompute endpoint means from the released per-run measurements."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model'], row['recipe'])].append(row)
    return {key: {field: mean(r[field] for r in group) for field in
                  ('covered_modes', 'effective_modes', 'accepted_fraction', 'feature_precision', 'feature_recall')}
            for key, group in groups.items()}


def main():
    root = Path(__file__).resolve().parent.parent
    for name in ('initial', 'matched'):
        rows = json.loads((root / 'data' / f'{name}.json').read_text())
        print(f'\n{name}: {len(rows)} runs, endpoint means')
        for (model, recipe), result in summarize(rows).items():
            coverage = result['covered_modes']
            print(f'{model:8} {recipe:15} {coverage:4.2f}/10 {"█" * round(coverage)}  recall {result["feature_recall"]:6.2%}')


if __name__ == '__main__':
    main()
