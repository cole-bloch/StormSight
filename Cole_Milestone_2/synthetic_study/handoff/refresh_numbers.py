"""Print the current value of every number cited in handoff/draft_results.md.

Each number in the draft is followed by an HTML comment of the form
    <!-- src: <file.csv> key=value key='value with spaces' ... col=<column> [fmt=<python format>] -->
The key=value pairs filter rows of results/stats/<file.csv> (exact match; numbers compare numerically),
`col` is the column to read, or a pandas expression over columns (e.g. col='100*mean/ref_mean').
Optional `agg=mean|median|sum|count` aggregates over all matching rows (e.g. row-level fidelity tables);
optional `fmt=` is a Python format spec (default 4 significant digits).
Without `agg`, if several rows match the script says so and prints them all.

    python handoff/refresh_numbers.py                 # all citations, in draft order
    python handoff/refresh_numbers.py --stats DIR     # read CSVs from another folder
    python handoff/refresh_numbers.py --grep physics  # only citations whose tag contains "physics"

Output: one line per citation:  <line no.>  <value>  <the src tag>. A value that changed is easy to spot by diffing
two runs (e.g. 58-seed vs final).
"""
import argparse
import re
import shlex
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TAG = re.compile(r"<!--\s*src:\s*(.*?)\s*-->")
_cache = {}


def load(stats, name):
    if name not in _cache:
        _cache[name] = pd.read_csv(stats / name)
    return _cache[name]


def parse(tag):
    parts = shlex.split(tag)
    fname, kv = parts[0], dict(p.split("=", 1) for p in parts[1:])
    col = kv.pop("col")
    fmt = kv.pop("fmt", None)
    agg = kv.pop("agg", None)
    return fname, kv, col, fmt, agg


def match(df, kv):
    m = pd.Series(True, index=df.index)
    for k, v in kv.items():
        if k not in df.columns:
            raise KeyError(f"column {k!r} not in file")
        s = df[k]
        try:
            fv = float(v)
            m &= pd.to_numeric(s, errors="coerce").sub(fv).abs().lt(1e-9) | (s.astype(str) == v)
        except ValueError:
            m &= s.astype(str) == v
    return df[m]


def value(stats, tag):
    fname, kv, col, fmt, agg = parse(tag)
    rows = match(load(stats, fname), kv)
    if rows.empty:
        return "NO MATCH"
    series = rows[col] if col in rows.columns else rows.eval(col)
    vals = [getattr(series, agg)()] if agg else series.tolist()
    f = (lambda x: format(x, fmt)) if fmt else (lambda x: f"{x:.4g}" if isinstance(x, float) else str(x))
    out = ", ".join(f(v) for v in vals)
    return out if len(vals) == 1 else f"MULTI({len(vals)}): {out}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default=str(HERE / "draft_results.md"))
    ap.add_argument("--stats", default=str(HERE.parent / "results" / "stats"))
    ap.add_argument("--grep", default=None)
    a = ap.parse_args()
    stats = Path(a.stats)
    n = bad = 0
    for i, line in enumerate(Path(a.draft).read_text().splitlines(), 1):
        for tag in TAG.findall(line):
            if a.grep and a.grep not in tag:
                continue
            n += 1
            try:
                v = value(stats, tag)
            except Exception as e:          # noqa: BLE001
                v = f"ERROR {type(e).__name__}: {e}"
            bad += v.startswith(("NO MATCH", "MULTI", "ERROR"))
            print(f"{i:4d}  {v:>24s}  {tag}")
    print(f"\n{n} citations, {bad} need attention (NO MATCH / MULTI / ERROR)")


if __name__ == "__main__":
    main()
