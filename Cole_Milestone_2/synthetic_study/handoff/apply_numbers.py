"""Refresh every cited number in draft_results.md from the current results/stats CSVs, then (with --merge)
replace each REPORT.md placeholder with its drafted text.

A number is the value written immediately before its `<!-- src: ... -->` tag (optionally followed by %),
or a range `a–b` followed by two tags (lo, hi). Tags that resolve to NO MATCH / MULTI / ERROR leave the text as is.

    python handoff/apply_numbers.py            # writes handoff/draft_results_final.md and prints what changed
    python handoff/apply_numbers.py --merge    # also writes the drafted text into REPORT.md
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refresh_numbers as R  # noqa: E402

NUM = r"([+−-]?\d+(?:\.\d+)?(?:e[−-]?\d+)?)"
TAGP = r"(<!--\s*src:\s*.*?\s*-->)"
RANGE = re.compile(NUM + r"(%?)(\s*[–-]\s*)" + NUM + r"(%?)(\s*)" + TAGP + r"(\s*)" + TAGP)
SINGLE = re.compile(NUM + r"(%?)(\s*)" + TAGP + r"(?!\s*<!--\s*src:)")


def fresh(stats, tag, old):
    inner = R.TAG.search(tag).group(1)
    try:
        v = R.value(stats, inner)
    except Exception:          # noqa: BLE001
        return None
    if v.startswith(("NO MATCH", "MULTI", "ERROR")):
        return None
    return v.replace("-", "−") if "−" in old else v


def refresh(text, stats, log):
    def rng(m):
        a, pa, dash, b, pb, sp, t1, sp2, t2 = m.groups()
        na, nb = fresh(stats, t1, a), fresh(stats, t2, b)
        na, nb = na or a, nb or b
        if (na, nb) != (a, b):
            log.append(f"{a}–{b} -> {na}–{nb}")
        return f"{na}{pa}{dash}{nb}{pb}{sp}{t1}{sp2}{t2}"

    text = RANGE.sub(rng, text)

    def one(m):
        a, pa, sp, t = m.groups()
        na = fresh(stats, t, a) or a
        if na != a:
            log.append(f"{a} -> {na}   [{R.TAG.search(t).group(1)[:90]}]")
        return f"{na}{pa}{sp}{t}"

    # skip the second tag of an already-handled range: SINGLE needs a number right before the tag
    return SINGLE.sub(one, text)


def sections(draft):
    out, head, body = [], None, []
    for line in draft.splitlines():
        if line.startswith("### "):
            if head is not None:
                out.append((head, "\n".join(body).strip().rstrip("-").strip()))
            head, body = line[4:].strip(), []
        elif head is not None:
            body.append(line)
    if head is not None:
        out.append((head, "\n".join(body).strip().rstrip("-").strip()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--stats", default=str(HERE.parent / "results" / "stats"))
    ap.add_argument("--inplace", default=None, help="refresh the numbers inside this file (e.g. REPORT.md) and exit")
    a = ap.parse_args()
    stats = Path(a.stats)
    log = []
    if a.inplace:
        p = Path(a.inplace)
        p.write_text(refresh(p.read_text(), stats, log))
        print("\n".join(log) or "no numbers changed")
        print(f"{len(log)} values changed in {p}")
        return
    final = refresh((HERE / "draft_results.md").read_text(), stats, log)
    (HERE / "draft_results_final.md").write_text(final)
    print("\n".join(log) or "no numbers changed")
    print(f"{len(log)} values changed -> handoff/draft_results_final.md")
    if a.merge:
        rep_p = HERE.parent / "REPORT.md"
        rep = rep_p.read_text()
        done, missing = 0, []
        for head, body in sections(final):
            key = head if head in rep else (head[2:] if head.startswith("- ") and head[2:] in rep else None)
            if key is None:
                missing.append(head[:100]); continue
            rep = rep.replace(key, body, 1); done += 1
        rep_p.write_text(rep)
        print(f"merged {done} sections into REPORT.md; not found: {len(missing)}")
        for m in missing:
            print("   MISSING:", m)


if __name__ == "__main__":
    main()
