"""Refresh numbers that are separated from their src tag by words ("6.1% at 72 h <tag>", "[a, b] <lo><hi>").
Adjacent tags form a group; the group's k values replace the last k numbers in the text since the previous tag
that have the same shape as the fresh values (same decimals, or any decimal for g-format). Numbers followed by
'×' or ' h' (ratios, leads) are never touched. Tags that don't resolve are left alone.
    python handoff/refresh_indirect.py REPORT.md [--dry]"""
import re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refresh_numbers as R  # noqa: E402

TAG = re.compile(r"<!--\s*src:\s*(.*?)\s*-->")
NUMRE = re.compile(r"(?<![\w.])([+−-]?\d+(?:\.\d+)?(?:e[+−-]?\d+)?)(?![\d.]*\s?(?:×|h\b))")


def shape(s):
    s = s.lstrip("+−-")
    if "e" in s:
        return "e"
    return len(s.split(".")[1]) if "." in s else 0


def ok(cand, fresh, gfmt):
    fs, cs = shape(fresh), shape(cand)
    if gfmt:                                   # p-values etc.: any candidate
        return True
    return fs == cs


def main():
    p, dry = Path(sys.argv[1]), "--dry" in sys.argv
    txt, stats = p.read_text(), HERE.parent / "results" / "stats"
    tags = list(TAG.finditer(txt))
    groups, cur = [], []
    for t in tags:
        if cur and txt[cur[-1].end():t.start()].strip() == "":
            cur.append(t)
        else:
            if cur: groups.append(cur)
            cur = [t]
    if cur: groups.append(cur)
    edits, prev_end = [], 0
    for gi, g in enumerate(groups):
        seg_start = prev_end
        prev_end = g[-1].end()
        vals, gf = [], []
        for t in g:
            gf.append(bool(re.search(r"fmt=\S*g", t.group(1))))
            try:
                v = R.value(stats, t.group(1))
            except Exception:  # noqa: BLE001
                v = "ERR"
            vals.append(None if v.startswith(("NO MATCH", "MULTI", "ERR")) else v)
        if any(v is None for v in vals):
            continue
        seg = txt[seg_start:g[0].start()]
        cands = [m for m in NUMRE.finditer(seg)
                 if not (seg[m.end():m.end() + 2] == ". " and seg[:m.start()].split("\n")[-1].strip() == "")]  # list markers
        # take the last k candidates whose shapes match, in order
        pick, j = [], len(cands) - 1
        for v, gflag in zip(reversed(vals), reversed(gf)):
            while j >= 0 and not ok(cands[j].group(1), v, gflag):
                j -= 1
            if j < 0:
                pick = None; break
            pick.append(cands[j]); j -= 1
        if not pick:
            continue
        pick.reverse()
        for m, v in zip(pick, vals):
            old = m.group(1)
            new = v
            if new.startswith("-") and ("−" in old or "−" in seg):
                new = "−" + new[1:]
            if old.startswith("+") and not new.startswith(("+", "−", "-")):
                new = "+" + new
            if new.lstrip("+") != old.lstrip("+") or new != old:
                edits.append((seg_start + m.start(1), seg_start + m.end(1), old, new))
                if dry:
                    ln = txt[:seg_start + m.start(1)].count("\n") + 1
                    ctx = TAG.sub("", txt[seg_start + m.start(1) - 50:g[-1].start()]).replace("\n", " ")[-110:]
                    print(f"  L{ln}: {old} -> {new} | {ctx}")
    for s, e, old, new in sorted(edits, reverse=True):
        txt = txt[:s] + new + txt[e:]
    for s, e, old, new in sorted(edits):
        if old != new:
            print(f"{old} -> {new}")
    if not dry:
        p.write_text(txt)
    print(f"{sum(o != n for _, _, o, n in edits)} indirect values changed{' (dry run)' if dry else ''}")


if __name__ == "__main__":
    main()
