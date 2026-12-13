#compare.py - scores output.tex against the real answer (expected.tex)
#   python compare.py                          (output.tex vs expected.tex)
#   python compare.py my_output.tex my_expected.tex
#   python segmentation.py page.png expected.tex      (runs the pipeline AND prints this score)
#spacing, \quad, braces and line-break layout are ignored: only the symbols and their structure are compared
import re
import sys
import json
import difflib
from collections import Counter

STRUCTURE = {r"\frac", "^", "_"}      #tokens that say HOW things are laid out (the rest are the symbols themselves)


def body(path):
    txt = open(path).read()
    if r"\begin{document}" in txt:
        txt = txt.split(r"\begin{document}")[1].split(r"\end{document}")[0]
    for junk in [r"\begin{gather*}", r"\end{gather*}", r"\[", r"\]", r"\quad"]:
        txt = txt.replace(junk, " ")
    return txt


def tokenize(txt):
    toks = re.findall(r"\\[A-Za-z]+|\\.|[^\s\\]", txt)
    return [t for t in toks if t not in "{}"]


def lines_of(path):
    #one token list per equation line (lines are separated by \\ , empty ones are dropped)
    parts = [tokenize(p) for p in body(path).split("\\\\")]
    return [p for p in parts if p]


def edit_distance(a, b):
    #fewest substitutions and insertions and deletions to turn a into b
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def matched(a, b):
    return sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())


def report(expected_path="expected.tex", got_path="output.tex", save=True):
    exp_lines, got_lines = lines_of(expected_path), lines_of(got_path)
    exp = [t for l in exp_lines for t in l]
    got = [t for l in got_lines for t in l]

    tok_acc = matched(exp, got)/len(exp)
    ter = edit_distance(exp, got)/len(exp)
    exp_sym, got_sym = [t for t in exp if t not in STRUCTURE], [t for t in got if t not in STRUCTURE]
    exp_str, got_str = [t for t in exp if t in STRUCTURE], [t for t in got if t in STRUCTURE]
    sym_acc = matched(exp_sym, got_sym)/len(exp_sym)
    str_acc = matched(exp_str, got_str)/max(len(exp_str), 1)
    lines_ok = sum(1 for e, g in zip(exp_lines, got_lines) if e == g)

    errors, confusions = [], Counter()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, exp, got, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        e, g = exp[i1:i2], got[j1:j2]
        context = " ".join(exp[max(0, i1 - 3):i1])
        errors.append({"after": context, "expected": " ".join(e), "got": " ".join(g)})
        if len(e) == len(g):
            confusions.update(zip(e, g))

    print("=" * 52)
    print(f"  token accuracy      {100 * tok_acc:5.1f}%   ({matched(exp, got)}/{len(exp)} expected tokens found in order)")
    print(f"  token error rate    {100 * ter:5.1f}%   (edits needed/expected tokens, lower is better)")
    print(f"  symbol accuracy     {100 * sym_acc:5.1f}%   (digits, letters, operators only)")
    print(f"  structure accuracy  {100 * str_acc:5.1f}%   (fractions, exponents, subscripts only)")
    print(f"  lines exactly right {lines_ok}/{len(exp_lines)}" + ("" if len(exp_lines) == len(got_lines) else f"   (output has {len(got_lines)} lines, expected {len(exp_lines)})"))
    print("=" * 52)
    if errors:
        print("mistakes:")
        for er in errors:
            print(f"  after '{er['after']}':  expected '{er['expected']}'   got '{er['got']}'")
    if confusions:
        print("most common mix-ups (expected -> got):", ", ".join(f"{e}->{g} x{n}" for (e, g), n in confusions.most_common(8)))

    if save:
        with open("results.json", "w") as f:
            json.dump({"token_accuracy": round(tok_acc, 4), "token_error_rate": round(ter, 4),
                       "symbol_accuracy": round(sym_acc, 4), "structure_accuracy": round(str_acc, 4),
                       "lines_exact": lines_ok, "lines_total": len(exp_lines), "errors": errors}, f, indent=1)
        print("\nsaved results.json")
    return tok_acc


if __name__ == "__main__":
    report(sys.argv[2] if len(sys.argv) > 2 else "expected.tex",
           sys.argv[1] if len(sys.argv) > 1 else "output.tex")