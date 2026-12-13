#!/usr/bin/env python3
"""Write paper/table.tex from certs/witnesses.json and certs/theoremA_witnesses.json."""
import json, math, os
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "..", "certs")
w = json.load(open(os.path.join(C, "witnesses.json")))["certs"]
rows = []
for c in w:
    n = c["n"]; k = Fraction(c["k"])
    L = math.floor(float(Fraction(c["L2"])) ** 0.5 * 10**7) / 10**7
    g = n / (1 + float(k) ** n)
    rows.append("%d & $%s$ & %.7f & %.7f & %.2e \\\\" % (n, ("%d/%d" % (k.numerator, k.denominator)), g, L, L - g))
tex = ["\\begin{table}[ht]", "\\centering",
       "\\caption{Certified lower bounds $C(n,k)\\ge L$ (exact rational certificates in \\texttt{certs/witnesses.json}), compared with Govil's value $n/(1+k^n)$. The column $L$ is rounded down to seven decimals; the other columns are rounded to nearest.}",
       "\\label{tab:certs}", "\\begin{tabular}{rrrrr}", "\\toprule",
       "$n$ & $k$ & $n/(1+k^n)$ & $L$ & $L-n/(1+k^n)$ \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(HERE, "..", "paper", "table.tex"), "w").write("\n".join(tex) + "\n")
print(len(rows), "rows")
