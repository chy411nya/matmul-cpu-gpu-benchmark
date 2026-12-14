import os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "results.csv")
L = open(p, encoding="utf-8").read().splitlines()
open(p, "w", encoding="utf-8").write("\n".join(l for l in L if not l.startswith("cpu_opt")) + "\n")
