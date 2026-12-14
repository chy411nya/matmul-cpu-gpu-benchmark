import subprocess, os, csv

here = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(here, "bin", "cpu32_avx2.exe")
res = os.path.join(here, "..", "results", "results.csv")
rows = []
for n in [256, 512, 1024, 2048, 4096]:
    for th in [1, 2, 4, 6, 12]:
        out = subprocess.run([BIN, "opt", str(n), str(th), "7" if n <= 1024 else ("5" if n == 2048 else "3")], capture_output=True, text=True).stdout.strip()
        print(out, flush=True)
        rows.append(out.split(","))
out = subprocess.run([BIN, "opt", "8192", "12", "2"], capture_output=True, text=True).stdout.strip()
print(out, flush=True)
rows.append(out.split(","))
with open(res, "a", newline="") as f:
    csv.writer(f).writerows(rows)
print("DONE")
