import subprocess, os, sys, csv

BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "results.csv")
env = dict(os.environ)
env["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;" + env["PATH"]

SIZES = [256, 512, 1024, 2048, 4096]
THREADS = [1, 2, 4, 6, 12]


def reps(n):
    return 7 if n <= 1024 else (5 if n == 2048 else 3)


rows = []


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    for line in r.stdout.splitlines():
        if line.count(",") == 6:
            print(line, flush=True)
            rows.append(line.split(","))
    if r.returncode:
        print("FAIL", cmd, r.stdout, r.stderr, flush=True)


for n in SIZES:
    for th in THREADS:
        run([f"{BIN}/cpu32.exe", "ikj", str(n), str(th), str(reps(n))])
        if n <= 2048:
            run([f"{BIN}/cpu32.exe", "ijk", str(n), str(th), str(reps(n))])
    for th in (1, 6, 12):
        run([f"{BIN}/cpu32.exe", "blk", str(n), str(th), str(reps(n))])
run([f"{BIN}/cpu32.exe", "ikj", "8192", "12", "2"])

for n in SIZES + [8192]:
    run([f"{BIN}/cuda32.exe", str(n), "10"])
    run([f"{BIN}/ocl32.exe", str(n), "10"])

for n in (512, 1024, 2048):
    for th in (1, 12):
        run([f"{BIN}/cpu64.exe", "ikj", str(n), str(th), "3"])
for n in (512, 1024, 2048, 4096):
    run([f"{BIN}/cuda64.exe", str(n), "5"])
    run([f"{BIN}/ocl64.exe", str(n), "5"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["impl", "prec", "N", "threads", "ms", "gflops", "relerr"])
    w.writerows(rows)
print("DONE")
