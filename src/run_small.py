import subprocess, os, csv

here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ)
env["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;" + env["PATH"]
rows = []


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, env=env).stdout
    for l in out.splitlines():
        if l.count(",") == 6:
            print(l, flush=True)
            rows.append(l.split(","))


for n in (32, 64, 128):
    for th in (1, 12):
        run([os.path.join(here, "bin", "cpu32_avx2.exe"), "opt", str(n), str(th), "200"])
    run([os.path.join(here, "bin", "cuda32.exe"), str(n), "50"])
with open(os.path.join(here, "..", "results", "results_small.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["impl", "prec", "N", "threads", "ms", "gflops", "relerr"])
    w.writerows(rows)
