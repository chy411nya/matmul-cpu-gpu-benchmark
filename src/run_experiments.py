import subprocess, os, csv

here = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(here, "bin")
RES = os.path.join(here, "..", "results")
env = dict(os.environ)
env["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;" + env["PATH"]

SIZES = [256, 512, 1024, 2048, 4096]
THREADS = [1, 2, 4, 6, 12]
HEADER = ["impl", "prec", "N", "threads", "ms", "gflops", "relerr", "ms_min", "ms_max", "ms_std", "reps"]
rows = []


def run(exe, *args):
    r = subprocess.run([os.path.join(BIN, exe)] + [str(a) for a in args], capture_output=True, text=True, env=env, check=True)
    for line in r.stdout.splitlines():
        if line.count(",") == len(HEADER) - 1:
            print(line, flush=True)
            row = line.split(",")
            if row[0] == "cuda_transfer":
                row[5] = "0"
            rows.append(row)


def save(name):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


# small sizes, break-even analysis
for n in (32, 64, 128):
    for th in (1, 12):
        run("cpu32_avx2.exe", "opt", n, th, 200)
    run("cuda32.exe", n, 50)
save("results_small.csv")
rows.clear()

# equal tile sizes, to explain the CUDA / OpenCL difference
for n in (1024, 2048, 4096, 8192):
    run("cuda32_t16.exe", n, 10)
    run("ocl32_t32.exe", n, 10)
save("results_tile.csv")
rows.clear()

# GPU
for n in SIZES + [8192]:
    run("cuda32.exe", n, 10)
    run("ocl32.exe", n, 10)
for n in (512, 1024, 2048, 4096):
    run("cuda64.exe", n, 10)
    run("ocl64.exe", n, 10)
save("results.csv")

# CPU
for n in SIZES:
    for th in THREADS:
        run("cpu32_avx2.exe", "opt", n, th, 10)
        run("cpu32.exe", "ikj", n, th, 10 if n <= 2048 else 5)
        if n <= 2048:
            run("cpu32.exe", "ijk", n, th, 10 if n <= 1024 else 5)
    for th in (1, 6, 12):
        run("cpu32.exe", "blk", n, th, 10 if n <= 2048 else 5)
    save("results.csv")
run("cpu32_avx2.exe", "opt", 8192, 12, 5)
run("cpu32.exe", "ikj", 8192, 12, 3)
for n in (512, 1024, 2048, 4096):
    for th in (1, 12):
        run("cpu64_avx2.exe", "opt", n, th, 10)
        if n <= 2048:
            run("cpu64.exe", "ikj", n, th, 5)
save("results.csv")
print("DONE")
