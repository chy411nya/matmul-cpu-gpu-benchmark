import os, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(base, "figures")
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "lines.markersize": 3.5, "legend.fontsize": 6.5, "legend.frameon": False})
D = {}
with open(os.path.join(base, "results", "results.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        D[(r["impl"], r["prec"], int(r["N"]), int(r["threads"]))] = (float(r["ms"]), float(r["gflops"]))
ms = lambda i, n, t=0, p="fp32": D[(i, p, n, t)][0]
gf = lambda i, n, t=0, p="fp32": D[(i, p, n, t)][1]
S = [256, 512, 1024, 2048, 4096]
G = S + [8192]
W = 3.0


def save(name):
    plt.tight_layout(pad=0.4)
    plt.savefig(os.path.join(out, name), dpi=300)
    plt.close()


TH = [1, 2, 4, 6, 12]
fig, a = plt.subplots(figsize=(W, 2.1))
t1 = ms("cpu_opt", 4096, 1)
s = [t1 / ms("cpu_opt", 4096, p) for p in TH]
a.plot(TH, TH, "k--", label="Ideal speedup")
a.plot(TH, s, "o-", color="C0", label="Speedup S")
a.set_xlabel("Number of threads P"); a.set_ylabel("Speedup S"); a.set_xticks(TH); a.grid(True, lw=0.3)
b = a.twinx()
b.plot(TH, [x / p * 100 for x, p in zip(s, TH)], "s:", color="C3", label="Efficiency E")
b.set_ylabel("Efficiency E, %"); b.set_ylim(0, 110)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, loc="upper left")
a.axvline(6, color="gray", lw=0.5, ls="-.")
save("fig1_pscaling.png")

fig, a = plt.subplots(figsize=(W, 2.9))
a.plot(G, [gf("cpu_opt", n, 12) for n in G], "o-", color="k", label="CPU optimised, 12 threads")
a.plot(G, [gf("cuda_naive_kernel", n) for n in G], "s-", label="CUDA naive")
a.plot(G, [gf("cuda_tiled_kernel", n) for n in G], "s--", label="CUDA tiled")
a.plot(G, [gf("opencl_tiled_kernel", n) for n in G], "x-", label="OpenCL tiled")
a.plot(G, [gf("cublas_kernel", n) for n in G], "d-", label="cuBLAS")
a.plot(G, [gf("cublas_total", n) for n in G], "d:", label="cuBLAS incl. transfers")
a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xticks(G); a.set_xticklabels(G)
a.set_xlabel("Matrix size N"); a.set_ylabel("Performance, GFLOPS"); a.grid(True, which="both", lw=0.3)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
save("fig2_gflops.png")

fig, a = plt.subplots(figsize=(W, 1.9))
xs = range(len(S)); w = 0.38
a.bar([x - w / 2 for x in xs], [ms("cuda_transfer", n) / ms("cuda_tiled_total", n) * 100 for n in S], w, label="CUDA tiled", color="0.35")
a.bar([x + w / 2 for x in xs], [ms("cuda_transfer", n) / ms("cublas_total", n) * 100 for n in S], w, label="cuBLAS", color="0.75")
a.set_xticks(list(xs)); a.set_xticklabels(S); a.set_xlabel("Matrix size N"); a.set_ylabel("PCIe share of total time, %")
a.set_ylim(0, 100); a.grid(True, axis="y", lw=0.3); a.legend(loc="upper right")
save("fig3_transfer.png")

fig, a = plt.subplots(figsize=(W, 2.0))
ns = [512, 1024, 2048]; w = 0.2
lab = [("cpu_opt", 12, "CPU optimised, 12 threads", "0.85"), ("cuda_tiled_kernel", 0, "CUDA tiled", "0.6"),
       ("cublas_kernel", 0, "cuBLAS", "0.35"), ("opencl_tiled_kernel", 0, "OpenCL tiled", "0.1")]
for i, (im, th, lb, c) in enumerate(lab):
    a.bar([x + (i - 1.5) * w for x in range(3)], [gf(im, n, th, "fp64") for n in ns], w, label=lb, color=c, edgecolor="k", linewidth=0.3)
a.axhline(350, color="k", ls="--", lw=0.6); a.text(-0.4, 365, "GPU FP64 peak, about 350", fontsize=6.5)
a.set_ylim(0, 450); a.set_xticks(range(3)); a.set_xticklabels(ns); a.set_xlabel("Matrix size N"); a.set_ylabel("Performance, GFLOPS")
a.grid(True, axis="y", lw=0.3); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
save("fig4_fp64.png")
print("ok")
