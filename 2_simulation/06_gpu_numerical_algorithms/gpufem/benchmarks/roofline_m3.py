"""G4: roofline of the gpufem kernels.

Two sources:
  --model (default)  operation and byte MODELS with the times measured by bench_m3_gpu.py (results/m3_cuda_pcg.csv,
                     m3_cuda_mf.csv). On Engaging the GPU performance counters are closed to users
                     (ncu: ERR_NVGPUCTRPERM, job 30221943), so this is the roofline we have:
                       CSR SpMV: 2 FLOP per nonzero; bytes = values + column indices + row pointers + x + y
                       matrix-free Q_p: FLOP counted from the loops of gpu_kernels.cu (Q1 3072, Q2 12960 per element);
                       bytes = geometry (10 numbers per quadrature point) + connectivity + x + y
                     Real traffic is higher (x gathered through the cache, y read and written by the scatter).
  --ncu FILES        Nsight Compute csv files (cluster/m3_profile_engaging.sh) where the counters are open:

Per kernel name (all launches summed): time, DRAM bytes, floating-point operations (add + mul + 2 fma, counted per
thread by the SASS counters), arithmetic intensity = operations / DRAM byte, achieved GFLOP/s and GB/s.
Ceilings drawn: the measured B200 bandwidth (saxpy, 16-byte loads, cluster/README.md) and the data-sheet values
(about 8 TB/s, 37 TFLOP/s FP64) given in docs/nvidia_workflow.tex.

Run:  python benchmarks/roofline_m3.py            (model)
      python benchmarks/roofline_m3.py --ncu results/M3/profile/ncu_*.csv
Writes results/m3_cuda_roofline.csv and results/m3_cuda_roofline.png
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from _common import RESULTS, write_csv  # noqa: E402

BW_MEASURED = 6425e9      # B/s, saxpy FP32 version 3, job 30211765
BW_SHEET = 8000e9         # B/s, data sheet (about)
FP64_SHEET = 37e12        # FLOP/s, data sheet


def read_ncu(path: Path):
    """Rows of an `ncu --csv --page raw` file (row 2 holds the units)."""
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    rows = list(csv.reader(lines[start:]))
    header = rows[0]
    units = rows[1]
    out = []
    for r in rows[2:]:
        if len(r) == len(header):
            out.append(dict(zip(header, r)))
    return out, dict(zip(header, units))


def number(text: str) -> float:
    text = text.replace(",", "").strip()
    return float(text) if text not in ("", "n/a") else 0.0


def scale(unit: str) -> float:
    """Factor to bytes or seconds for the units ncu prints."""
    table = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "nsecond": 1e-9, "usecond": 1e-6, "ns": 1e-9,
             "us": 1e-6, "ms": 1e-3, "s": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9,
             "msecond": 1e-3, "second": 1}
    return table.get(unit, 1)


def short_name(name: str) -> str:
    """'void mf_apply_colour<2, double>(int, ...)' -> 'mf_apply_colour<2, double>'."""
    name = re.sub(r"^void\s+", "", name)
    depth = 0
    for i, ch in enumerate(name):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            return name[:i]
    return name


def aggregate(paths):
    kernels = {}
    for path in paths:
        rows, units = read_ncu(Path(path))
        for r in rows:
            name = short_name(r["Kernel Name"])
            k = kernels.setdefault(name, dict(kernel=name, source=Path(path).name, launches=0, time_s=0.0,
                                              bytes=0.0, flop64=0.0, flop32=0.0, registers=0))
            k["launches"] += 1
            k["time_s"] += number(r["gpu__time_duration.sum"]) * scale(units["gpu__time_duration.sum"])
            k["bytes"] += number(r["dram__bytes_read.sum"]) * scale(units["dram__bytes_read.sum"])
            k["bytes"] += number(r["dram__bytes_write.sum"]) * scale(units["dram__bytes_write.sum"])
            k["flop64"] += number(r["sm__sass_thread_inst_executed_op_dadd_pred_on.sum"])
            k["flop64"] += number(r["sm__sass_thread_inst_executed_op_dmul_pred_on.sum"])
            k["flop64"] += 2 * number(r["sm__sass_thread_inst_executed_op_dfma_pred_on.sum"])
            k["flop32"] += number(r["sm__sass_thread_inst_executed_op_fadd_pred_on.sum"])
            k["flop32"] += number(r["sm__sass_thread_inst_executed_op_fmul_pred_on.sum"])
            k["flop32"] += 2 * number(r["sm__sass_thread_inst_executed_op_ffma_pred_on.sum"])
            k["registers"] = int(number(r["launch__registers_per_thread"]))
            k.setdefault("dram_pct", []).append(number(r["dram__throughput.avg.pct_of_peak_sustained_elapsed"]))
    out = []
    for k in kernels.values():
        flop = k["flop64"] + k["flop32"]
        k["precision"] = "FP64" if k["flop64"] >= k["flop32"] else "FP32"
        k["intensity"] = flop / k["bytes"] if k["bytes"] else float("nan")
        k["GFLOPs"] = flop / k["time_s"] / 1e9
        k["GBs"] = k["bytes"] / k["time_s"] / 1e9
        k["pct_measured_bw"] = 100 * k["bytes"] / k["time_s"] / BW_MEASURED
        pct = k.pop("dram_pct")
        k["dram_pct_of_peak"] = float(np.mean(pct))
        out.append(k)
    return sorted(out, key=lambda k: -k["time_s"])


def plot(kernels, path: Path, bw=BW_MEASURED, bw_label="roof: measured 6.4 TB/s, FP64 37 TFLOP/s", fp64=FP64_SHEET,
         sheet=True, title="gpufem kernels on one B200 (byte/FLOP model, measured times)"):
    fig, ax = plt.subplots(figsize=(10, 5))
    ai = np.logspace(-2, 2, 200)
    if fp64:
        ax.loglog(ai, np.minimum(ai * bw, fp64) / 1e9, "k-", lw=1.2, label=bw_label)
    else:
        ax.loglog(ai, ai * bw / 1e9, "k-", lw=1.2, label=bw_label)
    if sheet:
        ax.loglog(ai, np.minimum(ai * BW_SHEET, FP64_SHEET) / 1e9, "k--", lw=0.8, label="roof: data sheet 8 TB/s")
    colours = plt.get_cmap("tab20").colors
    for i, k in enumerate(kernels):
        if not np.isfinite(k["intensity"]) or k["intensity"] <= 0:
            continue
        marker = "o" if k["precision"] == "FP64" else "s"
        ax.loglog(k["intensity"], k["GFLOPs"], marker, ms=7, color=colours[i % 20], label=k["kernel"])
    ax.set_xlabel("arithmetic intensity (FLOP per DRAM byte)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(True, which="both", lw=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def mf_flops_per_element(p: int) -> int:
    """FLOP of one element in mf_element<P> (gpu_kernels.cu): sum factorisation forward and back for 3 components,
    the quadrature-point physics (gradient 54, strain 3, stress 78, test weights 54) and the scatter."""
    nd = p + 1
    nq = p + 1
    forward = 4 * nd**3 * nq + 6 * nd**2 * nq**2 + 6 * nq**3 * nd
    backward = 6 * nd * nq**3 + 6 * nd**2 * nq**2 + 4 * nd**3 * nq
    physics = 54 + 3 + 78 + 54
    return 3 * (forward + backward) + physics * nq**3 + 3 * nd**3


def model_points(pcg_csv: Path, mf_csv: Path):
    kernels = []
    with pcg_csv.open() as fh:
        rows = list(csv.DictReader(fh))
    big = max(rows, key=lambda r: int(r["dofs"]))
    nnz = float(big["nnz"])
    n = float(big["dofs"])
    for tag, item in (("64", 8), ("32", 4)):
        nbytes = (item + 4) * nnz + 4 * (n + 1) + 2 * item * n
        for kernel in ("vector", "scalar", "cusparse"):
            t = float(big[f"spmv_ms_{kernel}{tag}"]) / 1e3
            kernels.append(dict(kernel=f"CSR SpMV {kernel} FP{tag} (n={big['n']})", precision=f"FP{tag}",
                                time_s=t, bytes=nbytes, flop=2 * nnz))
    with mf_csv.open() as fh:
        rows = list(csv.DictReader(fh))
    for element in ("Q1", "Q2"):
        sub = [r for r in rows if r["element"] == element]
        nmax = max(int(r["n"]) for r in sub)
        for r in sub:
            if int(r["n"]) != nmax:
                continue
            p = int(element[1])
            ne = nmax**3
            item = 8 if r["dtype"] == "float64" else 4
            nbytes = ne * ((p + 1) ** 3 * 10 * item + (p + 1) ** 3 * 4) + 2 * item * int(r["dofs"])
            for scatter in ("colour", "atomic"):
                t = float(r[f"ms_gpu_{scatter}"]) / 1e3
                kernels.append(dict(kernel=f"MF {element} {scatter} FP{8 * item} (n={nmax})",
                                    precision=f"FP{8 * item}", time_s=t, bytes=nbytes,
                                    flop=ne * mf_flops_per_element(p)))
    for k in kernels:
        k["intensity"] = k["flop"] / k["bytes"]
        k["GFLOPs"] = k["flop"] / k["time_s"] / 1e9
        k["GBs"] = k["bytes"] / k["time_s"] / 1e9
        k["pct_measured_bw"] = 100 * k["bytes"] / k["time_s"] / BW_MEASURED
        k["pct_fp64_peak"] = 100 * k["flop"] / k["time_s"] / FP64_SHEET
        k["launches"] = 1
    return kernels


def inferred_peak_bandwidth(kernels):
    """Peak DRAM bandwidth of the profiled GPU from the counters: achieved bytes/s divided by the fraction of peak
    ncu reports, over the kernels that run above half of it (the streaming ones)."""
    values = [k["GBs"] * 1e9 / (k["dram_pct_of_peak"] / 100) for k in kernels if k["dram_pct_of_peak"] > 50]
    return float(np.median(values)) if values else float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncu", nargs="+", default=None)
    ap.add_argument("--label", default="", help="suffix of the output files, e.g. _h100")
    ap.add_argument("--gpu", default="B200")
    args = ap.parse_args()
    if args.ncu:
        kernels = aggregate(args.ncu)
        peak = inferred_peak_bandwidth(kernels)
        for k in kernels:
            k["pct_inferred_peak_bw"] = 100 * k["GBs"] * 1e9 / peak
        print(f"peak DRAM bandwidth from the counters: {peak / 1e12:.2f} TB/s")
    else:
        kernels = model_points(RESULTS / "m3_cuda_pcg.csv", RESULTS / "m3_cuda_mf.csv")
    print(f"{'kernel':<40} {'launches':>8} {'ms':>9} {'MB':>9} {'FLOP/B':>7} {'GFLOP/s':>9} {'GB/s':>7} {'% 6.4':>6}")
    for k in kernels:
        print(f"{k['kernel']:<40} {k['launches']:>8} {1e3 * k['time_s']:>9.3f} {k['bytes'] / 1e6:>9.1f} "
              f"{k['intensity']:>7.2f} {k['GFLOPs']:>9.1f} {k['GBs']:>7.0f} {k['pct_measured_bw']:>6.1f}")
    print("written", write_csv(kernels, f"m3_cuda_roofline{args.label}.csv"))
    png = RESULTS / f"m3_cuda_roofline{args.label}.png"
    if args.ncu:
        plot(kernels, png, bw=peak, bw_label=f"roof: peak DRAM {peak / 1e12:.2f} TB/s (from the counters)", fp64=None,
             sheet=False, title=f"gpufem kernels on one {args.gpu} (Nsight Compute counters)")
    else:
        plot(kernels, png)
    print("written", png)
