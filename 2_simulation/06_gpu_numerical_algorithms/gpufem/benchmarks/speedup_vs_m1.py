"""GPU against the M1: every GPU row next to its CPU twin on the identical problem.

Inputs: results/mac_m1/*.csv (bench_cpu_twins.py on the Mac, Apple M1 Pro, 10 cores), results/*.csv (B200, MIT
Engaging) and results/h100/*.csv (H100, RWTH CLAIX). Output: results/speedup_vs_m1.csv (every row) and
results/speedup_vs_m1.md (the largest size of each family). "x faster than the M1" = t_M1 / t_GPU; iterations
"equal" when the M1 and both GPUs converge in the same number of iterations.

Run:  python benchmarks/speedup_vs_m1.py
"""
import csv
import re

from _common import RESULTS, hms, write_csv

DIRS = {"M1": RESULTS / "mac_m1", "B200": RESULTS, "H100": RESULTS / "h100"}


def read(where, name):
    path = DIRS[where] / name
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def fmt(t):
    """0h00m00s from one second up; ms (or µs) below."""
    if t is None:
        return "not run"
    if t >= 1.0:
        return hms(t)
    if t >= 1e-3:
        return f"{1e3 * t:.1f} ms"
    return f"{1e6 * t:.0f} µs"


def ratio(t_m1, t_gpu):
    if t_m1 is None or t_gpu is None or t_gpu <= 0:
        return ""
    return f"{t_m1 / t_gpu:.1f}x"


def index(rows, key):
    return {key(r): r for r in rows}


def cuda_cpp_times(log):
    """RESULT lines of the CUDA C++ program (first of each pair = atomic dot products): n -> (iterations, seconds)."""
    out = {}
    if not log.exists():
        return out
    seen = set()
    for line in log.read_text().splitlines():
        if line.startswith("RESULT "):
            f = line.split()
            n_rows = int(f[1])
            if n_rows in seen:
                continue
            seen.add(n_rows)
            out[n_rows] = (int(f[6]), float(f[8]) / 1e3)
    return out


def build():
    rows = []

    def add(part, problem, method, t, its, dofs):
        its_set = {v for v in its.values() if v not in (None, "")}
        rows.append(dict(part=part, problem=problem, method=method, dofs=dofs,
                         M1=fmt(t["M1"]), B200=fmt(t["B200"]), H100=fmt(t["H100"]),
                         B200_x_faster_than_M1=ratio(t["M1"], t["B200"]), H100_x_faster_than_M1=ratio(t["M1"], t["H100"]),
                         iterations="/".join(str(its.get(k, "")) for k in ("M1", "B200", "H100")),
                         iterations_equal=("yes" if len(its_set) == 1 and len(its) == 3 else
                                           ("no" if len(its_set) > 1 else "")),
                         t_M1_s=t["M1"], t_B200_s=t["B200"], t_H100_s=t["H100"]))

    # ---- Jacobi-PCG on the M1 problem (bench_m3_gpu part pcg), assembly, SpMV
    m1 = index(read("M1", "m3_cuda_pcg.csv"), lambda r: int(r["n"]))
    gpu = {g: index(read(g, "m3_cuda_pcg.csv"), lambda r: int(r["n"])) for g in ("B200", "H100")}
    cpp = {"B200": cuda_cpp_times(RESULTS / "M3" / "engaging" / "m3gpu_30221936.txt"),
           "H100": cuda_cpp_times(RESULTS / "h100" / "logs" / "m3gpu_5976585.txt")}
    for n in sorted(set(gpu["B200"]) | set(m1)):
        b = gpu["B200"].get(n)
        h = gpu["H100"].get(n)
        c = m1.get(n)
        dofs = (b or c)["dofs"]
        prob = f"M1 problem n={n}"
        add("pcg", prob, "Jacobi-PCG (CuPy on GPU, C++ on M1)",
            dict(M1=float(c["t_pcg_cpu"]) if c else None, B200=float(b["t_pcg_gpu"]) if b else None,
                 H100=float(h["t_pcg_gpu"]) if h else None),
            dict(M1=c["its_cpu"] if c else None, B200=b["its_gpu"] if b else None, H100=h["its_gpu"] if h else None),
            dofs)
        nr = int(dofs)
        add("pcg", prob, "Jacobi-PCG (CUDA C++ on GPU, C++ on M1)",
            dict(M1=float(c["t_pcg_cpu"]) if c else None,
                 B200=cpp["B200"].get(nr, (None, None))[1], H100=cpp["H100"].get(nr, (None, None))[1]),
            dict(M1=c["its_cpu"] if c else None, B200=cpp["B200"].get(nr, (None,))[0],
                 H100=cpp["H100"].get(nr, (None,))[0]), dofs)
        add("pcg", prob, "Hex8 assembly into CSR",
            dict(M1=float(c["t_asm_cpu"]) if c else None, B200=float(b["t_asm_gpu"]) if b else None,
                 H100=float(h["t_asm_gpu"]) if h else None), {}, dofs)
        add("pcg", prob, "SpMV FP64 (cuSPARSE on GPU, C++ on M1)",
            dict(M1=float(c["spmv_ms_cpu"]) / 1e3 if c else None,
                 B200=float(b["spmv_ms_cusparse64"]) / 1e3 if b else None,
                 H100=float(h["spmv_ms_cusparse64"]) / 1e3 if h else None), {}, dofs)

    # ---- matrix-free apply
    key = lambda r: (r["element"], int(r["n"]), r["dtype"])
    m1 = index(read("M1", "m3_cuda_mf.csv"), key)
    gpu = {g: index(read(g, "m3_cuda_mf.csv"), key) for g in ("B200", "H100")}
    for k in sorted(set(gpu["B200"]) | set(m1)):
        b, h, c = gpu["B200"].get(k), gpu["H100"].get(k), m1.get(k)
        add("mf", f"{k[0]} n={k[1]} {k[2]}", "matrix-free apply (atomic scatter on GPU)",
            dict(M1=float(c["ms_cpu"]) / 1e3 if c else None, B200=float(b["ms_gpu_atomic"]) / 1e3 if b else None,
                 H100=float(h["ms_gpu_atomic"]) / 1e3 if h else None), {}, (b or c)["dofs"])

    # ---- multigrid (bench_m3_gpu part mg)
    key = lambda r: (int(r["n"]), r["fine"], r["cycle"], r["solver"])
    m1 = index(read("M1", "m3_cuda_mg.csv"), key)
    gpu = {g: index(read(g, "m3_cuda_mg.csv"), key) for g in ("B200", "H100")}
    for k in sorted(set(gpu["B200"]) | set(m1)):
        b, h, c = gpu["B200"].get(k), gpu["H100"].get(k), m1.get(k)
        add("mg", f"distorted n={k[0]} {k[1]}", f"{k[3]} + {k[2]} V-cycle",
            dict(M1=float(c["t_solve_cpu"]) if c else None, B200=float(b["t_solve_gpu"]) if b else None,
                 H100=float(h["t_solve_gpu"]) if h else None),
            dict(M1=c["its_cpu"] if c else None, B200=b["its_gpu"] if b else None, H100=h["its_gpu"] if h else None),
            (b or c)["dofs"])

    # ---- method comparison
    key = lambda r: (int(r["n"]), float(r["amplitude"]), r["method"])
    m1 = index(read("M1", "m3_methods.csv"), key)
    gpu = {g: index(read(g, "m3_methods.csv"), key) for g in ("B200", "H100")}
    for k in sorted(set(gpu["B200"]) | set(m1)):
        b, h, c = gpu["B200"].get(k), gpu["H100"].get(k), m1.get(k)
        add("methods", f"n={k[0]} {'box' if k[1] == 0 else 'distorted'}", k[2],
            dict(M1=float(c["t_solve"]) if c else None, B200=float(b["t_solve"]) if b else None,
                 H100=float(h["t_solve"]) if h else None),
            dict(M1=c["iterations"] if c else None, B200=b["iterations"] if b else None,
                 H100=h["iterations"] if h else None), (b or c)["dofs"])
    return rows


def markdown(rows):
    """The largest problem of each part with an M1 time, all methods of the method comparison at that size."""
    lines = ["| part | problem | method | M1 | B200 | H100 | B200 x faster than M1 | H100 x faster than M1 | iterations M1/B200/H100 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for part in ("pcg", "mf", "mg", "methods"):
        sub = [r for r in rows if r["part"] == part and r["t_M1_s"] is not None]
        if not sub:
            continue
        big = max(int(r["dofs"]) for r in sub)
        for r in sub:
            if int(r["dofs"]) != big and not (part == "mf"):
                continue
            if part == "mf" and int(re.search(r"n=(\d+)", r["problem"]).group(1)) != max(
                    int(re.search(r"n=(\d+)", x["problem"]).group(1)) for x in sub):
                continue
            lines.append(f"| {part} | {r['problem']} | {r['method']} | {r['M1']} | {r['B200']} | {r['H100']} | "
                         f"{r['B200_x_faster_than_M1']} | {r['H100_x_faster_than_M1']} | {r['iterations']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    rows = build()
    print("written", write_csv(rows, "speedup_vs_m1.csv"))
    table = markdown(rows)
    print(table)
