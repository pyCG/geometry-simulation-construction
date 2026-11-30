"""The linear-solver combinations of the device Newton loop (fesolver/gpu_solvers.py) on the v10 module: the list, the job steps
and the results table.

    python outputs/gpu/combos.py list                         # every combination, its id, its switches, "not applicable: <reason>"
    python outputs/gpu/combos.py steps --list first --gpu H100 --out S.sh                 # the first list: D1, D2, K01, K03, K05
    python outputs/gpu/combos.py steps --list short --gpu H100 --out S.sh                 # CLAIX: the short list, one job
    python outputs/gpu/combos.py steps --list full --gpu B200 --parts 2 --out S            # Engaging: S_part1.sh, S_part2.sh
    python outputs/gpu/combos.py collect RUNS --ref RUNS/D1 --out outputs/gpu/combos_v10_h100

Ids (24 Nov 2026): D1-D2 direct (assembled x fp64, mixed), D3-D4 direct with the matrix-free operator (not applicable);
K01-K64 Krylov in the order solver > preconditioner > operator > precision with solver pcg, pipelined, sstep (s = 4), gmres
(restart 50), preconditioner factor, amg, jacobi, chebyshev, operator assembled, mf, precision fp64, mixed; S1-S4 dd (PCG with
two-level additive Schwarz, 16 parts) x operator x precision.

Every run is the whole v10 simulation through the step recorder (python -m wbpipe record), so it can be opened in the WB-Workflow.
A run gets a wall-time cap of CAP_FACTOR x the solve time of D1 (measured first in the same job); at the cap it is stopped and
recorded as "too slow, stopped at step k". A linear solve that fails (fesolver.gpu_solvers.LinearSolveFailed) ends the run, recorded
as "failed at step k, iteration i"."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fesolver import gpu_solvers as gs  # noqa: E402

CASE = "WB1.0_module_Hex20R_M7_fast_nl_case.json"     # the v10 module (simulations/; copied into the cluster tree's outputs/gpu/cases)
NAME = "WB1.0_module_Hex20R_M7_fast"
CAP_FACTOR = 3.0
# the CLAIX short list (fits about 0.8 GPU-h with the phase profile; coordinator, 24 Nov 2026) and the full list for Engaging
SHORT = ["D1", "D2", "K01", "K03", "K05", "K09", "K17", "K33", "K49", "S1"]
# the first list (coordinator's selection from the measured evidence, outputs/gpu/selection/factorial_selection.pdf, 24 Nov 2026):
# on v10 now D1, D2, K01, K03, K05 and the placement study; K02, K04, K06-K16 dropped (dominated or failed); K17-K64 and S1-S4 later
# (multi-GPU, assemblies, consistent tangent), their runs deferred to Engaging
FIRST = ["D1", "D2", "K01", "K03", "K05"]
# the placement runs (on the D1 configuration): P1 the profiled run (FE_PROFILE, shadows every 10th call; its own time is not a
# benchmark time), P2 the M7 law on the CPU, P3 the rovings on the GPU; with D1 (law GPU, rovings CPU) they prove the placement
# P1, P2 keep the rovings on the CPU (as they ran on 24 Nov 2026) now that the device path puts them on the GPU by default (26 Nov 2026);
# D1 of the runs before 26 Nov is FE_DEVICE_D1=1, the plain device path; D1 from 26 Nov is the GPU-only path (= P3)
PLACEMENT = {"P1": {"FE_PROFILE": "1", "FE_PROFILE_EVERY": "10", "FE_DEVICE_PLACE": "rovings:cpu"}, "P2": {"FE_DEVICE_PLACE": "law:cpu,rovings:cpu"},
             "P3": {"FE_DEVICE_PLACE": "rovings:gpu"}}


def combos():
    """Every combination with its id: dict(id, solver, prec, op, precision, env, reason); reason None = it runs."""
    out = []
    k = 0
    for op in gs.OPS:
        for precision in gs.PRECISIONS:
            k += 1
            out.append(_row(f"D{k}", "direct", "none", op, precision))
    k = 0
    for solver in gs.KRYLOV:
        for prec in gs.PRECS:
            for op in gs.OPS:
                for precision in gs.PRECISIONS:
                    k += 1
                    out.append(_row(f"K{k:02d}", solver, prec, op, precision))
    k = 0
    for op in gs.OPS:
        for precision in gs.PRECISIONS:
            k += 1
            out.append(_row(f"S{k}", "dd", "none", op, precision))
    return out


def _row(cid, solver, prec, op, precision):
    reason = gs.not_applicable(solver, prec, op, precision)
    env = {"FE_LINSOLVE": "cudss", "FE_DEVICE": "gpu", "FE_WARP_DEVICE": "cuda", "FE_DEVICE_SOLVER": solver, "FE_DEVICE_OP": op,
           "FE_DEVICE_PRECISION": precision}
    if prec != "none":
        env["FE_DEVICE_PREC"] = prec
    label = solver if prec == "none" else f"{solver} + {prec}"
    return dict(id=cid, solver=solver, prec=prec, op=op, precision=precision, label=f"{label}, {op}, {precision}", env=env, reason=reason)


# --------------------------------------------------------------------------------------------- list
def cmd_list(a):
    rows = combos()
    n_ok = 0
    for r in rows:
        if r["reason"] is None:
            n_ok += 1
            print(f"{r['id']:4s} {r['label']}")
        else:
            print(f"{r['id']:4s} {r['label']}  -> not applicable: {r['reason']}")
    print(f"{n_ok} run, {len(rows) - n_ok} not applicable, {len(rows)} in all")


# --------------------------------------------------------------------------------------------- steps
STEPS_HEAD = """## outputs/gpu/combos.py steps: the v10 combinations, one after the other on this node (sourced by gpu_claix.sh or
## gpu_engaging.sh, which set PY and ROOT; python -m wbpipe needs ROOT/14_Production/wbpipe in the tree)
CASES=%(case_dir)s
RUNS=$HOME/gpu_fe/runs/combos_v10_%(gpu)s
mkdir -p $RUNS
export PYTHONPATH=$ROOT/14_Production:$PYTHONPATH
combo () {   # id, cap seconds (0 = none), env...
  id=$1; cap=$2; shift 2
  D=$RUNS/$id
  if [ -f $D/done.txt ]; then echo "== $id done before"; return; fi
  rm -rf $D; mkdir -p $D
  sed "s/\\"name\\": *\\"[^\\"]*\\"/\\"name\\": \\"%(name)s_%(gpu)s_$id\\"/" $CASES/%(case)s > $D/case.json
  echo "== $id $(date +%%H:%%M:%%S) cap ${cap}s"
  t0=$(date +%%s)
  if [ "$cap" -gt 0 ]; then
    env "$@" FE_DEVICE_SOLVER_STATS=$D/solver_stats.json timeout --signal=TERM ${cap}s $PY -m wbpipe record $D/case.json --out $D > $D/log.txt 2>&1
  else
    env "$@" FE_DEVICE_SOLVER_STATS=$D/solver_stats.json $PY -m wbpipe record $D/case.json --out $D > $D/log.txt 2>&1
  fi
  rc=$?
  echo "$rc $(( $(date +%%s) - t0 ))" > $D/done.txt
  grep -E "stopped at step|LinearSolveFailed|device:|Error" $D/log.txt | tail -3
}
"""


def cmd_steps(a):
    """One steps file per part (``--parts`` jobs side by side, each on its own GPU): part 1 runs D1 first, the other parts wait until
    D1 is done (its solve time sets the cap of every run), then each part takes every parts-th id of the list."""
    rows = {r["id"]: r for r in combos()}
    if a.ids:
        ids = [i.strip() for i in a.ids.split(",") if i.strip()]
    elif a.list == "first":
        ids = list(FIRST) + list(PLACEMENT)
    elif a.list == "short":
        ids = list(SHORT)
    else:
        ids = [r["id"] for r in combos()]
    rest = [i for i in ids if i != "D1"]
    outs = []
    for part in range(a.parts):
        mine = rest[part::a.parts]
        out = a.out if a.parts == 1 else f"{a.out}_part{part + 1}.sh"
        _write_steps(out, mine, rows, a, first=(part == 0))
        outs.append(out)
    print("wrote", ", ".join(outs), f"({len(ids)} ids incl. D1, {a.parts} part(s))")


def _write_steps(out, ids, rows, a, first):
    lines = [STEPS_HEAD % dict(name=NAME, case=CASE, gpu=a.gpu, case_dir=a.case_dir)]
    d1 = rows["D1"]
    if first:
        lines.append("combo D1 0 " + " ".join(f"{k}={v}" for k, v in d1["env"].items()))
    else:
        lines.append("# D1 runs in part 1: wait for it (every 60 s)")
        lines.append("while [ ! -f $RUNS/D1/done.txt ]; do sleep 60; done")
    lines.append("# the cap of every later run: CAP_FACTOR x the solve time of D1 (the run's seconds minus the recorder's seconds)")
    lines.append(f"CAP=$($PY -c \"import json,glob; m=json.load(open(glob.glob('$RUNS/D1/*_nl_meta.json')[0])); "
                 f"print(int({a.cap_factor} * (m['seconds'] - m.get('record_seconds', 0.0)) + 60))\" 2>/dev/null)")
    lines.append('if [ -z "$CAP" ]; then CAP=1800; echo "D1 has no finished run: the cap falls back to 1800 s"; fi')
    lines.append('echo "cap for the other runs: ${CAP}s"')
    for i in ids:
        if i == "D1":
            continue
        if i in PLACEMENT:
            env = dict(rows["D1"]["env"])
            env.update(PLACEMENT[i])
            extra = " FE_PROFILE_OUT=$RUNS/P1/profile.json" if i == "P1" else ""
            cap = "0" if i == "P1" else "$CAP"                  # the profiled run is slower by its shadows: no cap
            lines.append(f"combo {i} {cap} " + " ".join(f"{k}={v}" for k, v in env.items()) + extra)
            continue
        r = rows[i]
        if r["reason"] is not None:
            lines.append(f"# {i} not applicable: {r['reason']}")
            continue
        lines.append(f"combo {i} $CAP " + " ".join(f"{k}={v}" for k, v in r["env"].items()))
    Path(out).write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------- collect
def hms(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


STEP_RE = re.compile(r"step (\d+) of (\d+)")


def _meta(folder):
    m = next(Path(folder).glob("*_nl_meta.json"), None)
    return None if m is None else json.loads(m.read_text())


def _log_facts(folder):
    """From the log of a run that did not finish: the last step it reached, and the failure message."""
    p = Path(folder) / "log.txt"
    if not p.exists():
        return None, None, None
    text = p.read_text(errors="replace")
    steps = [int(m.group(1)) for m in STEP_RE.finditer(text)]
    fail = None
    for line in text.splitlines():
        if "LinearSolveFailed" in line:
            fail = line.strip()
    dev = None
    for line in text.splitlines():
        if line.strip().startswith("device:"):
            dev = line.strip()
    return (max(steps) if steps else 0), fail, dev


def regimes(F):
    """pre-peak / cracked / post-peak step ranges of the reference curve: pre-peak = up to the first step past 50 % of the peak,
    cracked = from there to the peak, post-peak = after the peak."""
    F = np.asarray(F, float)
    k_peak = int(np.argmax(F))
    above = np.flatnonzero(F >= 0.5 * F[k_peak])
    k_half = int(above[0]) if len(above) else k_peak
    return dict(pre=(0, k_half), cracked=(k_half, k_peak + 1), post=(k_peak + 1, len(F)))


def cmd_collect(a):
    ref = _meta(a.ref)
    if ref is None:
        raise SystemExit(f"no meta in {a.ref}")
    cref = ref["curve"]
    tol = float(ref.get("analysis", {}).get("tol", 0.05))
    Fr = np.asarray(cref["F"], float)
    okr = np.asarray(cref["resid"]) <= tol
    reg = regimes(Fr)
    rows = []
    for r in combos():
        row = dict(id=r["id"], label=r["label"], solver=r["solver"], prec=r["prec"], op=r["op"], precision=r["precision"])
        if r["reason"] is not None:
            row["status"] = f"not applicable: {r['reason']}"
            rows.append(row)
            continue
        folder = Path(a.runs) / r["id"]
        done = folder / "done.txt"
        if not done.exists():
            row["status"] = "not run"
            rows.append(row)
            continue
        rc, wall = [int(x) for x in done.read_text().split()]
        m = _meta(folder)
        last_step, fail, dev = _log_facts(folder)
        st_path = folder / "solver_stats.json"
        row["solver_stats"] = json.loads(st_path.read_text()).get("stats") if st_path.exists() else None
        row["device"] = dev
        if m is None or not m.get("done", False):
            # the log prints a step line when the step is done: the run stopped inside the step after the last one printed
            if rc == 124:
                row["status"] = f"too slow, stopped in step {last_step + 1} (cap)"
            elif fail is not None:
                row["status"] = f"failed in step {last_step + 1}: {fail}"
            else:
                row["status"] = f"ended at step {last_step} (exit {rc})"
            row["wall"] = hms(wall)
            rows.append(row)
            continue
        solve = m["seconds"] - m.get("record_seconds", 0.0)
        c = m["curve"]
        F = np.asarray(c["F"], float)
        ok = np.asarray(c["resid"]) <= tol
        k = min(len(F), len(Fr))
        both = ok[:k] & okr[:k]
        row.update(status="ok", seconds=solve, time=hms(solve), steps=len(F), steps_eq=int(ok.sum()),
                   newton=int(np.sum(c["iters"])), F_peak_kN=float(F[ok].max() / 1e3) if ok.any() else None)
        if both.any():
            row["max_dF_rel"] = float(np.max(np.abs(F[:k][both] - Fr[:k][both]) / np.abs(Fr[:k][both])))
        row["per_regime_newton"] = {}
        its = np.asarray(c["iters"])
        for name, (i0, i1) in reg.items():
            row["per_regime_newton"][name] = int(its[i0:min(i1, len(its))].sum())
        rows.append(row)
    ref_solve = ref["seconds"] - ref.get("record_seconds", 0.0)
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(dict(reference=a.ref, reference_solve=ref_solve, regimes=reg, rows=rows), indent=1))
    head = ("| id | combination | status | solve time | x vs D1 | Newton its | linear its (max) / builds | max dF/F vs D1 | peak [kN] |",
            "|---|---|---|---|---|---|---|---|---|")
    lines = list(head)
    for row in rows:
        if row.get("status") != "ok":
            lines.append(f"| {row['id']} | {row['label']} | {row['status']} | {row.get('wall', '')} | | | | | |")
            continue
        s = row.get("solver_stats") or {}
        lin = f"{s.get('iterations', '')} ({s.get('its_max', '')}) / {s.get('builds', '')}" if s else ""
        dF = "" if row.get("max_dF_rel") is None else f"{100 * row['max_dF_rel']:.2g} %"
        pk = "" if row.get("F_peak_kN") is None else f"{row['F_peak_kN']:.2f}"
        lines.append(f"| {row['id']} | {row['label']} | ok | {row['time']} | {ref_solve / row['seconds']:.2f}x | {row['newton']} | {lin} | {dF} | {pk} |")
    lines.append("")
    lines.append("Ranking per regime (Newton iterations of the steps of the reference regime; fewer = the linear solve did not slow Newton):")
    for name in reg:
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        ok_rows.sort(key=lambda r: r["seconds"])
        lines.append(f"- {name} (steps {reg[name][0] + 1}-{reg[name][1]}): " +
                     ", ".join(f"{r['id']} {r['per_regime_newton'][name]}" for r in ok_rows[:10]))
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="combos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("steps")
    p.add_argument("--ids", default="", help="comma-separated ids (overrides --list)")
    p.add_argument("--list", choices=["first", "short", "full"], default="first")
    p.add_argument("--parts", type=int, default=1, help="jobs side by side (Engaging: 2 GPUs per user)")
    p.add_argument("--gpu", default="H100", help="tag in the run names: H100 (CLAIX) or B200 (Engaging)")
    p.add_argument("--case-dir", default="$ROOT/10_Modeling/outputs/gpu/cases")
    p.add_argument("--out", required=True)
    p.add_argument("--cap-factor", type=float, default=CAP_FACTOR)
    p = sub.add_parser("collect")
    p.add_argument("runs")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"list": cmd_list, "steps": cmd_steps, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
