"""The run configuration: one YAML file, checked by pydantic before anything runs.

A wrong key, a bound in the wrong order or an unknown law stops the run at once with the line that is wrong, instead of
an error an hour into a solver campaign.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Bounds(_Strict):
    lo: float
    hi: float

    @model_validator(mode="after")
    def _order(self):
        if not self.lo < self.hi:
            raise ValueError(f"lower bound {self.lo} must be below upper bound {self.hi}")
        return self


class DesignSpace(_Strict):
    """Free variables a, b [mm] and gamma [rad]; c follows from the flat-dihedral condition c = a (1 - sin g) / cos^2 g,
    as in 12_MDO; e_x, e_y, h are fixed."""
    a: Bounds = Bounds(lo=100.0, hi=200.0)
    b: Bounds = Bounds(lo=250.0, hi=400.0)
    gamma: Bounds = Bounds(lo=0.45, hi=0.65)
    e_x: float = 40.0
    e_y: float = 20.0
    h: float = 15.0
    n_designs: int = Field(12, ge=3, le=5000)
    seed: int = 1
    include_reference: bool = True          # WB2.0 (a 120, b 330, gamma 0.524) as design 000, the anchor of every run


class Material(_Strict):
    """WB2.0 LC3 concrete and carbon rovings, final calibration on the tension coupons (fesolver.presets.wb20_material)."""
    preset: Literal["wb20"] = "wb20"


class Sensitivity(_Strict):
    """The design sensitivities of every design (user, 29 Nov 2026: "use it", "it should be already integrated in the workflow"):
    the response differentiated along the fixed-topology mesh X(p) (fesolver/param_mesh.py) with the base roving pieces moved with
    the mesh (fesolver/param_rovings.py). "ddm": the elastic stiffness k, the first step F_1 and the first-cracking force F_cr by
    direct differentiation (fesolver/sensitivity.py: one solve per parameter with the base factor, cheap); "fd": the whole F-w
    curve and the largest force F_max by central differences of runs at p (1 +- delta) on the frozen topology (2 runs per
    parameter, 4 with ``half``: the check that the derivative is resolved); "both". c is not a parameter (alone it tilts the end
    walls, which the swept mesher cannot mesh); a and gamma move with c on the flat rule c_flat(a, gamma)."""
    method: Literal["off", "ddm", "fd", "both"] = "off"
    params: list[Literal["a", "b", "e_x", "e_y", "gamma", "h"]] = Field(default_factory=lambda: ["a", "b", "e_x", "gamma", "h"])
    delta: float = Field(0.01, gt=0.0, le=0.05)         # the relative step of the FD runs (b, e_x, e_y, h)
    delta_flat: float = Field(0.005, gt=0.0, le=0.05)   # ... of a and gamma (on the flat rule their topology holds less far)
    half: bool = True                                    # the FD runs again at delta / 2 (the derivative resolved where both agree)

    @model_validator(mode="after")
    def _off(self):
        if self.method == "off" and self != Sensitivity.model_construct(**_SENS_DEFAULT):
            return Sensitivity.model_construct(**_SENS_DEFAULT)                 # off: one identity, whatever the other keys say
        return self


_SENS_DEFAULT = dict(method="off", params=["a", "b", "e_x", "gamma", "h"], delta=0.01, delta_flat=0.005, half=True)


class Solver(_Strict):
    law: Literal["linear", "elastic", "c2", "m7"] = "m7"   # "elastic": everything linear in the nonlinear solver (wbpipe.elastic)
    mesh_size: float = Field(22.5, gt=2.0)          # mm, the mesh of the ATENA deck of run 000
    n_steps: int = Field(30, ge=2)
    w_imposed: float = Field(18.0, gt=0.0)          # mm, imposed deflection of the load band
    processes: int = Field(2, ge=1)
    fields: bool = True                             # surface fields of every step for the web page (off: only the curve)
    max_iter: int = Field(40, ge=5)                 # iterations per step before the best iterate is kept (nlrun: 40)
    stop_drop: float = Field(0.8, ge=0.0, lt=1.0)   # the run ends at failure: the force in equilibrium below this share of its peak (0: run to w)
    w_max: float = Field(0.0, ge=0.0)               # a design that has not failed at w_imposed is solved again with more w, up to w_max (0: never)
    w_growth: float = Field(1.1, gt=1.0)            # the factor on w of each new attempt (user: "increase 10% until it fails"); the step size stays
    mesh_profile: Literal["default", "tailored"] = "default"   # "tailored": Hex27, wedge tips, textile node planes, l_e = k x roving spacing (fesolver/tailored_mesh.py, 28 Nov 2026)
    # the path following and the crack band of the tailored campaign (user, 28 Nov 2026: "for all points from 1 to 16 do it"):
    # analysis.control of fesolver.nonlinear.solve ("indirect": on the dissipated energy, past snap-backs) and analysis.band
    # ("point": the crack band of every Gauss point, Hex27 on the CPU only)
    control: Literal["displacement", "arclength", "indirect"] = "displacement"
    band: Literal["element", "point"] = "element"
    # the textile layers through the thickness (user, 28 Nov 2026: "I need to be able to define the height of the reinforcement
    # along the cross-section" and "define more than one layer along the thickness"): heights z [mm] above the underside of the
    # plate, one per layer, e.g. [5.0, 10.0]; empty = the recorded layers (scaled with h). Every z must lie inside 0 < z < h of a
    # design (checked in the geometry stage); the tailored mesh puts a node plane at every z.
    layers: list[float] = Field(default_factory=list)
    # the two versions of every simulation (user, 28 Nov 2026: "the whole simulation need to run on two versions, complete on CPU or
    # complete on GPU"): "cpu" = the CPU path (CHOLMOD, no device code); "gpu" = the GPU-only path, combo D1 (law, rovings, forces,
    # tangent and cuDSS on the device; the one-time setup, geometry and mesh on the CPU of the node: user, 28 Nov 2026: "you can let
    # geometry and mesh out at this point")
    device: Literal["cpu", "gpu"] = "cpu"
    # the design sensitivities (user, 29 Nov 2026: "it should be already integrated in the workflow"), off by default
    sensitivity: Sensitivity = Field(default_factory=Sensitivity)
    # the joint of an assembly (user, 29 Nov 2026: "i want conforming mesh all across the symmetric waterbomb"): "interface" (node to
    # surface, as before), "matched" (joint_matched.py) or "conforming" (conforming_mesh.py, one module plan placed by the module maps),
    # with the law of the paired faces "frictionless" (the 3-D interface layer, default since the user dropped the AL, 29 Nov 2026:
    # "drop the AL"), "mohr_coulomb" (interface3d.py) or "rigid" (the augmented Lagrangian, not used). The designs of the pipeline
    # are single modules (no joint): the keys reach a case only when it has an assembly
    joint: Literal["interface", "matched", "conforming"] = "interface"
    interface_law: Literal["rigid", "frictionless", "mohr_coulomb"] = "frictionless"


#: fields added after runs were stamped: left out of the stamp while they hold their default, so the stamps of the runs before
#: them stay valid (a field set to another value changes the stamp as any other)
LATE_DEFAULTS = {"solver": {"mesh_profile": "default", "control": "displacement", "band": "element", "layers": [], "device": "cpu",
                            "sensitivity": dict(_SENS_DEFAULT), "joint": "interface", "interface_law": "frictionless"}}
#: the late fields that came after the design stamps (solver.design_stamps): left out of the stamp too while they hold their default
STAMP_LATE = ("sensitivity", "joint", "interface_law")


def without_late_defaults(section: str, d: dict) -> dict:
    """``d`` (a model_dump of the section) without the late fields that hold their default: the identity of a run before them."""
    return {k: v for k, v in d.items() if not (k in LATE_DEFAULTS.get(section, {}) and v == LATE_DEFAULTS[section][k])}


class MDO(_Strict):
    alpha: float = Field(0.10, gt=0.0, lt=0.5)      # 1 - coverage of the conformal interval
    folds: int = Field(5, ge=3)
    pop_size: int = Field(60, ge=8)
    n_gen: int = Field(60, ge=1)
    seed: int = 1
    capacity_from: Literal["mean", "lower"] = "lower"   # NSGA-II maximises the mean or the lower interval bound


class Web(_Strict):
    """The web page of the run (ParaView removed 26 Nov 2026: the page shows every field, roving and crack)."""
    page: bool = True                               # the vtk.js viewer page of every design (about 20 MB per M7 design)
    library: bool = True                            # the runs the solver already holds (WB1.0, WB2.0, assembly, coupons) on the page too


class Report(_Strict):
    build_pdf: bool = True


class Slurm(_Strict):
    """One Slurm array job per submission, one array task per design not on disk yet (wbpipe.slurm). Defaults: a GPU partition with
    H100 nodes; a CPU partition through the keys of config/pilot_m7_slurm_cpu.yaml (partition, gpu_type, shell, hosts, root, image).
    The host names and the tree on the cluster are placeholders: set them in the configuration (or ~/.ssh/config aliases)."""
    partition: str = "gpu"                          # GPU partition (placeholder name), 4 x H100 96 GB per node, 24 cores per GPU
    account: str = ""                               # -A <project>; empty = the personal default quota
    time: str = Field("01:00:00", pattern=r"^(\d+-)?\d{1,2}:\d{2}:\d{2}$")   # per design (= per array task), [D-]HH:MM:SS
    cpus_per_task: int = Field(24, ge=1)            # the threads of one design (NUMBA/OMP/BLAS)
    gpus: int = Field(1, ge=0)                      # --gres=gpu:N per task; 0 on a CPU partition
    gpu_type: str = Field("", pattern=r"^[a-z0-9_]*$")   # --gres=gpu:<type>:N (e.g. h100); empty = any GPU of the partition
    mem: str = ""                                   # --mem per task (e.g. 64G); empty = the partition default
    max_parallel: int = Field(0, ge=0)              # array throttle %N; 0 = no limit
    root: str = "$WORK/geometry-simulation-construction"   # the repository on the cluster (shell variables expand in the job)
    image: str = ""                                 # Apptainer image (.sif on $WORK); empty = the Python of `python` with `setup`
    bind_tree: bool = True                          # the image gives the environment, the synced tree the code (bound over /phd)
    python: str = "python"                          # interpreter without an image
    modules: tuple[str, ...] = ()                   # module load ... before the run (e.g. CUDA)
    setup: tuple[str, ...] = ()                     # further shell lines before the run (e.g. a Miniforge activate)
    shell: str = "/usr/bin/zsh"
    ssh_host: str = "cluster-login"                 # ~/.ssh/config alias of the login node (printed commands only)
    copy_host: str = "cluster-copy"                 # alias of the file transfer node (rsync lines)

    @model_validator(mode="after")
    def _limits(self):
        days = int(self.time.split("-")[0]) if "-" in self.time else 0
        if days > 7 or (days == 7 and self.time.split("-")[1] != "00:00:00"):
            raise ValueError(f"time {self.time} per design is over the 7 days of a job")
        return self


class Executor(_Strict):
    """Where the solver stage runs. local: a process pool on this machine (the default). slurm: the designs not on disk become one
    Slurm array job (python -m wbpipe submit / collect); the results land in the same files, so MDO, web page and report are unchanged.
    Not part of any stamp: where a design was solved does not change its result."""
    kind: Literal["local", "slurm"] = "local"
    slurm: Slurm = Slurm()


class PipelineConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    description: str = ""
    design: DesignSpace = DesignSpace()
    material: Material = Material()
    solver: Solver = Solver()
    mdo: MDO = MDO()
    web: Web = Web()
    report: Report = Report()
    executor: Executor = Executor()

    def section_hash(self, *keys: str) -> str:
        """Hash of the named sections, the identity a stage stamp compares."""
        blob = json.dumps({k: without_late_defaults(k, getattr(self, k).model_dump()) for k in keys}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_config(path: str | Path) -> PipelineConfig:
    data = yaml.safe_load(Path(path).read_text())
    return PipelineConfig.model_validate(data)
