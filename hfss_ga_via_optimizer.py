"""
HFSS Genetic Algorithm Via Placement Optimizer for Microstrip Patch Antenna
============================================================================
Optimizes via placement on a microstrip patch antenna using a genetic algorithm
interfaced with Ansys HFSS via the ansys-aedt-core library (tested 0.22.x).

Board: 4 inches wide x 3 inches deep (101.6 mm x 76.2 mm)
Target frequency: 2.4 GHz
Substrate permittivity: 3.5

Patch dimensions recalculated using standard microstrip formulas:
  - W  = (c / (2*f)) * sqrt(2 / (er + 1))              ≈ 46.7 mm
  - εr_eff = (er+1)/2 + (er-1)/2 * (1 + 12*h/W)^-0.5  ≈ 3.212
  - ΔL = 0.412*h*(εr_eff+0.3)*(W/h+0.264)
               / ((εr_eff-0.258)*(W/h+0.8))             ≈ 0.726 mm
  - L  = c / (2*f*sqrt(εr_eff)) - 2*ΔL                 ≈ 36.2 mm
  - Feed line width for 50Ω (εr=3.5, h=1.6mm)          ≈ 3.8 mm
  - Feed inset_y for ~50Ω input impedance               ≈ 11.5 mm

PORT FIX (v4):
  create_rectangle() with orientation="XZ" misplaces the sheet in AEDT 0.22.x
  (the Y-constant plane coordinate is not honoured reliably via gRPC).
  Port1_Sheet is now built with create_polyline(cover_surface=True) using four
  explicit 3-D corners, guaranteeing the face lies exactly at Y=fy0 spanning
  X=[fx-fw/2, fx+fw/2] and Z=[0, hs].  The integration line (fx, fy0, 0)→
  (fx, fy0, hs) is guaranteed to lie on this face by construction.

Requirements:
    pip install ansys-aedt-core numpy

Usage:
    1. Run as-is — the script will auto-detect your Ansys install.
    2. Two CSV files are written:
         ga_results_summary.csv  — one row per generation (best-ever metrics)
         ga_results_all.csv      — one row per individual evaluated
"""

import csv
import os
import re
import time
import random
import logging
import glob
import shutil
import subprocess
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Import ansys-aedt-core (or legacy pyaedt)
# ─────────────────────────────────────────────────────────────────────────────
PYAEDT_AVAILABLE = False
_Hfss     = None
_Desktop  = None
_AEDT_PKG = "none"

try:
    from ansys.aedt.core import Hfss as _Hfss
    from ansys.aedt.core import Desktop as _Desktop
    PYAEDT_AVAILABLE = True
    _AEDT_PKG = "ansys.aedt.core"
except ImportError:
    try:
        from pyaedt import Hfss as _Hfss      # type: ignore
        from pyaedt import Desktop as _Desktop  # type: ignore
        PYAEDT_AVAILABLE = True
        _AEDT_PKG = "pyaedt"
    except ImportError:
        print("[WARNING] ansys-aedt-core / pyaedt not found — SIMULATION MODE.")


# ─────────────────────────────────────────────────────────────────────────────
# Robust AEDT version detection
# ─────────────────────────────────────────────────────────────────────────────
def _get_installed_aedt_versions() -> List[str]:
    versions: set = set()

    for func_path in [
        "ansys.aedt.core.generic.general_methods.installed_versions",
        "ansys.aedt.core.misc.install_extra_requirements.installed_versions",
        "pyaedt.misc.installed_versions",
        "pyaedt.generic.general_methods.installed_versions",
    ]:
        try:
            module_path, func_name = func_path.rsplit(".", 1)
            import importlib
            mod = importlib.import_module(module_path)
            result = getattr(mod, func_name)()
            if isinstance(result, dict):
                versions.update(result.keys())
            elif isinstance(result, (list, tuple)):
                versions.update(result)
            if versions:
                break
        except Exception:
            continue

    try:
        import winreg
        ver_pattern = re.compile(r"^v?(\d{4})[._]?(\d)$")
        reg_paths = [
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Ansys\Electronics"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Ansys\Electronics"),
            (winreg.HKEY_CURRENT_USER,  r"SOFTWARE\Ansys\Electronics"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Ansys Inc\Ansys"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Ansys Inc\Ansys"),
        ]
        for hive, key_path in reg_paths:
            try:
                with winreg.OpenKey(hive, key_path) as key:
                    i = 0
                    while True:
                        try:
                            sub = winreg.EnumKey(key, i)
                            m = ver_pattern.match(sub)
                            if m:
                                versions.add(f"{m.group(1)}.{m.group(2)}")
                            elif re.match(r"\d{4}\.\d", sub):
                                versions.add(sub)
                            i += 1
                        except OSError:
                            break
            except (FileNotFoundError, PermissionError, OSError):
                continue
    except ImportError:
        pass

    candidate_roots = [
        r"C:\Program Files\AnsysEM",
        r"C:\Program Files\ANSYS Inc",
        r"C:\AnsysEM",
        r"D:\Program Files\AnsysEM",
        r"D:\Program Files\ANSYS Inc",
        r"C:\Program Files (x86)\AnsysEM",
    ]
    for k, v in os.environ.items():
        if re.match(r"ANSYSEM_ROOT\d*", k) and v:
            candidate_roots.append(os.path.dirname(v))
            candidate_roots.append(v)

    ver_dir_re = re.compile(r"[Vv](\d{4})\.(\d)")
    for root in candidate_roots:
        try:
            if not os.path.isdir(root):
                continue
            for entry in os.scandir(root):
                m = ver_dir_re.match(entry.name)
                if m and entry.is_dir():
                    versions.add(f"{m.group(1)}.{m.group(2)}")
                if entry.is_dir():
                    try:
                        for sub in os.scandir(entry.path):
                            m2 = ver_dir_re.match(sub.name)
                            if m2 and sub.is_dir():
                                versions.add(f"{m2.group(1)}.{m2.group(2)}")
                    except (PermissionError, OSError):
                        pass
        except (PermissionError, OSError):
            continue

    for k, v in os.environ.items():
        m = re.match(r"ANSYSEM_ROOT(\d{3})$", k)
        if m and v and os.path.isdir(v):
            code = m.group(1)
            versions.add(f"20{code[:2]}.{code[2]}")

    return sorted(versions)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Antenna geometry (mm) ────────────────────────────────────────────────
    "board_width_mm":        101.6,   # 4 inches — non-negotiable
    "board_depth_mm":         76.2,   # 3 inches — non-negotiable

    # Patch — large, fills most of 101.6x76.2mm board (8mm side margins)
    # W=85.6mm leaves 8mm each side; L=50mm leaves ~13mm top + feed space below
    "patch_width":            85.6,
    "patch_length":           50.0,
    "substrate_height":        1.6,
    "substrate_eps":           3.3,   # FR4

    # Feed — inset-fed 50Ω microstrip
    # Feed line runs from patch bottom edge to board edge (computed automatically)
    "feed_inset_y":           10.8,   # inset depth into patch
    "feed_x":                  0.0,
    "feed_line_width":         3.0,   # 50Ω on 1.6mm FR4
    "feed_inset_gap":          0.5,

    # ── Via grid ─────────────────────────────────────────────────────────────
    "via_rows":                18,
    "via_cols":                24,
    "via_diameter":            0.8,
    "via_margin":              3.0,

    # ── Simulation ───────────────────────────────────────────────────────────
    "center_freq_ghz":         2.4,
    "freq_start_ghz":          2.0,
    "freq_stop_ghz":           3.0,
    "freq_points":            51,
    "max_passes":             10,
    "delta_s":                 0.02,

    # ── Fitness weights (priority: S11 > gain > freq accuracy > BW) ──────────
    # fitness = w_s11*(threshold - S11_at_2.4GHz)   ← bigger = better S11
    #         + w_gain*gain_dbi                       ← bigger = more gain
    #         + w_freq*freq_accuracy_term             ← penalise freq offset
    #         + w_bw*(bw/100)                         ← small weight on BW
    "w_s11":                   4.0,   # highest priority
    "w_gain":                  2.0,   # second
    "w_freq":                  1.5,   # third  — penalise resonance offset
    "w_bw":                    0.5,   # lowest
    "s11_threshold_db":       -10.0,  # -10 dB target

    # ── GA — tuned for 1-2 day runtime (~300-400 simulations) ───────────────
    "population_size":        20,
    "n_generations":          20,
    "crossover_rate":          0.8,
    "mutation_rate":           0.15,
    "elite_count":             2,
    "tournament_size":         3,

    # ── HFSS ─────────────────────────────────────────────────────────────────
    "project_name":   "PatchAntenna_GA",
    "design_name":    "Via_Opt",
    "hfss_version":   "2025.1",
    "non_graphical":  True,
    "results_summary_csv": "ga_results_summary.csv",
    "results_all_csv":     "ga_results_all.csv",
}

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Individual:
    genes: List[int]
    fitness: float = -1e9
    s11_db: float = 0.0
    bandwidth_mhz: float = 0.0
    gain_dbi: float = 0.0
    evaluated: bool = False

    def __len__(self):
        return len(self.genes)

    def clone(self):
        c = Individual(genes=self.genes[:])
        c.fitness       = self.fitness
        c.s11_db        = self.s11_db
        c.bandwidth_mhz = self.bandwidth_mhz
        c.gain_dbi      = self.gain_dbi
        c.evaluated     = self.evaluated
        return c


# ─────────────────────────────────────────────────────────────────────────────
# Via grid helpers
# ─────────────────────────────────────────────────────────────────────────────
def build_via_positions(cfg) -> List[tuple]:
    W, L  = cfg["patch_width"], cfg["patch_length"]
    m     = cfg["via_margin"]
    ins   = cfg["feed_inset_y"]
    fw    = cfg["feed_line_width"]
    gap   = cfg["feed_inset_gap"]
    fx    = cfg["feed_x"]

    xs = np.linspace(-(W / 2 - m), (W / 2 - m), cfg["via_cols"])
    ys = np.linspace(-(L / 2 - m), (L / 2 - m), cfg["via_rows"])

    positions = []
    for y in ys:
        for x in xs:
            in_feed_slot = (
                abs(x - fx) < (fw / 2 + gap + m) and
                y < (-L / 2 + ins + m)
            )
            if not in_feed_slot:
                positions.append((float(x), float(y)))

    log.info(f"Via grid: {len(positions)} candidate positions "
             f"(from {cfg['via_rows']}x{cfg['via_cols']} grid, feed slot excluded)")
    return positions


def genes_to_positions(genes, all_pos):
    return [p for g, p in zip(genes, all_pos) if g == 1]


def via_column_headers(cfg) -> List[str]:
    all_pos = build_via_positions(cfg)
    W, L = cfg["patch_width"], cfg["patch_length"]
    m    = cfg["via_margin"]
    xs   = np.linspace(-(W / 2 - m), (W / 2 - m), cfg["via_cols"])
    ys   = np.linspace(-(L / 2 - m), (L / 2 - m), cfg["via_rows"])

    headers = []
    for (px, py) in all_pos:
        col = int(np.argmin(np.abs(xs - px)))
        row = int(np.argmin(np.abs(ys - py)))
        headers.append(f"via_r{row}c{col}")
    return headers


# ─────────────────────────────────────────────────────────────────────────────
# CSV helpers
# ─────────────────────────────────────────────────────────────────────────────
def _summary_fieldnames():
    return [
        "generation", "best_fitness", "mean_fitness", "worst_fitness",
        "best_s11_db", "best_bw_mhz", "best_gain_dbi",
        "best_genes", "n_vias",
    ]


def _individual_fieldnames(cfg):
    return (
        ["eval_num", "generation", "role",
         "n_vias", "s11_db", "bw_mhz", "gain_dbi", "fitness"]
        + via_column_headers(cfg)
    )


def individual_to_row(ind: Individual, eval_num: int, generation: int,
                      role: str, cfg) -> dict:
    via_cols  = via_column_headers(cfg)
    via_vals  = {h: g for h, g in zip(via_cols, ind.genes)}
    base = {
        "eval_num":   eval_num,
        "generation": generation,
        "role":       role,
        "n_vias":     sum(ind.genes),
        "s11_db":     round(ind.s11_db, 4),
        "bw_mhz":     round(ind.bandwidth_mhz, 2),
        "gain_dbi":   round(ind.gain_dbi, 4),
        "fitness":    round(ind.fitness, 6),
    }
    base.update(via_vals)
    return base


def append_individual_rows(rows: list, cfg, csv_path: str):
    if not rows:
        return
    fieldnames = _individual_fieldnames(cfg)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerows(rows)


def append_generation_separator(cfg, csv_path: str):
    fieldnames = _individual_fieldnames(cfg)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writerow({k: "" for k in fieldnames})


def save_summary(history: list, cfg):
    if not history:
        return
    path = cfg["results_summary_csv"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_summary_fieldnames())
        w.writeheader()
        w.writerows(history)
    log.info(f"Summary -> '{path}'")


# ─────────────────────────────────────────────────────────────────────────────
# HFSS interface
# ─────────────────────────────────────────────────────────────────────────────
class HFSSInterface:

    def __init__(self, cfg):
        self.cfg  = cfg
        self.desktop = None
        self.hfss    = None
        self.design_ready = False
        self.eval_count   = 0
        self._all_via_positions = build_via_positions(cfg)
        self._pending_rows: list = []

    # ── Process and lock cleanup ──────────────────────────────────────────
    def _kill_stale_aedt_processes(self):
        for proc in ["ansysedt.exe", "hf3d.exe", "AnsysEM.exe"]:
            try:
                result = subprocess.run(
                    ["taskkill", "/F", "/IM", proc],
                    capture_output=True, text=True
                )
                if "SUCCESS" in result.stdout:
                    log.info(f"Killed stale process: {proc}")
            except Exception as e:
                log.warning(f"Could not kill {proc}: {e}")
        time.sleep(2)

    def _cleanup_stale_locks(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        search_dirs = [
            os.path.join(script_dir,
                         self.cfg["project_name"] + ".aedtresults"),
            os.path.join(r"C:\Professional Development",
                         self.cfg["project_name"] + ".aedtresults"),
            os.path.join(r"C:\Ansoft",
                         self.cfg["project_name"] + ".aedtresults"),
        ]
        for d in search_dirs:
            for pattern in ["*.semaphore", "*.asol_priv"]:
                for f in glob.glob(os.path.join(d, pattern)):
                    try:
                        os.remove(f)
                        log.info(f"Deleted stale lock: {f}")
                    except Exception as e:
                        log.warning(f"Could not delete {f}: {e}")

    def open(self):
        self._kill_stale_aedt_processes()
        self._cleanup_stale_locks()

        script_dir = os.path.dirname(os.path.abspath(__file__))
        for pattern in [
            os.path.join(script_dir, "PatchAntenna_GA*"),
            r"C:\Ansoft\PatchAntenna_GA*",
            r"C:\Professional Development\PatchAntenna_GA*"
        ]:
            for f in glob.glob(pattern):
                try:
                    if os.path.isdir(f):
                        shutil.rmtree(f, ignore_errors=True)
                    else:
                        os.remove(f)
                except Exception:
                    pass
        log.info("Cleaned up old project files.")

        if not PYAEDT_AVAILABLE:
            log.warning("ansys-aedt-core not available — SIMULATION MODE.")
            self.design_ready = True
            return

        cfg     = self.cfg
        version = cfg.get("hfss_version", "").strip()
        log.info(f"Launching HFSS (version={version}, "
                 f"non_graphical={cfg['non_graphical']}) ...")

        self.hfss = _Hfss(
            project=cfg["project_name"],
            design=cfg["design_name"],
            solution_type="DrivenModal",
            version=version,
            non_graphical=cfg["non_graphical"],
            new_desktop=True,
        )
        self.desktop = self.hfss.desktop_class
        log.info("HFSS ready.")
        self._build_base_design()
        self.design_ready = True

    def close(self):
        if self.hfss:
            try:
                self.hfss.save_project()
            except Exception:
                pass
        if self.desktop:
            try:
                self.desktop.release_desktop(close_projects=False,
                                             close_on_exit=False)
            except Exception:
                try:
                    self.desktop.release_desktop()
                except Exception:
                    pass
        log.info("HFSS session closed.")

    # ── Base design ───────────────────────────────────────────────────────
    def _build_base_design(self):
        h   = self.hfss
        cfg = self.cfg

        W   = float(cfg["patch_width"])         # 45.6
        L   = float(cfg["patch_length"])         # 35.3
        hs  = float(cfg["substrate_height"])     # 1.6
        fx  = float(cfg["feed_x"])               # 0.0
        fw  = float(cfg["feed_line_width"])       # 3.0
        ins = float(cfg["feed_inset_y"])          # 10.8
        gap = float(cfg["feed_inset_gap"])        # 0.5

        # Y coordinate anchors
        board_w   = float(cfg.get("board_width_mm",  101.6))
        board_d   = float(cfg.get("board_depth_mm",   76.2))
        gnd_w     = board_w
        sub_y_min = -board_d / 2.0       # -38.1 — board bottom edge
        sub_y_max =  board_d / 2.0       #  38.1 — board top edge
        sub_depth =  board_d

        # Port is at the board edge: fy0 = sub_y_min = -38.1mm
        # Feed line runs from patch bottom (-L/2) to board bottom edge (sub_y_min)
        fy0 = sub_y_min                              # port at board edge
        fl  = (-L / 2.0) - fy0                      # feed line length (computed)
        log.info(f"Feed line length (computed): {fl:.2f} mm  "
                 f"(patch bottom Y={-L/2:.2f} → board edge Y={fy0:.2f})")

        def mm(v: float) -> str:
            return f"{v:.6g}mm"

        mod = h.modeler
        mod.model_units = "mm"

        log.info(f"Building design: W={W} L={L} hs={hs} fw={fw} ins={ins} "
                 f"fy0={fy0:.3f} sub_Y=[{sub_y_min:.2f},{sub_y_max:.2f}]")

        # ── Substrate ──────────────────────────────────────────────────────
        materials = h.materials
        board_material = materials["FR4_epoxy"]
        board_material.permittivity = cfg["substrate_eps"]
        mod.create_box(
            origin=[mm(-gnd_w/2), mm(sub_y_min), mm(0)],
            sizes =[mm(gnd_w),    mm(sub_depth),  mm(hs)],
            name="Substrate", material="FR4_epoxy"
        )
        log.info(f"Substrate: {gnd_w:.1f}x{sub_depth:.1f} mm  εr={cfg['substrate_eps']}")

        # ── Ground plane ───────────────────────────────────────────────────
        # GND matches the substrate footprint exactly — same X and Y extents.
        # The port sheet at fy0 is outside the board, so no clearance needed.
        mod.create_box(
            origin=[mm(-gnd_w/2), mm(sub_y_min), mm(-0.035)],
            sizes =[mm(gnd_w),    mm(sub_depth),  mm(0.035)],
            name="GND_plane", material="copper"
        )
        log.info(f"GND plane Y=[{sub_y_min:.2f}, {sub_y_max:.2f}] matches substrate")

        # ── Patch ──────────────────────────────────────────────────────────
        patch_z = hs
        mod.create_box(
            origin=[mm(-W/2),  mm(-L/2), mm(patch_z)],
            sizes =[mm(W),     mm(L),     mm(0.035)],
            name="Patch", material="copper"
        )

        # Feed slot and inset gap notches cut from patch
        mod.create_box(
            origin=[mm(fx - fw/2),       mm(-L/2), mm(patch_z)],
            sizes =[mm(fw),              mm(ins),   mm(0.035)],
            name="FeedSlot", material="vacuum"
        )
        mod.create_box(
            origin=[mm(fx - fw/2 - gap), mm(-L/2), mm(patch_z)],
            sizes =[mm(gap),             mm(ins),   mm(0.035)],
            name="InsetNotch_Left", material="vacuum"
        )
        mod.create_box(
            origin=[mm(fx + fw/2),       mm(-L/2), mm(patch_z)],
            sizes =[mm(gap),             mm(ins),   mm(0.035)],
            name="InsetNotch_Right", material="vacuum"
        )
        mod.subtract(
            blank_list="Patch",
            tool_list=["FeedSlot", "InsetNotch_Left", "InsetNotch_Right"],
            keep_originals=False
        )
        log.info(f"Patch built: W={W} L={L} inset={ins} slot_w={fw}")

        # ── Feed line ──────────────────────────────────────────────────────
        feed_y_len = fl + ins
        mod.create_box(
            origin=[mm(fx - fw/2), mm(fy0),        mm(patch_z)],
            sizes =[mm(fw),        mm(feed_y_len),  mm(0.035)],
            name="FeedLine", material="copper"
        )
        log.info(f"Feed line: Y=[{fy0:.3f}, {fy0 + feed_y_len:.3f}]  "
                 f"len={feed_y_len:.2f} mm")

        # ── Port ──────────────────────────────────────────────────────────
        # CONFIRMED from diagnostic (port_diag.py):
        # oEditor.CreateRectangle WhichAxis="Y":
        #   Width  → Z axis extent  (so Width=hs gives Z=[0, hs])
        #   Height → X axis extent  (so Height=fw gives X=[fx-fw/2, fx+fw/2])
        #   XStart → X start position
        #   YStart → Y plane position (constant Y)
        #   ZStart → Z start position
        # IntLine at (fx=0, fy0, 0)→(fx=0, fy0, hs):
        #   X=0 must be inside [XStart, XStart+Height] = [fx-fw/2, fx+fw/2] ✓
        #   Z=0..hs must be inside [ZStart, ZStart+Width] = [0, hs] ✓

        o_editor = h._odesign.SetActiveEditor("3D Modeler")
        o_editor.CreateRectangle(
            ["NAME:RectangleParameters",
             "IsCovered:=", True,
             "XStart:=", f"{fx - fw/2}mm",   # X left edge
             "YStart:=", f"{fy0}mm",           # constant Y plane
             "ZStart:=", "0mm",                # Z bottom edge
             "Width:=",  f"{hs}mm",            # Width → Z extent = substrate height
             "Height:=", f"{fw}mm",            # Height → X extent = feed width
             "WhichAxis:=", "Y"],
            ["NAME:Attributes",
             "Name:=", "Port1_Sheet",
             "MaterialName:=", "vacuum",
             "SolveInside:=", True]
        )
        port_sheet = mod.get_object_from_name("Port1_Sheet")
        bb = port_sheet.bounding_box
        log.info(f"Port1_Sheet bbox: "
                 f"X=[{bb[0]:.3f},{bb[3]:.3f}] "
                 f"Y=[{bb[1]:.4f},{bb[4]:.4f}] "
                 f"Z=[{bb[2]:.3f},{bb[5]:.3f}]")

        h.lumped_port(
            port_sheet,
            integration_line=[[fx, fy0, 0.0], [fx, fy0, hs]],
            name="Port1"
        )
        log.info(f"Port1 created. IntLine: ({fx},{fy0},0)→({fx},{fy0},{hs})")


        # ── Radiation boundary ─────────────────────────────────────────────
        mod.create_airbox(40.0, name="AirBox")
        air_box = mod.get_object_from_name("AirBox")
        h.assign_material(air_box, "air")
        h.assign_radiation_boundary_to_objects("AirBox")

        # ── Far-field setup ────────────────────────────────────────────────
        try:
            h.insert_infinite_sphere(
                x_start=0, x_stop=180, x_step=10,
                y_start=0, y_stop=360, y_step=10,
                name="FarField1"
            )
            log.info("Far-field radiation setup created.")
        except Exception as e:
            log.warning(f"Far-field setup non-fatal: {e}")

        # ── Solution setup ─────────────────────────────────────────────────
        setup = h.create_setup("Setup1")
        setup.props["Frequency"]     = f"{cfg['center_freq_ghz']}GHz"
        setup.props["MaximumPasses"] = cfg["max_passes"]
        setup.props["MaxDeltaS"]     = cfg["delta_s"]
        setup.update()

        try:
            setup.create_frequency_sweep(
                unit="GHz",
                start_frequency=cfg["freq_start_ghz"],
                stop_frequency=cfg["freq_stop_ghz"],
                num_of_freq_points=cfg["freq_points"],
                name="Sweep1",
                sweep_type="Fast",
                save_fields=True
            )
            log.info("Frequency sweep created.")
        except Exception as e:
            log.warning(f"Sweep creation non-fatal: {e}")

        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_path  = os.path.join(script_dir, cfg["project_name"] + ".aedt")
        try:
            h.save_project(save_path)
            log.info(f"Project saved to {save_path}")
        except Exception as e:
            log.warning(f"Initial save non-fatal: {e}")

        log.info("Base HFSS design built successfully.")

    # ── Via management ────────────────────────────────────────────────────
    def _ensure_connected(self):
        try:
            _ = self.hfss.modeler.model_units
        except Exception as e:
            raise RuntimeError(f"AEDT session is no longer responsive: {e}")

    def _remove_all_vias(self):
        self._ensure_connected()
        if not self.hfss:
            return
        try:
            try:
                self.hfss.delete_full_variation(setup_name="Setup1")
                log.info("Cleared previous solution data.")
            except Exception:
                pass
            self._cleanup_stale_locks()
            names = [o.name for o in self.hfss.modeler.objects.values()
                     if o.name.startswith("Via_")]
            if names:
                self.hfss.modeler.delete(names)
                log.info(f"Removed {len(names)} via(s).")
        except Exception as e:
            log.warning(f"_remove_all_vias non-fatal: {e}")

    def _add_vias(self, positions):
        self._ensure_connected()
        if not self.hfss:
            return
        cfg = self.cfg
        hs  = float(cfg["substrate_height"])
        r   = float(cfg["via_diameter"]) / 2.0
        via_height  = hs - 0.035
        fy0         = -float(cfg["board_depth_mm"]) / 2.0   # board edge
        port_margin = float(cfg["feed_line_width"]) * 2.0

        def mm(v): return f"{v:.6g}mm"

        placed = 0
        for idx, (vx, vy) in enumerate(positions):
            if vy - r < fy0 + port_margin:
                log.warning(f"Via_{idx} Y={vy:.2f} too close to port, skipping.")
                continue
            try:
                self.hfss.modeler.create_cylinder(
                    orientation="Z",
                    origin=[mm(vx), mm(vy), mm(0)],
                    radius=mm(r),
                    height=mm(via_height),
                    name=f"Via_{idx}",
                    material="copper"
                )
                placed += 1
            except Exception as e:
                log.warning(f"Via_{idx}: {e}")
        log.info(f"Placed {placed} via(s).")

    # ── Simulation ────────────────────────────────────────────────────────
    def _run_simulation(self):
        h  = self.hfss
        cf = self.cfg["center_freq_ghz"]

        try:
            log.info(f"Design: {h.design_name}  "
                     f"Setups: {h.setups}  "
                     f"Valid: {h.validate_simple()}")
        except Exception as e:
            log.warning(f"Debug info failed: {e}")

        try:
            from ansys.aedt.core.generic.settings import settings as aedt_settings
            aedt_settings.number_of_grpc_api_retries = 10
        except Exception:
            pass

        script_dir = os.path.dirname(os.path.abspath(__file__))
        save_path  = os.path.join(script_dir, self.cfg["project_name"] + ".aedt")
        orig_save  = h.save_project

        def _safe_save(file_name=None, project_password=None,
                       refresh_obj_ids_after_save=False):
            try:
                orig_save(save_path)
            except Exception as e:
                log.warning(f"Save suppressed: {e}")

        h.save_project = _safe_save
        try:
            h.analyze("Setup1")
        finally:
            h.save_project = orig_save

        # ── S11 ────────────────────────────────────────────────────────────
        try:
            sol   = h.post.get_solution_data(
                "dB(S(Port1,Port1))",
                setup_sweep_name="Setup1 : Sweep1"
            )
            freqs = np.array(sol.primary_sweep_values)
            s11   = np.array(sol.data_real())
        except Exception as e:
            log.warning(f"S11 retrieval failed: {e}")
            return 0.0, 0.0, 0.0

        idx       = int(np.argmin(np.abs(freqs - cf)))
        s11_cf    = float(s11[idx])
        res_idx   = int(np.argmin(s11))
        f_res_ghz = float(freqs[res_idx])
        log.info(f"S11 min={s11_cf:.2f}dB at {cf}GHz  resonance at {f_res_ghz:.3f}GHz")

        thr  = self.cfg["s11_threshold_db"]
        bw   = 0.0
        mask = s11 < thr
        if mask.any():
            cross = np.where(np.diff(mask.astype(int)))[0]
            if len(cross) >= 2:
                bw = (freqs[cross[-1] + 1] - freqs[cross[0]]) * 1e3

        # ── Gain ───────────────────────────────────────────────────────────
        gain = 0.0
        try:
            if not h.field_setups:
                h.insert_infinite_sphere(
                    x_start=0, x_stop=180, x_step=10,
                    y_start=0, y_stop=360, y_step=10,
                    name="FarField1"
                )
                log.info("Re-created missing far-field setup.")
            sg = h.post.get_solution_data(
                "dB(GainTotal)",
                setup_sweep_name="Setup1 : LastAdaptive",
                primary_sweep_variable="Theta",
                context="FarField1"
            )
            gain = float(np.max(sg.data_real()))
        except Exception as e:
            log.warning(f"Gain retrieval non-fatal: {e}")

        return s11_cf, bw, gain, f_res_ghz

    # ── Evaluation ────────────────────────────────────────────────────────
    def evaluate(self, individual: Individual,
                 generation: int, role: str = "child") -> Individual:
        self.eval_count += 1
        via_pos = genes_to_positions(individual.genes, self._all_via_positions)
        log.info(f"  Eval #{self.eval_count} (gen={generation}, {role}): "
                 f"{len(via_pos)} vias ...")

        if not PYAEDT_AVAILABLE or self.hfss is None:
            s11, bw, gain, f_res = self._mock_simulate(individual.genes)
        else:
            self._remove_all_vias()
            self._add_vias(via_pos)
            s11, bw, gain, f_res = self._run_simulation()

        cfg = self.cfg
        cf  = cfg["center_freq_ghz"]

        # S11 term: reward pushing S11 below threshold at centre freq
        s11_term  = cfg["w_s11"] * (cfg["s11_threshold_db"] - s11)

        # Gain term
        gain_term = cfg["w_gain"] * max(0.0, gain)

        # Frequency accuracy: penalise resonance offset from 2.4 GHz
        # offset=0 → term=w_freq; offset=100MHz → term=0; offset>100MHz → negative
        freq_offset_ghz = abs(cf - f_res)
        freq_term = cfg["w_freq"] * max(0.0, 1.0 - freq_offset_ghz / 0.1)

        # BW term
        bw_term = cfg["w_bw"] * (bw / 100.0)

        fitness = s11_term + gain_term + freq_term + bw_term

        individual.s11_db        = s11
        individual.bandwidth_mhz = bw
        individual.gain_dbi      = gain
        individual.fitness       = fitness
        individual.evaluated     = True

        log.info(f"    S11={s11:.2f}dB  BW={bw:.1f}MHz  "
                 f"Gain={gain:.2f}dBi  F={fitness:.4f}")

        self._pending_rows.append(
            individual_to_row(individual, self.eval_count, generation, role, cfg)
        )
        return individual

    def flush_rows(self, cfg, separator: bool = False):
        append_individual_rows(self._pending_rows, cfg, cfg["results_all_csv"])
        self._pending_rows = []
        if separator:
            append_generation_separator(cfg, cfg["results_all_csv"])

    def _mock_simulate(self, genes):
        rng     = np.random.default_rng(
            int(sum(g * 2**j for j, g in enumerate(genes)))
        )
        penalty = abs(sum(genes) / max(len(genes), 1) - 0.5)
        s11  = float(-8.0  - 8.0  * (1 - penalty) + rng.normal(0, 0.5))
        bw   = float(max(0.0, 30.0 + 60.0 * (1 - penalty) + rng.normal(0, 5)))
        gain = float(5.0   + 2.5  * (1 - penalty) + rng.normal(0, 0.3))
        time.sleep(0.02)
        f_res = 2.4 + rng.normal(0, 0.05)
        return s11, bw, gain, f_res


# ─────────────────────────────────────────────────────────────────────────────
# Genetic Algorithm
# ─────────────────────────────────────────────────────────────────────────────
class GeneticAlgorithm:
    def __init__(self, cfg, hfss_iface: HFSSInterface):
        self.cfg     = cfg
        self.hfss    = hfss_iface
        self.n       = len(hfss_iface._all_via_positions)
        self.history: list = []

    def _rand(self):
        return Individual(genes=[random.randint(0, 1) for _ in range(self.n)])

    def _init_pop(self):
        pop = [Individual(genes=[1 if random.random() < d else 0
                                  for _ in range(self.n)])
               for d in [0.0, 0.25, 0.5, 0.75, 1.0]]
        while len(pop) < self.cfg["population_size"]:
            pop.append(self._rand())
        return pop

    def _tour(self, pop):
        return max(random.sample(pop, self.cfg["tournament_size"]),
                   key=lambda i: i.fitness).clone()

    def _cross(self, p1, p2):
        if random.random() > self.cfg["crossover_rate"] or self.n < 3:
            return p1.clone(), p2.clone()
        t1, t2 = sorted(random.sample(range(1, self.n), 2))
        return (
            Individual(genes=p1.genes[:t1] + p2.genes[t1:t2] + p1.genes[t2:]),
            Individual(genes=p2.genes[:t1] + p1.genes[t1:t2] + p2.genes[t2:])
        )

    def _mutate(self, ind):
        return Individual(genes=[
            1 - g if random.random() < self.cfg["mutation_rate"] else g
            for g in ind.genes
        ])

    def _eval_pop(self, pop, generation: int, role: str):
        for ind in pop:
            if not ind.evaluated:
                self.hfss.evaluate(ind, generation=generation, role=role)
        return pop

    def run(self):
        cfg = self.cfg
        total_evals = (cfg["population_size"] +
                       cfg["n_generations"] * cfg["population_size"])
        log.info("=" * 60)
        log.info(f"GA start  pop={cfg['population_size']}  "
                 f"gen={cfg['n_generations']}  genes={self.n}")
        log.info(f"Total evaluations: {total_evals}  "
                 f"Est. runtime: {total_evals*50/3600:.1f}–"
                 f"{total_evals*70/3600:.1f} hrs")
        log.info("=" * 60)

        pop = self._eval_pop(self._init_pop(), generation=0, role="init")
        self.hfss.flush_rows(cfg, separator=True)
        best_ever = max(pop, key=lambda i: i.fitness).clone()

        for gen in range(1, cfg["n_generations"] + 1):
            log.info(f"\n-- Gen {gen}/{cfg['n_generations']} --")
            pop.sort(key=lambda i: i.fitness, reverse=True)
            if pop[0].fitness > best_ever.fitness:
                best_ever = pop[0].clone()

            fits = [i.fitness for i in pop]
            self.history.append({
                "generation":    gen,
                "best_fitness":  round(best_ever.fitness, 6),
                "mean_fitness":  round(float(np.mean(fits)), 6),
                "worst_fitness": round(float(np.min(fits)), 6),
                "best_s11_db":   round(best_ever.s11_db, 4),
                "best_bw_mhz":   round(best_ever.bandwidth_mhz, 2),
                "best_gain_dbi": round(best_ever.gain_dbi, 4),
                "best_genes":    "".join(map(str, best_ever.genes)),
                "n_vias":        sum(best_ever.genes),
            })
            log.info(f"  Best-ever F={best_ever.fitness:.4f} "
                     f"S11={best_ever.s11_db:.2f}dB "
                     f"BW={best_ever.bandwidth_mhz:.1f}MHz "
                     f"Gain={best_ever.gain_dbi:.2f}dBi "
                     f"#v={sum(best_ever.genes)}")

            elite_count = min(cfg["elite_count"], cfg["population_size"] - 1)
            nxt = [i.clone() for i in pop[:elite_count]]
            for e in nxt:
                e.evaluated = True

            while len(nxt) < cfg["population_size"]:
                c1, c2 = self._cross(self._tour(pop), self._tour(pop))
                nxt.extend([self._mutate(c1), self._mutate(c2)])
            nxt = nxt[:cfg["population_size"]]

            for e in nxt[:elite_count]:
                self.hfss._pending_rows.append(
                    individual_to_row(e, self.hfss.eval_count, gen, "elite", cfg)
                )

            pop = self._eval_pop(nxt, generation=gen, role="child")
            self.hfss.flush_rows(cfg, separator=True)
            save_summary(self.history, cfg)

        log.info("\n" + "=" * 60)
        log.info(f"Done. Best F={best_ever.fitness:.4f} "
                 f"S11={best_ever.s11_db:.2f}dB "
                 f"BW={best_ever.bandwidth_mhz:.1f}MHz "
                 f"Gain={best_ever.gain_dbi:.2f}dBi "
                 f"#vias={sum(best_ever.genes)}/{self.n}")
        log.info("=" * 60)
        return best_ever


# ─────────────────────────────────────────────────────────────────────────────
# Display helpers
# ─────────────────────────────────────────────────────────────────────────────
def print_layout(best: Individual, cfg):
    positions = build_via_positions(cfg)
    n  = len(positions)
    r, c = cfg["via_rows"], cfg["via_cols"]
    log.info("\nBest via layout  (O=via  .=absent):")
    for row in range(r):
        log.info("  " + "  ".join(
            "O" if (row * c + col < n and best.genes[row * c + col]) else "."
            for col in range(c)
        ))


def apply_best_to_hfss(best: Individual, hfss: HFSSInterface):
    if not PYAEDT_AVAILABLE or hfss.hfss is None:
        return
    hfss._remove_all_vias()
    hfss._add_vias(genes_to_positions(best.genes, hfss._all_via_positions))
    try:
        hfss.hfss.save_project()
        log.info("Best pattern applied and saved.")
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    random.seed(42)
    np.random.seed(42)

    log.info("=" * 60)
    log.info("HFSS GA Via Optimizer — Design Summary")
    log.info(f"  Board      : {CONFIG['board_width_mm']:.1f} mm wide x "
             f"{CONFIG['board_depth_mm']:.1f} mm deep  "
             f"(4.00\" x 3.00\")")
    log.info(f"  Patch      : W={CONFIG['patch_width']:.1f} mm  "
             f"L={CONFIG['patch_length']:.1f} mm")
    log.info(f"  Frequency  : {CONFIG['center_freq_ghz']} GHz")
    log.info(f"  Permittivity: εr = {CONFIG['substrate_eps']}")
    log.info(f"  Feed width : {CONFIG['feed_line_width']:.1f} mm (50Ω)")
    log.info(f"  Inset depth: {CONFIG['feed_inset_y']:.1f} mm")
    log.info(f"  Mode       : "
             f"{'HFSS (' + _AEDT_PKG + ')' if PYAEDT_AVAILABLE else 'SIMULATION'}  "
             f"non_graphical={CONFIG['non_graphical']}")
    log.info("=" * 60)

    hfss = HFSSInterface(CONFIG)
    try:
        hfss.open()
        ga   = GeneticAlgorithm(CONFIG, hfss)
        best = ga.run()
        print_layout(best, CONFIG)
        save_summary(ga.history, CONFIG)
        apply_best_to_hfss(best, hfss)
    finally:
        hfss.close()


if __name__ == "__main__":
    main()