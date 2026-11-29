#SCU Python Environment Check
# ======================================================
# Purpose:
#   Verifies that this Python virtual environment (.venv) and pinned packages
#   actually work before running extract.py or run_ifcclash.py.
#   Does ZERO real IFC research work and creates NO permanent temp files.

# What it checks (fails fast if anything breaks):
#   1. Runtime:    Inside .venv (not global Python), Python >= 3.10, GIL on, 64-bit.
#   2. Lockfile:   requirements.lock exists, non-empty, strictly pinned (==), no URLs.
#   3. Trimesh:    Unit cube watertightness, 0 non-manifold/boundary edges, 1 component
#                  (proves numpy + scipy/networkx graph checks work).
#   4. IFC+Clash:  Builds 2 crossing IfcWalls in memory -> OpenCASCADE create_shape()
#                  -> runs IfcClash 'intersection' in temp dir -> confirms >= 1 clash.

# Output:
#   Writes docs/py_env_manifest.json (Python/OS/package versions + lock SHA-256)
#   ONLY if every check passes. Strips username/hostname/local paths for safe Git push.

# Re-run whenever:
#   - Switching to a new PC / bare-metal Linux machine (§13.1)
#   - Recreating .venv or modifying requirements.lock

# Run:
#   python scripts/verify_py_env.py
# """



import hashlib
import importlib.metadata
import json
import logging
import platform
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np
import trimesh
import ifcopenshell
import ifcopenshell.api
import ifcopenshell.geom
from ifcclash.ifcclash import Clasher, ClashSettings

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = REPO_ROOT / "requirements.lock"
OUT_PATH = REPO_ROOT / "docs" / "py_env_manifest.json"
REQUIRED_PKGS = ["ifcopenshell", "ifcclash", "numpy", "trimesh", "scipy", "networkx"]


def check_runtime() -> None:
    assert sys.prefix != sys.base_prefix, "Not running inside a virtual environment (.venv)!"
    assert sys.version_info >= (3, 10), f"Python >= 3.10 required, got {sys.version}"
    gil_fn = getattr(sys, "_is_gil_enabled", None)
    if gil_fn is not None:
        assert gil_fn(), "Free-threaded Python detected; standard GIL Python is required."
    plat = sysconfig.get_platform()
    assert "64" in plat and "mingw" not in plat.lower(), f"Unsupported platform: {plat}"


def check_lockfile() -> str:
    assert LOCK_PATH.is_file(), f"Missing {LOCK_PATH.name}"
    raw = LOCK_PATH.read_bytes()
    assert len(raw) > 0, f"{LOCK_PATH.name} is empty!"

    suspicious_prefixes = ("-e ", "--index-url", "--extra-index-url", "git+", "http://", "https://", "file:")
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        assert not any(low.startswith(p) or p in low for p in suspicious_prefixes), (
            f"Unexpected unpinned/URL dependency in {LOCK_PATH.name} line {lineno}: {s}"
        )
        assert "==" in s, f"Unpinned dependency in {LOCK_PATH.name} line {lineno}: {s}"

    return hashlib.sha256(raw).hexdigest()


def check_trimesh() -> dict:
    box = trimesh.creation.box()
    _, edge_counts = np.unique(box.edges_sorted, axis=0, return_counts=True)
    non_manifold = int((edge_counts > 2).sum())
    boundary = int((edge_counts < 2).sum())
    components = box.split(only_watertight=False)

    assert box.is_watertight, "Expected unit box to be watertight"
    assert non_manifold == 0 and boundary == 0, "Unexpected manifold/boundary edge defect"
    assert len(components) == 1, f"Expected 1 connected component, got {len(components)}"

    return {
        "trimesh_box_watertight": bool(box.is_watertight),
        "trimesh_box_components": len(components),
        "trimesh_box_non_manifold_edges": non_manifold,
    }


def check_ifc_and_clash() -> dict:
    model = ifcopenshell.file(schema="IFC4")
    project = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcProject", name="SmokeProject")
    ifcopenshell.api.run("unit.assign_unit", model, length={"is_metric": True, "raw": "METERS"})
    ctx = ifcopenshell.api.run("context.add_context", model, context_type="Model")
    body = ifcopenshell.api.run(
        "context.add_context",
        model,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=ctx,
    )
    site = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcBuilding", name="Building")
    storey = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcBuildingStorey", name="Level0")
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=site, products=[building])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=building, products=[storey])

    wall1 = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcWall", name="Wall1")
    wall2 = ifcopenshell.api.run("root.create_entity", model, ifc_class="IfcWall", name="Wall2")
    rep1 = ifcopenshell.api.run("geometry.add_wall_representation", model, context=body, length=4.0, height=2.0, thickness=0.4)
    rep2 = ifcopenshell.api.run("geometry.add_wall_representation", model, context=body, length=4.0, height=2.0, thickness=0.4)
    ifcopenshell.api.run("geometry.assign_representation", model, product=wall1, representation=rep1)
    ifcopenshell.api.run("geometry.assign_representation", model, product=wall2, representation=rep2)

    mat1 = np.eye(4, dtype=float)
    mat2 = np.array(
        [
            [0.0, -1.0, 0.0, 2.0],
            [1.0,  0.0, 0.0, -1.5],
            [0.0,  0.0, 1.0, 0.0],
            [0.0,  0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    ifcopenshell.api.run("geometry.edit_object_placement", model, product=wall1, matrix=mat1, is_si=True)
    ifcopenshell.api.run("geometry.edit_object_placement", model, product=wall2, matrix=mat2, is_si=True)
    ifcopenshell.api.run("spatial.assign_container", model, relating_structure=storey, products=[wall1, wall2])

    # Verify OpenCASCADE geometry triangulation & BVH tree
    geom_settings = ifcopenshell.geom.settings()
    _geom_tree = ifcopenshell.geom.tree()
    shape = ifcopenshell.geom.create_shape(geom_settings, wall1)
    verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
    faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
    assert verts.shape[0] > 0 and faces.shape[0] > 0, "Empty triangulated mesh from IfcOpenShell"
    assert np.isfinite(verts).all(), "Non-finite vertex coordinates"
    assert faces.min() >= 0 and faces.max() < len(verts), "Out-of-bounds face index"

    # Verify IfcClash runs end-to-end on the two crossing walls inside a temp folder
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ifc_path = tmp / "smoke.ifc"
        clash_out_path = tmp / "clash_out.json"
        model.write(str(ifc_path))

        cs = ClashSettings()
        cs.output = str(clash_out_path)
        cs.logger = logging.getLogger("scu_env_check")
        cs.logger.setLevel(logging.WARNING)
        if not cs.logger.handlers:
            cs.logger.addHandler(logging.NullHandler())

        clasher = Clasher(cs)
        clasher.clash_sets = [
            {
                "name": "smoke_intersection",
                "mode": "intersection",
                "tolerance": 0.005,
                "check_all": True,
                "a": [{"file": str(ifc_path)}],
            }
        ]
        clasher.clash()
        clasher.export()

        clash_data = json.loads(clash_out_path.read_text(encoding="utf-8"))
        assert isinstance(clash_data, list) and len(clash_data) == 1
        clashes = clash_data[0].get("clashes", {})
        assert len(clashes) >= 1, f"Expected >= 1 clash between crossing walls, got {len(clashes)}"

    return {
        "create_shape_verts": int(len(verts)),
        "create_shape_tris": int(len(faces)),
        "ifcclash_smoke_clashes": int(len(clashes)),
    }


def main() -> int:
    check_runtime()
    lock_sha256 = check_lockfile()
    trimesh_checks = check_trimesh()
    ifc_checks = check_ifc_and_clash()

    versions = {pkg: importlib.metadata.version(pkg) for pkg in REQUIRED_PKGS}
    manifest = {
        "python": sys.version.split()[0],
        "sysconfig_platform": sysconfig.get_platform(),
        "os_system": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "ifcopenshell_attr_version": getattr(ifcopenshell, "version", None),
        "requirements_lock_sha256": lock_sha256,
        "packages": versions,
        "checks": {**trimesh_checks, **ifc_checks},
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"OK: all environment checks passed. Manifest written to {OUT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
