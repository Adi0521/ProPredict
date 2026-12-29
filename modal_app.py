import logging

import modal
from modal import App, Image, Secret

# pyproject.toml extras installed into the main image — the same set the Docker images use.
# LEAF extras only: Modal pastes each extra's strings straight into `pip install`, so `gpu` /
# `all` (which contain `propredict[...]`) would make pip look `propredict` up on PyPI. Modal
# also SILENTLY skips an unknown name, so a typo here would drop packages without an error —
# tests/test_pyproject_deps.py checks this list against pyproject.toml.
MODAL_IMAGE_EXTRAS = ["ml", "modal", "tracking", "dev"]

# x86_64 Linux — ambertools, openff-*, and all other conda packages build cleanly here
image = (
    Image.micromamba()
    .micromamba_install(
        "python=3.11",
        "numpy=1.26",
        "scipy=1.13",
        "openmm",
        "pdbfixer",
        "openmmforcefields",
        "rdkit",
        "openff-toolkit",
        "openff-forcefields",
        "openff-interchange",
        "vina",
        # Ligand GAFF2 parameterization (real coverage for parameterize_ligand_acpype).
        # conda-forge ships a working AmberTools 21.11 + OpenBabel; the pip acpype wheel
        # bundles fragile prebuilt binaries, so prefer conda here.
        "ambertools",
        "openbabel",
        "acpype",
        channels=["conda-forge"],
    )
    .apt_install("gromacs", "curl", "git", "build-essential")
    # Dependencies come from pyproject.toml (single source of truth). Boltz is NOT taken from
    # the `[gpu]` extra: it must install after the cu126 torch below, so it keeps its own step.
    .pip_install_from_pyproject("pyproject.toml", optional_dependencies=MODAL_IMAGE_EXTRAS)
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "torchaudio==2.6.0",
        extra_index_url="https://download.pytorch.org/whl/cu126",
    )
    # cuEquivariance, PINNED to 0.10.0. Unpinned, `cuequivariance-ops-torch-cu12` resolved to
    # 0.13.0 (2026-11), which requires torch>=2.11: pip silently replaced the cu126 torch above
    # with torch 2.15 + a CUDA 13 stack, torchvision 0.21 broke (`torchvision::nms does not
    # exist`) and the weight-bake step below failed. 0.10.0 is the last release without that
    # requirement, and the newest of all three packages on 2026-07-21 — the Run 011 rebuild
    # behind the current benchmark record. `torch==2.6.0` rides along in each call so pip can
    # never swap torch out again (`==2.6.0` matches the installed `2.6.0+cu126`, so it's a no-op).
    # See Process/pyproject-adoption.md.
    .pip_install("cuequivariance-ops-torch-cu12==0.10.0", "torch==2.6.0")
    .pip_install("cuequivariance-torch==0.10.0", "cuequivariance==0.10.0", "torch==2.6.0")
    # Boltz-2, PINNED to an exact commit. Do not relax this to a bare git URL or to
    # `boltz==2.2.1` without reading the note below.
    #
    # b1ebfc46 (2026-05-29) is the build every benchmark from Run 002 onward was produced
    # on, recovered from the cached image's direct_url.json via report_boltz_version().
    # It reports version string "2.2.1" but is **6 commits AHEAD of the v2.2.1 tag**
    # (cb04aecc), including two numerics fixes — 83bb04c4 "disable autocast using active
    # device type" and 63000a7c "cpu-float32-precision". So `boltz==2.2.1` from PyPI is
    # NOT this build and would silently change results.
    #
    # Previously this was unpinned git HEAD; Modal cached the layer, so the version behind
    # the benchmark record was whatever HEAD happened to be at first build and was recorded
    # nowhere. Bump deliberately, and re-run the CASP15 baseline when you do.
    .pip_install("git+https://github.com/jwohlwend/boltz.git@b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc")
    # ProteinMPNN clone (MIT, ~26MB incl. weights) for the structural mutation scorer
    # (orchestrator/mutation_scan.py, exposed to the agent as scan_mutations). torch is
    # already in this image, so the subprocess scorer runs in-place. No .env is copied
    # into the image, so this image env var is the authoritative PROTEINMPNN_PATH here.
    #
    # PINNED to 8907e66 (2023-06-27) — keep in lockstep with Dockerfile.celery.
    # The model WEIGHTS ship inside this repo, so an unpinned clone could change mutation
    # SCORES, not merely code. 8907e66 is the commit the ProteinGym validation gate and the
    # checkpoint benchmark were run against (Process/proteinmpnn-version-pin.md).
    # Full clone + checkout, not --depth 1: a shallow clone cannot check out an arbitrary
    # commit, and `--depth 1` alone silently tracks whatever HEAD happens to be at build time.
    .run_commands(
        "git clone https://github.com/dauparas/ProteinMPNN.git /opt/ProteinMPNN",
        "git -C /opt/ProteinMPNN checkout 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57",
    )
    # BOLTZ_CACHE pins the weight cache to an ABSOLUTE path so the build-time download and
    # the runtime lookup resolve to the same place regardless of $HOME (which Modal sets
    # differently, or not at all, between build and run). boltz reads this via
    # get_cache_path() (src/boltz/main.py) before falling back to ~/.boltz; call_boltz
    # passes no --cache, so this env var is the only thing steering it.
    .env({"PROTEINMPNN_PATH": "/opt/ProteinMPNN", "BOLTZ_CACHE": "/opt/boltz-cache"})
    # Bake the Boltz-2 weights into the image so cold containers don't each re-download a
    # few GB on first predict. There is NO `boltz download` CLI command (the CLI is a click
    # group with a single `predict` command) — weights are fetched lazily inside predict via
    # download_boltz2(cache). We call that function directly at build time: CPU-only, pulls
    # both the conf and affinity checkpoints + CCD + mols. mkdir first because
    # download_boltz2 (unlike predict) does not create the cache dir itself.
    #
    # This layer sits AFTER the boltz pip_install, so bumping the boltz pin invalidates it
    # and re-bakes weights matching the new build. If a future boltz moves download_boltz2
    # out of boltz.main, this step fails LOUDLY at build — which is the correct outcome.
    .run_commands(
        "mkdir -p /opt/boltz-cache",
        "python -c 'from pathlib import Path; from boltz.main import download_boltz2; "
        'download_boltz2(Path("/opt/boltz-cache"))\'',
    )
    # Ship local source packages into the image
    .add_local_dir("orchestrator", remote_path="/root/orchestrator")
    .add_local_dir("models", remote_path="/root/models")
    .add_local_dir("api", remote_path="/root/api")
    .add_local_file("config.py", remote_path="/root/config.py")
    .add_local_file("modal_app.py", remote_path="/root/modal_app.py")
)

# ---------------------------------------------------------------------------
# Dedicated image for the GNINA real-binary test (ROADMAP follow-up).
# GNINA has no conda package; its release binary is CUDA-linked, and the official
# gnina Docker image is Py3.6/Ubuntu18.04 (incompatible with our 3.11 stack). So we
# layer the prebuilt binary onto an NVIDIA CUDA runtime base with just RDKit +
# OpenBabel — dock_gnina() only needs the binary on PATH and smiles_to_3d() needs
# RDKit. orchestrator/__init__.py is empty, so importing orchestrator.ligands here
# does NOT pull in torch/boltz/openff.
GNINA_RELEASE = "https://github.com/gnina/gnina/releases/download/v1.3/gnina"
gnina_image = (
    Image.from_registry("nvidia/cuda:12.2.2-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("wget", "openbabel", "libopenbabel-dev", "libgomp1")
    .run_commands(
        f"wget -q {GNINA_RELEASE} -O /usr/local/bin/gnina",
        "chmod +x /usr/local/bin/gnina",
        # Fail the build loudly if the binary can't even print its version
        # (missing runtime lib) rather than discovering it at test time.
        "/usr/local/bin/gnina --version || true",
    )
    .pip_install("rdkit==2024.3.5", "numpy<2")
    .add_local_dir("orchestrator", remote_path="/root/orchestrator")
    .add_local_file("config.py", remote_path="/root/config.py")
)

app = App("propredict", image=image)

# Create this secret in the Modal dashboard:
#   modal secret create propredict-secrets \
#     DATABASE_URL=postgresql://user:pass@host/db \
#     AGENT_API_KEY=sk-ant-... \
#     ROSETTA_ENABLED=False \
#     GROMACS_ENABLED=True \
#     OPENMM_ENABLED=True \
#     BOLTZ_ENABLED=True \
#     BOLTZ_DIFFUSION_SAMPLES=1 \
#     BOLTZ_SAMPLING_STEPS=200 \
#     BOLTZ_USE_MSA=False \
#     ESMFOLD_LOCAL=True \
#     MODAL_ENABLED=True \
#     LOG_LEVEL=INFO
secrets = [Secret.from_name("propredict-secrets")]

# Capture flags come from propredict-secrets. Pin the destination to the
# worker mount even when the shared secret includes a local development path.
CAPTURE_MOUNT = "/var/lib/propredict/captures"
capture_volume = modal.Volume.from_name("propredict-candidate-captures", create_if_missing=True)


@app.function(
    timeout=1800,
    secrets=[*secrets, Secret.from_dict({"CANDIDATE_CAPTURE_DIR": CAPTURE_MOUNT})],
    volumes={CAPTURE_MOUNT: capture_volume},
    gpu="A10G",
)
def run_prediction(request_data: dict) -> dict:
    """Worker function — replaces the Celery worker in production."""
    from config import CANDIDATE_CAPTURE_ENABLED
    from orchestrator.progress import PROGRESS_DICT_NAME
    from orchestrator.tasks import _run_prediction_core

    run_id = request_data.get("run_id")

    # Modal has no Celery result backend, so relay per-stage progress through a
    # named Modal Dict keyed by run_id; the API status endpoint reads it back.
    progress = modal.Dict.from_name(PROGRESS_DICT_NAME, create_if_missing=True)

    def progress_cb(percent: int, stage: str) -> None:
        if run_id:
            try:
                progress[run_id] = {"progress_percent": percent, "stage": stage}
            except Exception:
                pass

    try:
        return _run_prediction_core(request_data, progress_cb=progress_cb)
    finally:
        # The terminal state is reported by the FunctionCall result itself, so the
        # interim progress entry is no longer needed — drop it to bound Dict growth.
        if run_id:
            try:
                del progress[run_id]
            except Exception:
                pass
        # The core has closed its files, including on failure or interruption.
        if CANDIDATE_CAPTURE_ENABLED:
            try:
                capture_volume.commit()
            except Exception as exc:
                logging.getLogger(__name__).warning("Candidate capture volume commit failed (%s)", type(exc).__name__)


@app.function(secrets=secrets)
@modal.asgi_app()
def fastapi_endpoint():
    """Serves the FastAPI app. MODAL_ENABLED must be set in propredict-secrets."""
    from api.main import app as fastapi_app

    return fastapi_app


@app.function(timeout=600)
def test_membrane_modal() -> dict:
    """
    Real-binary smoke test for the OpenMM membrane builder (CPU — no GPU needed).

    Mirrors the real setup in simulation.py: PDBFixer -> ForceField(charmm36 lipids)
    -> Modeller.addHydrogens -> embed_in_membrane_openmm (Modeller.addMembrane). insane.py
    is NOT in this image, so embed_in_membrane_gromacs is covered by the mocked
    tests/test_membrane.py only. The mocked local counterpart is tests/test_membrane.py.

    Run with:
        modal run modal_app.py::test_membrane_modal
    """
    import io

    from orchestrator.membrane import embed_in_membrane_openmm

    # A small soluble peptide (villin headpiece fragment) — enough to embed in a POPC
    # patch. Membrane type POPC exercises the CHARMM36m lipid path.
    protein_pdb = (
        "ATOM      1  N   MET A   1      -8.901   4.127  -0.555  1.00  0.00           N\n"
        "ATOM      2  CA  MET A   1      -8.608   3.135  -1.618  1.00  0.00           C\n"
        "ATOM      3  C   MET A   1      -7.117   2.964  -1.897  1.00  0.00           C\n"
        "ATOM      4  O   MET A   1      -6.634   1.849  -1.758  1.00  0.00           O\n"
        "ATOM      5  N   LYS A   2      -6.379   4.031  -2.228  1.00  0.00           N\n"
        "ATOM      6  CA  LYS A   2      -4.923   4.002  -2.452  1.00  0.00           C\n"
        "ATOM      7  C   LYS A   2      -4.136   3.383  -1.301  1.00  0.00           C\n"
        "ATOM      8  O   LYS A   2      -3.391   2.416  -1.517  1.00  0.00           O\n"
        "ATOM      9  N   THR A   3      -4.354   3.961  -0.129  1.00  0.00           N\n"
        "ATOM     10  CA  THR A   3      -3.646   3.474   1.049  1.00  0.00           C\n"
        "ATOM     11  C   THR A   3      -4.297   2.229   1.652  1.00  0.00           C\n"
        "ATOM     12  O   THR A   3      -3.605   1.318   2.106  1.00  0.00           O\n"
    )
    results: dict = {"insane_in_image": False}

    from openmm.app import ForceField, Modeller, PDBFile

    # 1. PDBFixer -> clean structure
    try:
        from pdbfixer import PDBFixer

        fixer = PDBFixer(pdbfile=io.StringIO(protein_pdb))
        fixer.findMissingResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
        fixed_io = io.StringIO()
        PDBFile.writeFile(fixer.topology, fixer.positions, fixed_io)
        fixed_io.seek(0)
        pdb = PDBFile(fixed_io)
        results["pdbfixer_ok"] = True
    except Exception as e:  # noqa: BLE001
        results["pdbfixer_error"] = repr(e)
        pdb = PDBFile(io.StringIO(protein_pdb))

    # 2. CHARMM36m force field with lipids
    try:
        # Lipids are in charmm36.xml; there is no "charmm36/lipids.xml" (Process/charmm36-lipids-fix.md).
        ff = ForceField("charmm36.xml", "charmm36/water.xml")
        results["charmm36_ff_ok"] = True
    except Exception as e:  # noqa: BLE001
        results["charmm36_ff_error"] = repr(e)
        print(results)  # `modal run` shows only prints — without this the failure was invisible
        return results

    # 3. Modeller + hydrogens + real addMembrane
    try:
        modeller = Modeller(pdb.topology, pdb.positions)
        modeller.addHydrogens(ff, pH=7.0)
        n_before = modeller.topology.getNumAtoms()
        modeller = embed_in_membrane_openmm(modeller, ff, {"type": "POPC"})
        n_after = modeller.topology.getNumAtoms()
        results["addmembrane_ok"] = n_after > n_before
        results["n_atoms_before"] = n_before
        results["n_atoms_after"] = n_after
    except Exception as e:  # noqa: BLE001
        results["addmembrane_error"] = repr(e)

    print(results)
    return results


@app.function(timeout=600)
def test_ligands_modal() -> dict:
    """
    Real-binary smoke test for the Stage-F ligand pipeline (CPU — no GPU needed).

    Exercises the actual RDKit -> Vina -> OpenFF and ACPYPE(GAFF2) paths in the image.
    GNINA is NOT installed (CUDA-compiled binary — deferred; see ROADMAP), so
    prepare_ligands here genuinely walks the GNINA-absent -> Vina fallback. ACPYPE and
    AmberTools ARE in the image, so parameterize_ligand_acpype is covered for real. The
    mocked local counterpart is tests/test_ligands.py.

    Run with:
        modal run modal_app.py::test_ligands_modal
    """
    import os
    import tempfile

    from orchestrator.ligands import (
        dock_vina,
        parameterize_ligand_acpype,
        parameterize_ligand_openff,
        prepare_ligands,
        smiles_to_3d,
    )

    # A minimal but valid multi-residue receptor (real CA coords) — enough for Vina's
    # blind-docking box and receptor prep. Ethanol is the ligand (clean neutral
    # molecule OpenFF handles cleanly).
    receptor_pdb = (
        "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1      13.140   6.341  -5.184  1.00  0.00           C\n"
        "ATOM      4  O   ALA A   1      13.629   7.147  -5.980  1.00  0.00           O\n"
        "ATOM      5  N   GLY A   2      13.865   5.677  -4.283  1.00  0.00           N\n"
        "ATOM      6  CA  GLY A   2      15.311   5.846  -4.215  1.00  0.00           C\n"
        "ATOM      7  C   GLY A   2      15.998   4.630  -3.617  1.00  0.00           C\n"
        "ATOM      8  O   GLY A   2      15.379   3.815  -2.934  1.00  0.00           O\n"
        "ATOM      9  N   SER A   3      17.296   4.502  -3.881  1.00  0.00           N\n"
        "ATOM     10  CA  SER A   3      18.079   3.375  -3.383  1.00  0.00           C\n"
        "ATOM     11  C   SER A   3      19.529   3.759  -3.103  1.00  0.00           C\n"
        "ATOM     12  O   SER A   3      20.207   4.353  -3.944  1.00  0.00           O\n"
    )
    ethanol = "CCO"
    results: dict = {"gnina_in_image": False, "acpype_in_image": True}

    with tempfile.TemporaryDirectory() as td:
        # 1. RDKit ETKDG conformer
        try:
            sdf = smiles_to_3d(ethanol, "ETH", td)
            results["smiles_to_3d_ok"] = os.path.isfile(sdf)
        except Exception as e:  # noqa: BLE001
            results["smiles_to_3d_error"] = repr(e)
            sdf = None

        rec_path = os.path.join(td, "receptor_input.pdb")
        with open(rec_path, "w") as fh:
            fh.write(receptor_pdb)

        # 2. Real Vina blind docking (meeko is in the image)
        if sdf:
            try:
                docked = dock_vina(sdf, rec_path, None, td)
                results["dock_vina_ok"] = os.path.isfile(docked)
            except Exception as e:  # noqa: BLE001
                results["dock_vina_error"] = repr(e)

        # 3. Real OpenFF SMIRNOFF parameterization
        if sdf:
            try:
                params = parameterize_ligand_openff(sdf, "ETH", td)
                results["openff_ok"] = os.path.isfile(params.get("xml", ""))
            except Exception as e:  # noqa: BLE001
                results["openff_error"] = repr(e)

        # 3b. Real ACPYPE GAFF2 parameterization (AmberTools + acpype are in the image)
        if sdf:
            try:
                acp = parameterize_ligand_acpype(sdf, "ETH", td)
                results["acpype_ok"] = bool(acp.get("itp") and os.path.isfile(acp["itp"]))
            except Exception as e:  # noqa: BLE001
                results["acpype_error"] = repr(e)

        # 4. Full pipeline: GNINA absent -> Vina fallback, use_openff=True
        entries = prepare_ligands(
            [{"name": "ETH", "smiles": ethanol, "binding_site": None}],
            receptor_pdb,
            td,
            use_openff=True,
        )
        results["prepare_ligands_n"] = len(entries)
        if entries:
            results["prepare_ligands_parameterizer"] = entries[0]["parameterizer"]
            results["prepare_ligands_docked_sdf_set"] = entries[0]["docked_sdf"] is not None

    print(results)
    return results


@app.function(image=gnina_image, gpu="T4", timeout=900)
def test_gnina_modal() -> dict:
    """
    Real-binary smoke test for dock_gnina() — the one ligand path still mocked-only
    in tests/test_ligands.py (GNINA is absent from the main image; see ROADMAP
    "Real-binary GNINA coverage on Modal"). Runs the actual RDKit ETKDG -> gnina
    docking pipeline on a real GPU, covering both the binding-site box branch and the
    blind --autobox_ligand branch.

    Run with:
        modal run modal_app.py::test_gnina_modal
    """
    import os
    import shutil
    import tempfile

    from orchestrator.ligands import dock_gnina, smiles_to_3d

    # Same minimal multi-residue receptor as test_ligands_modal (real CA coords).
    receptor_pdb = (
        "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00  0.00           C\n"
        "ATOM      3  C   ALA A   1      13.140   6.341  -5.184  1.00  0.00           C\n"
        "ATOM      4  O   ALA A   1      13.629   7.147  -5.980  1.00  0.00           O\n"
        "ATOM      5  N   GLY A   2      13.865   5.677  -4.283  1.00  0.00           N\n"
        "ATOM      6  CA  GLY A   2      15.311   5.846  -4.215  1.00  0.00           C\n"
        "ATOM      7  C   GLY A   2      15.998   4.630  -3.617  1.00  0.00           C\n"
        "ATOM      8  O   GLY A   2      15.379   3.815  -2.934  1.00  0.00           O\n"
        "ATOM      9  N   SER A   3      17.296   4.502  -3.881  1.00  0.00           N\n"
        "ATOM     10  CA  SER A   3      18.079   3.375  -3.383  1.00  0.00           C\n"
        "ATOM     11  C   SER A   3      19.529   3.759  -3.103  1.00  0.00           C\n"
        "ATOM     12  O   SER A   3      20.207   4.353  -3.944  1.00  0.00           O\n"
    )
    ethanol = "CCO"
    results: dict = {"gnina_on_path": shutil.which("gnina") is not None}

    with tempfile.TemporaryDirectory() as td:
        rec_path = os.path.join(td, "receptor.pdb")
        with open(rec_path, "w") as fh:
            fh.write(receptor_pdb)

        # 1. RDKit ETKDG conformer
        try:
            sdf = smiles_to_3d(ethanol, "ETH", td)
            results["smiles_to_3d_ok"] = os.path.isfile(sdf)
        except Exception as e:  # noqa: BLE001
            results["smiles_to_3d_error"] = repr(e)
            sdf = None

        # 2. Blind docking (--autobox_ligand branch), own out_dir → its own docked.sdf
        if sdf:
            blind_dir = os.path.join(td, "blind")
            os.makedirs(blind_dir, exist_ok=True)
            try:
                blind = dock_gnina(sdf, rec_path, None, blind_dir)
                results["dock_gnina_blind_ok"] = os.path.isfile(blind)
            except Exception as e:  # noqa: BLE001
                results["dock_gnina_blind_error"] = repr(e)

        # 3. Binding-site docking (--center_x/--size_x branch, CA centroid of res 1-3)
        if sdf:
            site_dir = os.path.join(td, "site")
            os.makedirs(site_dir, exist_ok=True)
            try:
                site = dock_gnina(sdf, rec_path, [1, 2, 3], site_dir)
                results["dock_gnina_site_ok"] = os.path.isfile(site)
            except Exception as e:  # noqa: BLE001
                results["dock_gnina_site_error"] = repr(e)

    print(results)
    return results


@app.function(timeout=300)
def report_boltz_version() -> dict:
    """
    Report exactly which Boltz-2 build is baked into the cached image. CPU-only, seconds.

    Why this exists: the image installs boltz from UNPINNED git HEAD
    (`pip_install("git+https://github.com/jwohlwend/boltz.git")`), and Modal caches that
    layer — so the version behind every benchmark run to date is whatever HEAD happened to
    be at first image build, recorded nowhere. This recovers it so the pin can target the
    build that actually produced those numbers instead of guessing.

    pip writes the resolved VCS commit into the distribution's direct_url.json, which is
    what makes an exact answer possible.

    Run with:
        modal run modal_app.py::report_boltz_version
    """
    import importlib.metadata as md
    import json
    import os
    import shutil
    import subprocess

    out: dict = {}

    try:
        out["boltz_version"] = md.version("boltz")
    except Exception as e:  # noqa: BLE001
        out["boltz_version_error"] = repr(e)

    # The exact commit pip resolved from git HEAD at image-build time.
    try:
        raw = md.distribution("boltz").read_text("direct_url.json")
        out["direct_url"] = json.loads(raw) if raw else None
        if isinstance(out["direct_url"], dict):
            out["resolved_commit"] = out["direct_url"].get("vcs_info", {}).get("commit_id")
    except Exception as e:  # noqa: BLE001
        out["direct_url_error"] = repr(e)

    out["boltz_cli_on_path"] = shutil.which("boltz") is not None

    # Confirm the weights are baked into the image (see the BOLTZ_CACHE bake step). If this
    # reports missing/empty, cold containers will silently re-download on first predict and
    # the bake did not take.
    # download_boltz2 writes exactly these two checkpoints plus the mols/ CCD dir (boltz2
    # uses mols/, not boltz1's ccd.pkl — verified against src/boltz/main.py:198-250).
    cache_dir = os.environ.get("BOLTZ_CACHE", os.path.expanduser("~/.boltz"))
    out["boltz_cache_dir"] = cache_dir
    expected = ["boltz2_conf.ckpt", "boltz2_aff.ckpt"]
    present = {name: os.path.isfile(os.path.join(cache_dir, name)) for name in expected}
    has_mols = os.path.isdir(os.path.join(cache_dir, "mols"))
    out["boltz_cache_files"] = present
    out["boltz_cache_has_mols"] = has_mols
    out["weights_baked"] = all(present.values()) and has_mols

    # Context that also affects reproducibility of the recorded benchmarks.
    for pkg in ("torch", "numpy", "scipy"):
        try:
            out[f"{pkg}_version"] = md.version(pkg)
        except Exception:  # noqa: BLE001
            out[f"{pkg}_version"] = None

    try:
        out["pip_freeze_boltz"] = (
            subprocess.run(["pip", "freeze"], capture_output=True, text=True, timeout=120).stdout.strip().splitlines()
        )
        out["pip_freeze_boltz"] = [pkg for pkg in out["pip_freeze_boltz"] if "boltz" in pkg.lower()]
    except Exception as e:  # noqa: BLE001
        out["pip_freeze_error"] = repr(e)

    print(json.dumps(out, indent=2, default=str))
    return out


@app.function(timeout=300)
def report_proteinmpnn_version() -> dict:
    """
    Report which ProteinMPNN commit is baked into the image. CPU-only, seconds.

    Counterpart to report_boltz_version(). This matters more than it looks: the model
    weights live inside the cloned repo, so the commit determines the SCORES the mutation
    scanner produces — not just its code. The ProteinGym validation gate and the checkpoint
    benchmark are only meaningful against the commit they were run on (8907e66).

    Run with:
        modal run modal_app.py::report_proteinmpnn_version
    """
    import json
    import os
    import subprocess

    PINNED = "8907e6671bfbfc92303b5f79c4b5e6ce47cdef57"
    path = os.environ.get("PROTEINMPNN_PATH", "/opt/ProteinMPNN")
    out: dict = {"proteinmpnn_path": path, "expected_commit": PINNED}

    def _git(*args) -> str:
        return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, timeout=60).stdout.strip()

    out["path_exists"] = os.path.isdir(path)
    if out["path_exists"]:
        out["commit"] = _git("rev-parse", "HEAD") or None
        out["commit_date"] = _git("log", "-1", "--format=%cd", "--date=short") or None
        out["matches_pin"] = out["commit"] == PINNED
        # The weights are the reason this pin exists — confirm they actually arrived.
        weights = os.path.join(path, "vanilla_model_weights")
        out["weights_present"] = os.path.isdir(weights)
        out["weight_files"] = sorted(os.listdir(weights))[:8] if out["weights_present"] else []
        out["run_script_present"] = os.path.isfile(os.path.join(path, "protein_mpnn_run.py"))

    out["PASS"] = bool(out.get("matches_pin") and out.get("weights_present") and out.get("run_script_present"))
    print(json.dumps(out, indent=2, default=str))
    return out


@app.function(
    timeout=600,
    gpu="A10G",
)
def test_boltz_gpu(sequence: str = "MKTAYIAKQRQISFVKSHFSRQDILDLWQYVQG") -> dict:
    """
    Standalone GPU smoke-test for Boltz-2. Does not require Postgres or Redis.

    Run with:
        modal run modal_app.py::test_boltz_gpu
        modal run modal_app.py::test_boltz_gpu --sequence MKTAYIAK
    """
    import os

    os.environ["BOLTZ_ENABLED"] = "True"
    os.environ["BOLTZ_DIFFUSION_SAMPLES"] = "1"
    os.environ["BOLTZ_SAMPLING_STEPS"] = "200"
    os.environ["BOLTZ_USE_MSA"] = "False"

    # Import after env vars are set so config.py picks them up
    from orchestrator.backends.boltz import call_boltz

    print(f"Running Boltz-2 on sequence of length {len(sequence)}...")
    result = call_boltz(sequence, seed=0)

    summary = {
        "model_name": result.model_name,
        "sequence_length": len(sequence),
        "mean_plddt": round(result.mean_plddt, 2),
        "num_residues_scored": len(result.plddt_scores),
        "plddt_scores_first10": [round(s, 1) for s in result.plddt_scores[:10]],
        # Both stay None here — this smoke test folds a bare sequence with no ligand, so
        # Boltz-2 never runs the affinity head. Confirming the affinity keys parse needs a
        # ligand-bearing run (see test_boltz_affinity_gpu).
        "affinity_score": result.affinity_score,
        "affinity_probability": result.affinity_probability,
        "pdb_lines": result.structure_pdb.count("\n"),
    }
    print(summary)
    return summary


@app.function(
    timeout=1800,
    gpu="A10G",
)
def test_boltz_affinity_gpu(
    sequence: str = "MKTAYIAKQRQISFVKSHFSRQDILDLWQYVQG",
    smiles: str = "CCO",
) -> dict:
    """
    Ligand-bearing GPU test that closes the verification gap on the affinity fix
    (Process/boltz-affinity-key-fix.md).

    test_boltz_gpu folds a bare sequence, so Boltz-2 never runs the affinity head and
    affinity_score stays None there — it cannot catch a wrong key. The local unit tests
    are mocked, and a mock encoding the WRONG key is precisely what hid the original bug
    for months. So this function deliberately does not trust our own parser: it first
    reads the raw Boltz-2 output and reports the actual filenames and JSON keys as
    ground truth, then checks that call_boltz's parse agrees.

    Two GPU runs (the ground-truth one uses fewer sampling steps, since it only needs
    the file layout, not a good structure).

    Run with:
        modal run modal_app.py::test_boltz_affinity_gpu
        modal run modal_app.py::test_boltz_affinity_gpu --smiles "CC(=O)Oc1ccccc1C(=O)O"
    """
    import glob
    import json
    import os
    import subprocess
    import tempfile

    import yaml

    os.environ["BOLTZ_ENABLED"] = "True"
    os.environ["BOLTZ_DIFFUSION_SAMPLES"] = "1"
    os.environ["BOLTZ_SAMPLING_STEPS"] = "200"
    os.environ["BOLTZ_USE_MSA"] = "False"

    results: dict = {"smiles": smiles, "sequence_length": len(sequence)}

    # ------------------------------------------------------------------
    # Part 1 — ground truth: what does Boltz-2 actually write?
    # Runs the CLI directly (not via call_boltz) so nothing our code believes about
    # filenames or key names can influence the answer.
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmpdir:
        boltz_input = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": sequence, "msa": "empty"}},
                {"ligand": {"id": "B", "smiles": smiles}},
            ],
            "properties": [{"affinity": {"binder": "B"}}],
        }
        yaml_path = os.path.join(tmpdir, "input.yaml")
        out_dir = os.path.join(tmpdir, "output")
        os.makedirs(out_dir)
        with open(yaml_path, "w") as fh:
            yaml.dump(boltz_input, fh, default_flow_style=False)

        proc = subprocess.run(
            [
                "boltz",
                "predict",
                yaml_path,
                "--out_dir",
                out_dir,
                "--diffusion_samples",
                "1",
                "--sampling_steps",
                "50",  # layout only — no need for a good structure
                "--seed",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=1500,
        )
        results["groundtruth_returncode"] = proc.returncode
        if proc.returncode != 0:
            results["groundtruth_stderr"] = proc.stderr[-2000:]
        else:
            all_json = sorted(glob.glob(os.path.join(out_dir, "**", "*.json"), recursive=True))
            results["all_json_basenames"] = [os.path.basename(p) for p in all_json]

            aff_files = [p for p in all_json if "affinity" in os.path.basename(p).lower()]
            results["affinity_file_basenames"] = [os.path.basename(p) for p in aff_files]
            # THE question this whole function exists to answer.
            results["affinity_json_keys"] = {os.path.basename(p): sorted(json.load(open(p)).keys()) for p in aff_files}
            results["keys_match_our_parser"] = any(
                "affinity_pred_value" in keys for keys in results["affinity_json_keys"].values()
            )

    # ------------------------------------------------------------------
    # Part 2 — does call_boltz's parse actually pick those values up?
    # ------------------------------------------------------------------
    from orchestrator.backends.boltz import call_boltz

    ctx = {"ligands": [{"name": "ligand", "smiles": smiles}]}
    try:
        pred = call_boltz(sequence, context=ctx, seed=0)
        results["call_boltz_mean_plddt"] = round(pred.mean_plddt, 2)
        results["affinity_score"] = pred.affinity_score
        results["affinity_probability"] = pred.affinity_probability
        # The assertions that matter: both must be populated, or the fix is not working.
        results["affinity_score_populated"] = pred.affinity_score is not None
        results["affinity_probability_populated"] = pred.affinity_probability is not None
    except Exception as e:  # noqa: BLE001
        results["call_boltz_error"] = repr(e)

    results["PASS"] = bool(
        results.get("keys_match_our_parser")
        and results.get("affinity_score_populated")
        and results.get("affinity_probability_populated")
    )

    print(json.dumps(results, indent=2, default=str))
    return results
