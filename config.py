import os

from dotenv import load_dotenv

# The Docker worker sees the host .env through its source bind mount. Preserve
# explicit worker capture settings, especially the private volume destination.
_capture_env = {
    key: os.environ[key]
    for key in ("CANDIDATE_CAPTURE_ENABLED", "CANDIDATE_CAPTURE_DIR", "CANDIDATE_SHADOW_ENABLED")
    if key in os.environ
}
load_dotenv(override=True)
os.environ.update(_capture_env)

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
API_DEBUG = os.getenv("API_DEBUG", "False") == "True"

# ESMFold Configuration
ESMFOLD_LOCAL = os.getenv("ESMFOLD_LOCAL", "True") == "True"
ESMFOLD_MODEL_NAME = os.getenv("ESMFOLD_MODEL_NAME", "facebook/esmfold_v1")
# Remote API fallback (used when ESMFOLD_LOCAL=False)
ESMFOLD_API_URL = os.getenv("ESMFOLD_API_URL", "https://api.esmatlas.com/foldSequence/v1/pdb/")
ESMFOLD_TIMEOUT = int(os.getenv("ESMFOLD_TIMEOUT", 300))
ESMFOLD_RETRIES = int(os.getenv("ESMFOLD_RETRIES", 3))

# Database Configuration
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", 5432))
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_NAME = os.getenv("DB_NAME", "propredict")
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Redis Configuration
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/{REDIS_DB}"

# Celery Configuration
CELERY_BROKER_URL = REDIS_URL
CELERY_RESULT_BACKEND = REDIS_URL
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TIMEZONE = "UTC"
CELERY_TASK_TRACK_STARTED = True
CELERY_TASK_TIME_LIMIT = 30 * 60  # 30 minutes

# Agent Policy Thresholds
PLDDT_ACCEPT_THRESHOLD = float(os.getenv("PLDDT_ACCEPT_THRESHOLD", 75.0))
PLDDT_REFINE_THRESHOLD = float(os.getenv("PLDDT_REFINE_THRESHOLD", 60.0))
PLDDT_VARIANCE_THRESHOLD = float(os.getenv("PLDDT_VARIANCE_THRESHOLD", 30.0))
VARIANCE_REGION_PERCENT = float(os.getenv("VARIANCE_REGION_PERCENT", 10.0))

# MD Simulation Validation (Stage 4.5) — escalate when a trajectory looks unphysical
SIM_RMSD_MAX_NM = float(os.getenv("SIM_RMSD_MAX_NM", 2.0))  # CA RMSD blowup threshold (nm)
SIM_RG_DIVERGENCE_FACTOR = float(os.getenv("SIM_RG_DIVERGENCE_FACTOR", 3.0))  # max Rg / initial Rg before "diverged"

# Job Configuration
JOB_TIMEOUT_SECONDS = int(os.getenv("JOB_TIMEOUT_SECONDS", 600))
ENSEMBLE_NUM_SEEDS = int(os.getenv("ENSEMBLE_NUM_SEEDS", 1))

# Optional run capture. Shadow decisions require an active capture.
CANDIDATE_CAPTURE_ENABLED = os.getenv("CANDIDATE_CAPTURE_ENABLED", "False") == "True"
CANDIDATE_CAPTURE_DIR = os.getenv("CANDIDATE_CAPTURE_DIR", "./captures")
CANDIDATE_SHADOW_ENABLED = CANDIDATE_CAPTURE_ENABLED and os.getenv("CANDIDATE_SHADOW_ENABLED", "False") == "True"

# Iterative refinement: re-predict with new seeds / relax until accept or budget exhausted
REFINEMENT_MAX_ITERATIONS = int(os.getenv("REFINEMENT_MAX_ITERATIONS", 10))
REFINEMENT_PLDDT_PLATEAU_DELTA = float(os.getenv("REFINEMENT_PLDDT_PLATEAU_DELTA", 0.5))

# Structure result cache (Redis)
CACHE_TTL = int(os.getenv("CACHE_TTL", 86400))  # seconds; default 24 h
REDIS_CACHE_PREFIX = os.getenv("REDIS_CACHE_PREFIX", "propredict:structure:")

# Tool Feature Flags (set to True only after installing the tool)
ROSETTA_ENABLED = os.getenv("ROSETTA_ENABLED", "False") == "True"
GROMACS_ENABLED = os.getenv("GROMACS_ENABLED", "False") == "True"
GROMACS_BIN = os.getenv("GROMACS_BIN", "gmx")
OPENMM_ENABLED = os.getenv("OPENMM_ENABLED", "False") == "True"  # conda install -c conda-forge openmm
ROSETTAFOLD_ENABLED = os.getenv("ROSETTAFOLD_ENABLED", "False") == "True"  # see github.com/baker-lab/RoseTTAFold2
OPENFOLD_ENABLED = os.getenv("OPENFOLD_ENABLED", "False") == "True"  # see github.com/aqlaboratory/openfold

# Boltz-2: high-accuracy GPU backend (install: pip install -e ".[gpu]" — pinned Boltz commit)
BOLTZ_ENABLED = os.getenv("BOLTZ_ENABLED", "False") == "True"
BOLTZ_DIFFUSION_SAMPLES = int(os.getenv("BOLTZ_DIFFUSION_SAMPLES", 1))  # --diffusion_samples
BOLTZ_SAMPLING_STEPS = int(os.getenv("BOLTZ_SAMPLING_STEPS", 200))  # --sampling_steps
# False = fully local (msa: empty); True = use ColabFold MSA server (better accuracy, requires network)
BOLTZ_USE_MSA = os.getenv("BOLTZ_USE_MSA", "False") == "True"
BOLTZ_MSA_SERVER_URL = os.getenv("BOLTZ_MSA_SERVER_URL", "https://api.colabfold.com")

# MD Simulation parameters
MD_PRODUCTION_NS = float(os.getenv("MD_PRODUCTION_NS", 0.1))  # production run length (nanoseconds)

# Stage F — Membrane & Ligand environments
# insane.py: download from http://cgmartini.nl — set path here or place on PATH
INSANE_PATH = os.getenv("INSANE_PATH", "")
# GROMACS force field for membrane runs (must be installed in GROMACS data dir)
MEMBRANE_FF = os.getenv("MEMBRANE_FF", "charmm36-feb2026_cgenff-5.0")
# GNINA docking binary: https://github.com/gnina/gnina/releases
GNINA_BIN = os.getenv("GNINA_BIN", "gnina")

# Structure-aware mutation scoring (ProteinMPNN — MIT license)
# git clone https://github.com/dauparas/ProteinMPNN.git — weights (~26MB) ship in the clone.
# The container images pin the clone to commit 8907e66 (2023-06-27); a LOCAL clone is not
# pinned by anything, so check it matches before comparing scores against the ProteinGym
# validation or checkpoint benchmark numbers:
#   git -C "$PROTEINMPNN_PATH" rev-parse HEAD   # expect 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
PROTEINMPNN_PATH = os.getenv("PROTEINMPNN_PATH", "")
PROTEINMPNN_MODEL_NAME = os.getenv("PROTEINMPNN_MODEL_NAME", "v_48_020")
# Scoring reproducibility. SEED MUST BE NON-ZERO — ProteinMPNN's `if args.seed:` treats
# 0 as "unset" and randomizes, making scores non-reproducible (mutation_scan.py guards it).
PROTEINMPNN_SEED = int(os.getenv("PROTEINMPNN_SEED", "37"))
# Random decoding orders averaged per scan. Higher = less noise, linearly more compute.
# K=8 is measured, not guessed: swept over K in {2,4,8,16,32} on three domains under protocol
# v2 (benchmarks/sweep_decoding_orders.py; Process/mutation-scoring-consistency.md section 7).
# The quantity THIS value governs — the ranked per-sequence score f(mut)-f(WT) — reaches
# test-retest reliability >=0.98 on all three domains at K=8. The older ">=32" advice was
# calibrated on the four-term epistasis contrast, which is ~4x noisier and which the pipeline
# never computes. Noise falls as ~K^-0.5 (plain Monte-Carlo averaging), so K below 8 is
# predictable but NOT supported by the current two-draw measurement. A fixed K still does not
# buy a fixed reliability across proteins (ISSUES I-23): measure on the domain you care about.
PROTEINMPNN_NUM_DECODING_ORDERS = int(os.getenv("PROTEINMPNN_NUM_DECODING_ORDERS", "8"))
# score_only scoring protocol. "score_only/v2" (default) draws the K decoding orders once
# and shares them across every sequence in a call, so a score depends only on (backbone,
# sequence, model, K, seed) — invariant to batch composition, order and chunking.
# "score_only/v1" is the upstream CLI, whose per-sequence decoding orders depend on the
# sequence's INDEX in the batch; keep it only to reproduce pre-fix artifacts.
# See orchestrator/mpnn_score_only.py and Process/mutation-scoring-consistency.md.
PROTEINMPNN_SCORE_PROTOCOL = os.getenv("PROTEINMPNN_SCORE_PROTOCOL", "score_only/v2")

# Combinatorial / multi-site mutation search (hand-rolled AdaLead over a ProteinMPNN
# oracle). Cheap tier-2 score_only search loop, budget-capped tier-3 re-fold validation.
MUTATION_SEARCH_ENABLED = os.getenv("MUTATION_SEARCH_ENABLED", "False") == "True"
MUTATION_SEARCH_ROUNDS = int(os.getenv("MUTATION_SEARCH_ROUNDS", "10"))  # AdaLead rounds
MUTATION_SEARCH_CANDIDATES_PER_ROUND = int(
    os.getenv("MUTATION_SEARCH_CANDIDATES_PER_ROUND", "20")
)  # AdaLead lambda: candidates proposed/evaluated per round
MUTATION_SEARCH_MAX_SITES = int(os.getenv("MUTATION_SEARCH_MAX_SITES", "3"))  # cap on simultaneous mutations k
MUTATION_SEARCH_MAX_REFOLDS = int(
    os.getenv("MUTATION_SEARCH_MAX_REFOLDS", "5")
)  # tier-3 re-fold validation budget (the only expensive knob)

# Agentic refinement loop (Stage D — requires ANTHROPIC_API_KEY)
AGENT_ENABLED = os.getenv("AGENT_ENABLED", "False") == "True"
AGENT_API_KEY = os.getenv("AGENT_API_KEY", "")
AGENT_BASE_URL = os.getenv("AGENT_BASE_URL", "")
AGENT_MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5")
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", 5))
AGENT_MAX_MUTATIONS = int(
    os.getenv("AGENT_MAX_MUTATIONS", 3)
)  # apply_mutation calls per session, separate from AGENT_MAX_ITERATIONS

# Weights & Biases (optional benchmark tracking)
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "")
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
