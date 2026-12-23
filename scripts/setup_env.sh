#!/usr/bin/env bash
set -euo pipefail

dry_run=0
build_only=0
while (($#)); do
  case "$1" in
    --dry-run)
      dry_run=1
      ;;
    --build-only)
      build_only=1
      ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/setup_env.sh [--dry-run] [--build-only]

Create a Conda environment, install the project dependencies, compile the local
SageAttention extensions, and execute a GPU attention smoke test for every model.
Requires Linux x86_64, Conda, and an NVIDIA SM120 GPU with a working driver.

Environment variables:
  ENV_PREFIX       Environment path (default: <conda-base>/envs/unimev2-sage).
  PYTHON_VERSION   Python version for the environment (default: 3.14).
  CUDA_VERSION     Toolkit and PyTorch wheel CUDA version (default: 13.2).
  TORCH_INDEX_URL  PyTorch wheel index (default: the matching official CUDA index).
  MAX_JOBS         Parallel extension build jobs (default: 4).
  CONDA_EXE        Conda executable, if it is not available on PATH.

An existing Conda environment at ENV_PREFIX is updated in place. No environment
is deleted. CUDA, the C++ compiler, and Python dependencies are installed there;
the script does not install a system driver or change the Conda base environment.
Use --build-only to rebuild and test an existing environment without installing
packages or changing its Conda configuration.

All models use SDPA by default. Base, Medium, and Large also support local
SageAttention extensions, which this script builds and tests independently.
FA4 and Sage3 are optional alternatives and are not installed by this script.

Examples:
  bash scripts/setup_env.sh --dry-run
  bash scripts/setup_env.sh
  bash scripts/setup_env.sh --build-only
  ENV_PREFIX=/path/to/new-env MAX_JOBS=2 bash scripts/setup_env.sh
HELP
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\nUse --help for usage.\n' "$1" >&2
      exit 2
      ;;
  esac
  shift
done

run() {
  printf '\n+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$dry_run" == 0 ]]; then
    "$@"
  fi
}

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$REPO_ROOT"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$CONDA_BIN" ]]; then
  printf 'Install Conda first, or set CONDA_EXE to its executable.\n' >&2
  exit 1
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  printf 'The local SageAttention build targets Linux x86_64 and SM120.\n' >&2
  exit 1
fi

CONDA_BASE="$(realpath -- "$("$CONDA_BIN" info --base)")"
ENV_PREFIX="$(realpath -m -- "${ENV_PREFIX:-$CONDA_BASE/envs/unimev2-sage}")"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
CUDA_VERSION="${CUDA_VERSION:-13.2}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu${CUDA_VERSION//./}}"
MAX_JOBS="${MAX_JOBS:-4}"

if [[ "$ENV_PREFIX" == "$CONDA_BASE" ]]; then
  printf 'Choose a separate ENV_PREFIX instead of the Conda base environment.\n' >&2
  exit 1
fi
if [[ -e "$ENV_PREFIX" && ! -d "$ENV_PREFIX/conda-meta" ]]; then
  printf 'ENV_PREFIX exists but is not a Conda environment: %s\n' "$ENV_PREFIX" >&2
  exit 1
fi
if [[ "$build_only" == 1 && ! -d "$ENV_PREFIX/conda-meta" ]]; then
  printf -- '--build-only requires an existing Conda environment: %s\n' "$ENV_PREFIX" >&2
  exit 1
fi

printf 'Preparing environment: %s\n' "$ENV_PREFIX"
if [[ "$build_only" == 0 ]]; then
  action=create
  if [[ -d "$ENV_PREFIX/conda-meta" ]]; then
    action=install
  fi
  run "$CONDA_BIN" "$action" --yes --prefix "$ENV_PREFIX" --override-channels \
    --channel nvidia --channel conda-forge \
    "python=$PYTHON_VERSION" pip "cuda-toolkit=$CUDA_VERSION" "cuda-version=$CUDA_VERSION" "gxx_linux-64=13"
fi

# nvcc must run beside its profile to find cicc; Conda keeps CUDA headers in a separate target directory.
cuda_home="$ENV_PREFIX"
cuda_include="$ENV_PREFIX/include"
if [[ -f "$ENV_PREFIX/targets/x86_64-linux/include/cuda_runtime.h" ]]; then
  cuda_include="$ENV_PREFIX/targets/x86_64-linux/include"
fi
if [[ "$build_only" == 0 ]]; then
  run "$CONDA_BIN" env config vars set --prefix "$ENV_PREFIX" \
    "CUDA_HOME=$cuda_home" "CUDA_INC_PATH=$cuda_include"
fi
environment=("$CONDA_BIN" run --no-capture-output --prefix "$ENV_PREFIX" env
  "CUDA_HOME=$cuda_home" "CUDA_INC_PATH=$cuda_include" "MAX_JOBS=$MAX_JOBS" PYTHONDONTWRITEBYTECODE=1)

if [[ "$build_only" == 0 ]]; then
  mapfile -t torch_packages < <(sed -n -E '/^(torch|torchvision)==/p' requirements.txt)
  run "${environment[@]}" python -m pip install --upgrade pip setuptools wheel ninja packaging
  run "${environment[@]}" python -m pip install --index-url "$TORCH_INDEX_URL" "${torch_packages[@]}"
  run "${environment[@]}" python -m pip install -r "$REPO_ROOT/requirements-dev.txt"
fi
run "${environment[@]}" python -m pip check
run "${environment[@]}" "$cuda_home/bin/nvcc" --version

printf '\nChecking CUDA and the selected GPU.\n'
run "${environment[@]}" python - "$CUDA_VERSION" <<'PY'
import sys

import torch

if torch.version.cuda != sys.argv[1]:
    raise RuntimeError(f"Expected a CUDA {sys.argv[1]} PyTorch wheel, found {torch.__version__}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable; check the NVIDIA driver and CUDA_VISIBLE_DEVICES")
if torch.cuda.get_device_capability(0) != (12, 0):
    raise RuntimeError("The local SageAttention extensions require an SM120 GPU")
print(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; GPU {torch.cuda.get_device_name(0)}", flush=True)
PY

for model in UniMEV2Base UniMEV2Medium UniMEV2Large; do
  printf '\nBuilding SageAttention for %s.\n' "$model"
  run "${environment[@]}" python -m "models.$model.optimized.vendor.build_sage"
done

printf '\nExecuting attention kernels on the GPU.\n'
run "${environment[@]}" python - <<'PY'
import importlib

import torch

for name in ("UniMEV2Small", "UniMEV2Base", "UniMEV2Medium", "UniMEV2Large"):
    package = importlib.import_module(f"models.{name}.optimized")
    attention = importlib.import_module(f"models.{name}.optimized.attention")
    config = package.Config()
    backend = "sdpa" if name == "UniMEV2Small" else "sage_attention"
    attention.preflight_backend(backend, "cuda:0")
    shape = (1, config.heads, 256, config.dim // config.heads)
    forward = torch.compile(attention.attention, fullgraph=True)
    with torch.inference_mode():
        query, key, value = (torch.randn(shape, device="cuda:0", dtype=torch.bfloat16) for _ in range(3))
        output = forward(query, key, value, backend=backend)
        torch.cuda.synchronize()
        if not torch.isfinite(output).all():
            raise RuntimeError(f"Invalid {backend} output for {name}")
    print(f"{name}: compiled {backend} GPU kernel passed", flush=True)
PY

if [[ "$dry_run" == 1 ]]; then
  printf '\nDry run complete. No installation, build, or GPU test was executed.\n'
else
  printf '\nEnvironment and GPU attention checks passed.\n'
  printf 'Activate with: conda activate %q\n' "$ENV_PREFIX"
  printf 'Pipeline example: bash scripts/pipeline.sh --dataset BraTS-2023-GLI --model UniMEV2Base\n'
  printf 'All models default to SDPA. Set ATTENTION_BACKEND=sage_attention to enable Sage for Base/Medium/Large.\n'
  printf 'Rebuild after changing Python, PyTorch, or CUDA.\n'
fi
