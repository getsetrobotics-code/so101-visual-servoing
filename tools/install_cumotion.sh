#!/usr/bin/env bash
# Install NVIDIA cuMotion (standalone Python library) into a Python environment.
#
#   bash tools/install_cumotion.sh                                  # uses `python3`
#   bash tools/install_cumotion.sh ~/miniconda3/envs/lerobot/bin/python
#
# Tested package: cuMotion 1.1.0, CUDA 12.6, x86_64, Ubuntu 22.04/24.04, Python 3.10-3.14.
# The library is not on PyPI: the wheel is downloaded from the NVIDIA release archive once and
# cached in ~/.cache/so101-cumotion.  ROS / Isaac ROS is NOT required.
set -euo pipefail

PY="${1:-python3}"
VERSION="1.1.0"
CUDA="12.6"
ARCH="$(uname -m)"
CACHE="${CUMOTION_CACHE:-$HOME/.cache/so101-cumotion/cumotion-${VERSION}-cuda${CUDA}-${ARCH}}"
URL="https://github.com/nvidia-isaac/cumotion/releases/download/v${VERSION}/cumotion-${VERSION}-cuda${CUDA}-${ARCH}.tar.gz"

if [[ "$ARCH" != "x86_64" ]]; then
    echo "This helper is for x86_64. On Jetson Orin use the cuda12.6-aarch64 archive from:" >&2
    echo "  https://github.com/nvidia-isaac/cumotion/releases/tag/v${VERSION}" >&2
    exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "warning: nvidia-smi not found - cuMotion needs an NVIDIA GPU (Turing or later)" >&2
fi

TAG="$("$PY" - <<'PY'
import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 14):
    raise SystemExit(f"Python {sys.version.split()[0]} is not supported (need 3.10-3.14)")
print(f"cp{sys.version_info.major}{sys.version_info.minor}")
PY
)"
echo "installing cuMotion ${VERSION} (CUDA ${CUDA}, ${TAG}) into $("$PY" -c 'import sys; print(sys.executable)')"

if [[ ! -d "$CACHE/python_wheels" ]]; then
    mkdir -p "$(dirname "$CACHE")"
    echo "downloading $URL"
    curl -fL --retry 3 -o "/tmp/cumotion-${VERSION}.tar.gz" "$URL"
    mkdir -p "$CACHE"
    tar xzf "/tmp/cumotion-${VERSION}.tar.gz" -C "$CACHE" --strip-components=1
fi

WHEEL="$(ls "$CACHE"/python_wheels/cumotion-"${VERSION}"-"${TAG}"-*.whl 2>/dev/null | head -1 || true)"
if [[ -z "$WHEEL" ]]; then
    echo "no wheel for ${TAG} in $CACHE/python_wheels" >&2
    exit 1
fi
"$PY" -m pip install --no-deps "$WHEEL"
"$PY" - <<'PY'
import cumotion
print("cumotion", cumotion.__file__, "imports OK")
PY

echo
echo "Done.  Check the robot model without moving the arm:"
echo "  $PY cumotion_mode/run.py --check"
