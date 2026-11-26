#!/usr/bin/env bash
#
# Set up the TRELLIS.2 worker for explodinator.
#
#   1. Clone shivampkumar/trellis-mac into deps/trellis-mac (pinned commit).
#   2. Apply our patches to it (PR #17 c++20 build fix, PR #11 cumesh fill_holes).
#   3. Create ml/trellis/.venv (uv, Python 3.11) and point trellis-mac's
#      .venv at it, so trellis-mac's setup.sh installs into OUR venv.
#   4. Run trellis-mac/setup.sh (clones TRELLIS.2, utils3d, mtl* Metal deps;
#      builds them with --no-build-isolation; runs patches/mps_compat.py).
#   5. Install the server deps (fastapi, uvicorn) and verify the Metal bake
#      stack imports, failing loudly if it does not.
#
# Idempotent: re-running skips clones/patches that are already done.
# Set TRELLIS_MAC_REF to override the pinned trellis-mac commit.
#
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

TRELLIS_MAC_URL="https://github.com/shivampkumar/trellis-mac"
TRELLIS_MAC_REF="${TRELLIS_MAC_REF:-d58628f}"   # main as of 2026-11-25
TM="$HERE/deps/trellis-mac"

# --- Metal toolchain -------------------------------------------------------
# The mtl* packages compile .metal shaders via `xcrun metal`. If xcode-select
# points at the Command Line Tools, xcrun can't see the Metal toolchain even
# when it's installed, so point DEVELOPER_DIR at Xcode.app for this script.
if ! xcrun --find metal >/dev/null 2>&1; then
    if [ -d /Applications/Xcode.app/Contents/Developer ]; then
        export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
    fi
fi
if ! xcrun --find metal >/dev/null 2>&1; then
    echo "Metal toolchain not found; downloading (needs Xcode.app)..."
    xcodebuild -downloadComponent MetalToolchain
fi
xcrun --find metal >/dev/null || { echo "ERROR: xcrun metal still unavailable"; exit 1; }
echo "Metal compiler: $(xcrun --find metal)"

# --- Clone + patch trellis-mac ---------------------------------------------
mkdir -p deps
if [ ! -d "$TM/.git" ]; then
    git clone "$TRELLIS_MAC_URL" "$TM"
    git -C "$TM" checkout "$TRELLIS_MAC_REF"
fi

apply_patch() {
    local p="$1"
    if git -C "$TM" apply --reverse --check "$HERE/patches/$p" >/dev/null 2>&1; then
        echo "  $p already applied"
    else
        echo "  applying $p"
        git -C "$TM" apply "$HERE/patches/$p"
    fi
}
echo "Patching trellis-mac..."
apply_patch pr17-cxx20.diff              # torch>=2.15 headers need -std=c++20; init Eigen submodule
apply_patch pr11-cumesh-fill-holes.diff  # re-enable decode-time cumesh fill_holes (fewer holes)

# --- venv ------------------------------------------------------------------
if [ ! -d "$HERE/.venv" ]; then
    uv venv "$HERE/.venv" --python 3.11
fi
if [ ! -e "$TM/.venv" ]; then
    ln -s ../../.venv "$TM/.venv"
fi

# --- upstream setup ----------------------------------------------------------
export MACOSX_DEPLOYMENT_TARGET=12.0
export VIRTUAL_ENV="$HERE/.venv"
(cd "$TM" && bash ./setup.sh)

# --- server deps -------------------------------------------------------------
uv pip install --python "$HERE/.venv/bin/python" "fastapi>=0.115" "uvicorn>=0.30" pydantic

# --- verify the Metal bake path ---------------------------------------------
echo
echo "Verifying Metal stack..."
"$HERE/.venv/bin/python" - <<'EOF'
import os, sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
assert torch.backends.mps.is_available(), "MPS not available"
import flex_gemm  # noqa: F401  (mtlgemm)
import o_voxel.postprocess as pp
backend = getattr(pp, "_BACKEND", None)
has_dr = getattr(pp, "_HAS_DR", False)
has_fg = getattr(pp, "_HAS_FLEX_GEMM", False)
print(f"torch {torch.__version__}  o_voxel backend={backend} mtldiffrast={has_dr} flex_gemm={has_fg}")
if backend != "metal" or not has_dr:
    sys.exit("ERROR: Metal bake path is NOT active; the CPU baker would take hours.")
print("Metal bake path OK")
EOF
echo
echo "Setup complete. Start the server with:"
echo "  cd $HERE && .venv/bin/python server.py"
