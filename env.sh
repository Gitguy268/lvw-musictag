# source env.sh: keep caches on SDrive (Mac disk is the small one)
D="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export HF_HOME="$D/.cache/hf" UV_CACHE_DIR="$D/.cache/uv" PYTORCH_ENABLE_MPS_FALLBACK=1
export PATH="$D/.venv/bin:$PATH"
# numba cache files on exFAT segfault (seen 2026-12-16): keep them on the Mac disk
export NUMBA_CACHE_DIR="$HOME/.cache/numba-lvw-musictag"
# TMPDIR stays on the Mac: exFAT has no unix sockets, which torch_shm_manager needs
# HF_HOME moved, so point at the user's existing login token
# an if, not &&: under set -e a false test as the last line of a sourced file ends the script
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.cache/huggingface/token" ]; then export HF_TOKEN="$(cat "$HOME/.cache/huggingface/token")"; fi
