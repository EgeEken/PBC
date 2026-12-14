#!/usr/bin/env bash
# Optional installations: a failed upstream build cannot disable the PBC application.
set -uo pipefail
export PBC_EXPERIMENTAL_ROOT=/opt/pbc-experimental
root="$PBC_EXPERIMENTAL_ROOT"
export UV_PYTHON_INSTALL_DIR="$root/python"
export UV_CACHE_DIR=/tmp/uv-cache
export MAX_JOBS=2
mkdir -p "$root/bin"
clone_pin() {
  git init -q "$2" && git -C "$2" remote add origin "$1" &&
  git -C "$2" fetch --depth 1 origin "$3" && git -C "$2" checkout -q FETCH_HEAD
}
venv() {
  uv python install 3.12.10 &&
  uv venv --python 3.12.10 --seed "$1" &&
  "$1/bin/python" -m pip install --no-cache-dir torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu
}
install_pulse() {
  clone_pin https://github.com/microsoft/GenCodec.git "$root/GenCodec" cdb5a73508b6206676aca800fe7f5b3ffc24b218 &&
  venv "$root/pulse-env" &&
  "$root/pulse-env/bin/python" -m pip install --no-cache-dir "$root/GenCodec/PULSE[download]" &&
  (cd "$root/GenCodec/PULSE" && "$root/pulse-env/bin/python" download_models.py --models pulse-mse)
}
install_jpegai() {
  clone_pin https://github.com/ssoufiene/jpeg_ai_starter.git "$root/jpeg-ai" 10c5c503172445f7853cf29d67398d71262a9d7d &&
  venv "$root/jpeg-ai/.venv" &&
  (cd "$root/jpeg-ai" &&
    .venv/bin/python -m pip install --no-cache-dir -r ubuntu/requirements-base.txt &&
    # ptflops 0.7.x moved convolution hooks into pytorch_ops; only the profiling import changes.
    sed -i 's/from ptflops.flops_counter import conv_flops_counter_hook/from ptflops.pytorch_ops import conv_flops_counter_hook/' src/codec/components/base_layers/conv_quant_layers.py &&
    JPEG_AI_SKIP_TRAINING_MODELS=1 bash ubuntu/download_official_models.sh &&
    .venv/bin/python scripts/build_native_extensions.py)
}
install_vvc() {
  clone_pin https://github.com/fraunhoferhhi/vvenc.git "$root/vvenc" 02244dad67260010348e59a34a68e82dbdeeeb2e &&
  clone_pin https://github.com/fraunhoferhhi/vvdec.git "$root/vvdec" ee4f53990b326b770aa9b372837efec78f9e4db6 &&
  cmake -S "$root/vvenc" -B "$root/vvenc/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF &&
  cmake --build "$root/vvenc/build" --target vvencapp -j2 &&
  cmake -S "$root/vvdec" -B "$root/vvdec/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF &&
  cmake --build "$root/vvdec/build" --target vvdecapp -j2 &&
  cp "$(find "$root/vvenc" -type f -name vvencapp -print -quit)" "$root/bin/" &&
  cp "$(find "$root/vvdec" -type f -name vvdecapp -print -quit)" "$root/bin/"
}
check_codec() {
  local name="$1" fn="$2"
  echo "[experimental] installing $name"
  if "$fn" && python /app/experimental/smoke.py "$name"; then
    echo "[experimental] $name ready"
  else
    printf '{"ready":false,"reason":"Installation or roundtrip smoke failed; see Docker build log"}\n' > "$root/$name.json"
    echo "[experimental] $name unavailable"
  fi
}
check_codec PULSE install_pulse
# Build the paper's CPU deployment only when the build host exposes its required ISA.
# A failed native build never replaces the validated portable backend.
if python -c 'import json; assert json.load(open("/opt/pbc-experimental/PULSE.json"))["ready"]; import experimental_codecs as c; assert c.cpu_info()["pulse_optimized_supported"]'; then
  (
    cd "$root/GenCodec/PULSE" &&
    "$root/pulse-env/bin/python" -m pip install --no-cache-dir -r requirements-deploy.txt pybind11 &&
    sed -i 's/-march=native/-march=x86-64-v4", "-mavx512bf16", "-mavx512vnni/' deployment/cpu_amd_epyc_9v84_single_thread/cpp/setup.py &&
    "$root/pulse-env/bin/python" -m deployment.cpu_amd_epyc_9v84_single_thread.build_extension --size base --jobs 1 &&
    cd /app && python experimental/smoke.py PULSE optimized
  ) || printf '{"ready":false,"reason":"Optimized PULSE build or smoke failed; portable backend retained"}\n' > "$root/PULSE_OPT.json"
else
  printf '{"ready":false,"reason":"Required AVX-512 BF16/VNNI flags unavailable at build time or portable smoke failed"}\n' > "$root/PULSE_OPT.json"
fi
check_codec JPEG_AI install_jpegai
check_codec VVC install_vvc
rm -rf "$UV_CACHE_DIR" "$root/vvenc/build" "$root/vvdec/build"
