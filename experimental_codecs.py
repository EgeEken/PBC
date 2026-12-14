"""Experimental codecs: isolated, one-core processes; actual serialized streams."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time

from PIL import Image
from experimental_matching import JPEG_AI_MATCH_RANGE

ROOT = Path(os.environ.get("PBC_EXPERIMENTAL_ROOT", "/opt/pbc-experimental"))
HERE = Path(__file__).resolve().parent
VARIANTS = {
    "PULSE": tuple((f"qp{q}", q) for q in range(8)),
    "JPEG_AI": tuple((f"r{q}", q) for q in (12, 25, 50, 75, 100)),
    "VVC": tuple((f"qp{q}", q) for q in (63, 58, 52, 46, 40, 34, 28, 22)),
}
MAX_PIXELS = 13_000_000
TIMEOUT = 180
PROFILE = {
    "PULSE": "Base MSE model; portable PyTorch CPU runtime; warmed native encode/decode timers, model loading excluded",
    "JPEG_AI": "Reference codec high profile (HOP/tools-on); rates in hundredths of bpp; actual stream operation timers, model loading excluded",
    "VVC": "VVenC fast, intra-only, QPA off, YUV420, VVdeC; CLI wall time including startup and file IO, excluding RGB/YUV conversion",
}
REVISIONS = {
    "PULSE": "cdb5a73508b6206676aca800fe7f5b3ffc24b218",
    "JPEG_AI": "10c5c503172445f7853cf29d67398d71262a9d7d",
    "VVC": "vvenc:02244dad67260010348e59a34a68e82dbdeeeb2e;vvdec:ee4f53990b326b770aa9b372837efec78f9e4db6",
}


PULSE_REQUIRED_FLAGS = {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd", "avx512_bf16", "avx512_vnni"}
PULSE_OPT_PROFILE = "Base MSE model; OpenVINO BF16 sender, native AVX-512 receiver, single-core; warmed stream timings exclude model loading, graph export/compilation and file IO"


def cpu_info():
    try:
        sections = Path("/proc/cpuinfo").read_text().split("\n\n")
        flags = [set(line.split(":", 1)[1].split()) for section in sections
                 for line in section.splitlines() if line.startswith("flags") and ":" in line]
        models = [line.split(":", 1)[1].strip() for section in sections
                  for line in section.splitlines() if line.startswith("model name") and ":" in line]
        return {"model": models[0] if models else None,
                "pulse_optimized_supported": bool(flags) and all(PULSE_REQUIRED_FLAGS <= f for f in flags)}
    except OSError:
        return {"model": None, "pulse_optimized_supported": False}


def pulse_backend():
    try:
        record = json.loads((ROOT / "PULSE_OPT.json").read_text())
        if record.get("ready") and cpu_info()["pulse_optimized_supported"]:
            return "optimized"
    except (OSError, ValueError):
        pass
    return "portable"


def profile(codec):
    return PULSE_OPT_PROFILE if codec == "PULSE" and pulse_backend() == "optimized" else PROFILE[codec]


def availability():
    result = {}
    for codec in VARIANTS:
        try:
            result[codec] = json.loads((ROOT / (codec + ".json")).read_text())
        except (OSError, ValueError):
            result[codec] = {"ready": False, "reason": "Not installed"}
    try:
        optimized = json.loads((ROOT / "PULSE_OPT.json").read_text())
    except (OSError, ValueError):
        optimized = {"ready": False, "reason": "Optimized backend not built"}
    result["PULSE"]["backend"] = pulse_backend()
    result["PULSE"]["profile"] = profile("PULSE")
    result["PULSE"]["optimized_probe"] = optimized
    if result["PULSE"]["backend"] == "optimized":
        result["PULSE"]["active_smoke"] = optimized
        if "registry_ready" in optimized:
            result["PULSE"]["registry_ready"] = optimized["registry_ready"]
            result["PULSE"]["registry_smoke"] = optimized.get("registry_smoke")
            result["PULSE"]["registry_error"] = optimized.get("registry_error")
    return result


def variant_q(codec, variant):
    for name, q in VARIANTS.get(codec, ()):
        if name == variant:
            return q
    raise ValueError("Invalid experimental configuration")


def _run(args, cwd=None, stage="Experimental codec"):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    if hasattr(os, "sched_getaffinity"):
        args = ["taskset", "-c", str(min(os.sched_getaffinity(0))), *args]
    start = time.perf_counter()
    # Group processes so a timeout cannot leave a compiler/codec child running.
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen([str(x) for x in args], cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise RuntimeError(f"{stage} timed out after {TIMEOUT}s") from exc
        elapsed = time.perf_counter() - start
        if code:
            log.seek(max(0, log.tell()-4000))
            tail = log.read().decode(errors="replace").strip()
            print(f"[experimental] {stage} exit={code}: {tail}", flush=True)
            lines = [line.strip() for line in tail.splitlines() if line.strip()]
            detail = " | ".join(lines[-3:])[-600:] if lines else "No subprocess output"
            # Do not expose server filesystem locations in the public response.
            import re
            detail = re.sub(r"/(?:tmp|opt|app)/[^\s'\"]+", "[path]", detail)
            raise RuntimeError(f"{stage} failed (exit {code}): {detail}")
    return elapsed


def _pulse(source, bit, rec, q, work, backend, mode="roundtrip"):
    timing = work / "pulse.json"
    _run([ROOT/"pulse-env/bin/python", HERE/"experimental/pulse_worker.py",
          ROOT/"GenCodec/PULSE/checkpoints/pulse-mse", source, bit, rec, str(q), timing, backend, mode],
         cwd=ROOT/"GenCodec/PULSE", stage=f"PULSE {mode} qp{q}")
    times = json.loads(timing.read_text())
    if mode == "encode":
        return bit.read_bytes(), times["encode_seconds"]
    if mode == "decode":
        return times["decode_seconds"]
    return bit.read_bytes(), times["encode_seconds"], times["decode_seconds"]


def _jpegai_bit(work, q):
    bitdir = work/"bit"
    bitdir.mkdir(exist_ok=True)
    return bitdir/f"JPEG_AI_00001_TE_{q:03d}.bits"


def _jpegai_encode(source, bit, q, work, *, match=False):
    base = ROOT/"jpeg-ai"
    timing = work/"encode.json"
    rate_args = ["--set_target_bpp" if match else "-target_bpps", str(q)]
    _run([base/".venv/bin/python", HERE/"experimental/jpegai_worker.py",
          "match_encode" if match else "encode", timing, source, bit,
          *rate_args, "--cfg", "cfg/tools_on.json", "cfg/profiles/high.json",
          "--models_dir_name", "models", "--rec_bitdepth", "8"], cwd=base,
         stage="JPEG AI encode r"+str(q))
    return bit.read_bytes(), json.loads(timing.read_text())


def _jpegai_decode(bit, rec, q, work):
    base = ROOT/"jpeg-ai"
    timing = work/"decode.json"
    _run([base/".venv/bin/python", HERE/"experimental/jpegai_worker.py",
          "decode", timing, bit, rec, "--device", "cpu",
          "--models_dir_name", "models", "--rec_bitdepth", "8"], cwd=base,
         stage="JPEG AI decode r"+str(q))
    return json.loads(timing.read_text())


def _jpegai(source, rec, q, work):
    bit = _jpegai_bit(work, q)
    data, enc = _jpegai_encode(source, bit, q, work)
    return data, enc, _jpegai_decode(bit, rec, q, work)


def _vvc_encode(img, source, bit, q, work):
    import numpy as np
    w, h = img.size
    pw, ph = max(64, (w+7)//8*8), max(64, (h+7)//8*8)
    if (pw, ph) != (w, h):
        Image.fromarray(np.pad(np.asarray(img), ((0, ph-h), (0, pw-w), (0, 0)), mode="edge")).save(source, compress_level=1)
    raw = work/"source.yuv"
    ff = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-filter_threads", "1"]
    _run([*ff, "-i", source, "-vf", "scale=out_color_matrix=bt601:out_range=tv,format=yuv420p",
          "-frames:v", "1", "-threads", "1", "-f", "rawvideo", raw])
    enc = _run([ROOT/"bin/vvencapp", "-i", raw, "-o", bit, "--size", f"{pw}x{ph}",
                "--format", "yuv420", "--fps", "30", "--frames", "1", "--preset", "fast",
                "--qp", str(q), "--threads", "1", "--mtprofile", "0", "--qpa", "0",
                "--intraperiod", "1", "--refreshtype", "idr", "--additional", "MCTF=0:BIM=0"])
    # Count the original dimensions in an eight-byte still-image wrapper.
    return struct.pack(">II", w, h) + bit.read_bytes(), enc


def _vvc_decode(data, bit, rec, work):
    dw, dh = struct.unpack(">II", data[:8])
    bit.write_bytes(data[8:])
    decoded = work/"decoded.y4m"
    ff = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-filter_threads", "1"]
    dec = _run([ROOT/"bin/vvdecapp", "-b", bit, "-o", decoded, "--threads", "1", "--y4m"])
    _run([*ff, "-i", decoded, "-vf", "scale=in_color_matrix=bt601:in_range=tv:out_range=pc,format=rgb24",
          "-frames:v", "1", "-threads", "1", rec])
    with Image.open(rec) as image:
        if image.width < dw or image.height < dh:
            raise ValueError("VVC reconstruction is smaller than the source")
        crop = image.convert("RGB").crop((0, 0, dw, dh))
    crop.save(rec, compress_level=1)
    return dec


def _vvc(img, source, bit, rec, q, work):
    data, enc = _vvc_encode(img, source, bit, q, work)
    return data, enc, _vvc_decode(data, bit, rec, work)


def _validate_image(img, codec, require_ready=True):
    if codec not in VARIANTS:
        raise ValueError("Invalid experimental codec")
    if require_ready and not availability()[codec]["ready"]:
        raise RuntimeError(codec + " is not available in this deployment")
    img = img.convert("RGB")
    if img.width * img.height > MAX_PIXELS:
        raise ValueError("Experimental codecs currently support up to 13 MP")
    if codec == "JPEG_AI" and min(img.size) < 161:
        raise ValueError("JPEG AI requires both dimensions to be at least 161 pixels")
    return img


def roundtrip(img, codec, q, *, require_ready=True, pulse_mode=None):
    if codec not in VARIANTS or q not in dict(VARIANTS[codec]).values():
        raise ValueError("Invalid experimental codec/configuration")
    img = _validate_image(img, codec, require_ready)
    with tempfile.TemporaryDirectory(prefix="pbc-codec-") as directory:
        work = Path(directory)
        source, rec = work/"00001_TE.png", work/"decoded.png"
        bit = work/("image.pulse" if codec == "PULSE" else "image.266")
        img.save(source, compress_level=1)
        if codec == "PULSE":
            data, enc, dec = _pulse(source, bit, rec, q, work, pulse_mode or pulse_backend())
        elif codec == "JPEG_AI":
            data, enc, dec = _jpegai(source, rec, q, work)
        else:
            data, enc, dec = _vvc(img, source, bit, rec, q, work)
        with Image.open(rec) as decoded:
            reconstruction = decoded.convert("RGB")
            reconstruction.load()
        if not data or reconstruction.size != img.size or not (0 < enc < TIMEOUT and 0 < dec < TIMEOUT):
            raise ValueError("Invalid experimental codec roundtrip")
        return data, reconstruction, enc, dec


def encode_candidate(img, codec, q, *, pulse_mode=None, require_ready=True):
    img = _validate_image(img, codec, require_ready)
    bounds = {"PULSE": (0, 7), "VVC": (0, 63), "JPEG_AI": JPEG_AI_MATCH_RANGE}
    lo, hi = bounds[codec]
    if not isinstance(q, int) or not lo <= q <= hi:
        raise ValueError("Invalid registry rate configuration")
    with tempfile.TemporaryDirectory(prefix="pbc-match-enc-") as directory:
        work = Path(directory)
        source, rec = work/"00001_TE.png", work/"unused.png"
        img.save(source, compress_level=1)
        if codec == "PULSE":
            data, enc = _pulse(source, work/"image.pulse", rec, q, work,
                               pulse_mode or pulse_backend(), mode="encode")
        elif codec == "JPEG_AI":
            data, enc = _jpegai_encode(source, _jpegai_bit(work, q), q, work, match=True)
        else:
            data, enc = _vvc_encode(img, source, work/"image.266", q, work)
        if not data or not 0 < enc < TIMEOUT:
            raise ValueError("Invalid experimental encode")
        return data, enc


def decode_candidate(data, codec, q, size, *, pulse_mode=None):
    with tempfile.TemporaryDirectory(prefix="pbc-match-dec-") as directory:
        work = Path(directory)
        rec = work/"decoded.png"
        if codec == "PULSE":
            bit = work/"image.pulse"
            bit.write_bytes(data)
            dec = _pulse(work/"unused.png", bit, rec, q, work,
                         pulse_mode or pulse_backend(), mode="decode")
        elif codec == "JPEG_AI":
            bit = _jpegai_bit(work, q)
            bit.write_bytes(data)
            dec = _jpegai_decode(bit, rec, q, work)
        elif codec == "VVC":
            dec = _vvc_decode(data, work/"image.266", rec, work)
        else:
            raise ValueError("Invalid experimental codec")
        with Image.open(rec) as decoded:
            reconstruction = decoded.convert("RGB")
            reconstruction.load()
        if reconstruction.size != size or not 0 < dec < TIMEOUT:
            raise ValueError("Invalid experimental decode")
        return reconstruction, dec
