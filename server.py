import asyncio
import hashlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
import io
import json
import math
import os
import time
import tempfile
import urllib.request
import threading
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, Response, FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from PIL import Image, ImageOps, ImageDraw
import numpy as np
from PBC3 import PBC3, PBC3Config, preload_numba
from PBC3_animation import animate_pbc3
from pbc3_types import BitReader
import pbc3_ops as ops
import pbc3_benchmark
import experimental_codecs
from experimental_matching import match_rate
import pbc3_decoder
from pbc4_experimental import registry as pbc4_research

_HERE = os.path.dirname(os.path.abspath(__file__))
MAX_UPLOAD = 64 * 1024 * 1024


async def read_upload(upload):
    if upload is None:
        raise HTTPException(400, "Missing file")
    if upload.size is not None and upload.size > MAX_UPLOAD:
        raise HTTPException(413, "File exceeds 64 MiB")
    data = await upload.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File exceeds 64 MiB")
    return data


BENCHMARK_LOCK = pbc3_benchmark.JOB_LOCK

import importlib.util
from PIL import features, __version__ as PIL_VERSION
print(f"[startup] Pillow {PIL_VERSION} · native AVIF={features.check('avif')} · "
      f"plugin_installed={importlib.util.find_spec('pillow_avif') is not None}", flush=True)

app = FastAPI(title="PBC Compression Demo")

def read_image(raw):
    if len(raw) > MAX_UPLOAD:
        raise ValueError("Image exceeds 64 MiB")
    with Image.open(io.BytesIO(raw)) as source:
        if source.width * source.height > PBC3.MAX_PIXELS:
            raise ValueError("Image exceeds 32 megapixels")
        src = ImageOps.exif_transpose(source)
        return src.convert("RGBA" if PBC3._has_alpha(src) else "RGB")


def rgb_mse(orig, rec):
    return pbc3_benchmark._mse(np.asarray(orig.convert("RGB")), np.asarray(rec.convert("RGB")))


def psnr(mse):
    return pbc3_benchmark._psnr(mse)


def _f(v, d):
    try:
        return float(v) if v not in (None, "") else d
    except ValueError:
        return d


def _i(v, d):
    return int(_f(v, d))


def _truthy(v):
    return str(v).lower() == "true"

PBC3_PRESETS = {
    "compression": PBC3Config.compression,
    "balanced": PBC3Config.balanced,
    "quality": PBC3Config.quality,
    "high_quality": PBC3Config.high_quality,
}
LEARNED_Q_DEFAULTS = {"compression": 0.4, "balanced": 0.6, "quality": 0.8, "high_quality": 0.95}

# Every PBC3Config field the UI can submit, with the caster used to parse its form value.
PBC3_FIELDS = {
    "patch_count": int, "search_depth": int, "proposal_depth": int, "exact_depth": int,
    "min_patch_size": int, "max_patch_size": int, "min_cell_size": int, "max_cell_size": int,
    "cell_sizes_per_candidate": int, "top_k": int,
    "search_q_start": float, "search_q_end": float, "q_init": float, "q_start": float, "q_end": float,
    "color_space": str, "channel_cycle": str,
    "auto_downsample_init": _truthy, "init_search_depth": int, "downsample_init_cell_size": int,
    "downsample_palette_bitcount": int, "downsample_rate": float, "auto_downsample_max_pixels": int,
    "warmup_ratio": float, "warm_downsample_max_pixels": int,
    "patch_palette_bitcount": int, "quality_target_mae": float, "mask_size": int,
    "anchor_block_size": int,
    "positive_bias": _truthy, "use_lzma": _truthy, "random_seed": int,
    "learned_filler_enabled": _truthy, "learned_filler_q": float,
    "learned_filler_top_k": int, "learned_filler_candidates": int,
}

CODEC_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pbc")
CODEC_SLOTS = threading.BoundedSemaphore(4)


def _locked_work(work, cancelled, submitted, *args):
    with pbc3_benchmark.MEASURE_LOCK:
        if cancelled.is_set():
            return Response(status_code=499)
        queued = time.perf_counter() - submitted
        result = work(cancelled, *args)
        if isinstance(result, Response):
            result.headers["X-Codec-Queue-Seconds"] = f"{queued:.6f}"
        return result


async def run_codec(request, work, *args):
    with pbc3_benchmark.PENDING_LOCK:
        pbc3_benchmark.INTERACTIVE_PENDING += 1
    try:
        return await _run_codec(request, work, *args)
    finally:
        with pbc3_benchmark.PENDING_LOCK:
            pbc3_benchmark.INTERACTIVE_PENDING -= 1


async def _run_codec(request, work, *args):
    submitted = time.perf_counter()
    while not CODEC_SLOTS.acquire(blocking=False):
        if await request.is_disconnected():
            return Response(status_code=499)
        await asyncio.sleep(.15)
    cancelled = threading.Event()
    try:
        job = CODEC_WORKER.submit(_locked_work, work, cancelled, submitted, *args)
    except BaseException:
        CODEC_SLOTS.release()
        raise
    job.add_done_callback(lambda _: CODEC_SLOTS.release())
    future = asyncio.wrap_future(job)
    try:
        while not future.done():
            await asyncio.wait({future}, timeout=0.2)
            if not future.done() and await request.is_disconnected():
                return Response(status_code=499)
        return future.result()
    finally:
        if not future.done():
            cancelled.set()
            future.cancel()
            job.cancel()


def image_result(metadata, image, pbc_data, delivery, mark=None):
    if delivery == "preview":
        preview = image.copy()
        preview.thumbnail((640, 640), Image.Resampling.LANCZOS)
    else:
        preview = image

    buf = io.BytesIO()
    preview.save(buf, format="PNG", compress_level=1)
    png = buf.getvalue()
    if mark:
        mark("png_reconstructed")
    if delivery == "png":
        return Response(png, media_type="image/png")
    metadata["preview_is_full_size"] = preview.size == image.size
    boundary = uuid4().hex
    parts = []
    for name, filename, media, data in (
        ("metadata", None, "application/json", json.dumps(metadata).encode()),
        ("preview", "preview.png", "image/png", png),
        ("pbc", "image.pbc", "application/octet-stream", pbc_data),
    ):
        disposition = f'form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        parts.extend([
            f"--{boundary}\r\nContent-Disposition: {disposition}\r\nContent-Type: {media}\r\n\r\n".encode(),
            data, b"\r\n",
        ])
    parts.append(f"--{boundary}--\r\n".encode())
    return Response(b"".join(parts), media_type=f"multipart/form-data; boundary={boundary}")


@app.post("/api/compress")
async def compress(request: Request):
    async with request.form() as form:
        upload = form.get("image")
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"error": "No image provided"}, status_code=400)
        raw_bytes = await read_upload(upload)
        return await run_codec(request, _compress, dict(form), raw_bytes, time.perf_counter())


def _compress(cancelled, form, raw_bytes, queued_at):
    t = time.perf_counter()
    stages = {"queue": round(t - queued_at, 3)}

    def mark(name):
        nonlocal t
        stages[name] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()

    try:
        img = read_image(raw_bytes)
    except Exception as exc:
        return JSONResponse({"error": f"Could not read image: {exc}"}, status_code=400)
    w, h = img.size
    mark("read_decode")

    mode = form.get("mode", "Auto")
    mode = mode if mode in {"Auto", "Semi", "Manual"} else "Manual"
    if mode == "Auto":
        preset = form.get("auto_config", "quality")
        if preset not in PBC3_PRESETS:
            raise HTTPException(400, "Unknown preset")
        config = PBC3_PRESETS[preset]()
        kwargs = {"auto_config": preset}
    else:
        preset = None
        kwargs = {}
        for k, caster in PBC3_FIELDS.items():
            v = form.get(k)
            if v in (None, ""):
                continue
            try:
                kwargs[k] = caster(v)
            except (ValueError, TypeError):
                pass
        config = PBC3Config(**kwargs)

    le = form.get("learned_filler_enabled")
    if le is not None:
        config.learned_filler_enabled = _truthy(le)
    if config.learned_filler_enabled:
        config.learned_filler_candidates = 1
        config.learned_filler_top_k = 1
        lq = form.get("learned_filler_q")
        if lq not in (None, ""):
            try:
                config.learned_filler_q = float(lq)
            except ValueError:
                pass
        elif preset:
            config.learned_filler_q = LEARNED_Q_DEFAULTS.get(preset, 0.7)
        if not os.path.isabs(config.learned_filler_model_path):
            config.learned_filler_model_path = os.path.join(_HERE, "patch_policy.npz")
    mark("build_config")
    if getattr(config, "learned_filler_enabled", False) and not os.path.isabs(config.learned_filler_model_path):
        config.learned_filler_model_path = os.path.join(_HERE, config.learned_filler_model_path)

    try:
        config.compute_final_mse = False
        config.debug_mode = config.debug_print = False
        if not 0 <= config.patch_count <= 500 or not 1 <= config.auto_downsample_max_pixels <= 4_000_000 or config.warm_downsample_max_pixels > 8_000_000:
            raise ValueError("Unsupported public compression configuration")
        if config.downsample_rate != -1 and not 1 <= config.downsample_rate <= 16:
            raise ValueError("Unsupported downsample rate")
        bounds = {"search_depth": (0, 2000), "proposal_depth": (0, 500), "exact_depth": (0, 200),
                  "top_k": (1, 200), "min_patch_size": (1, 1024), "max_patch_size": (1, 2000),
                  "min_cell_size": (1, 64), "max_cell_size": (1, 256), "cell_sizes_per_candidate": (1, 16),
                  "anchor_block_size": (1, 64), "init_search_depth": (0, 50), "downsample_init_cell_size": (1, 64),
                  "learned_filler_q": (0, 1), "search_q_start": (0, 1), "search_q_end": (0, 1),
                  "q_init": (0, 1), "q_start": (0, 1), "q_end": (0, 1), "quality_target_mae": (0, 50)}
        if any(not lo <= getattr(config, key) <= hi for key, (lo, hi) in bounds.items()):
            raise ValueError("Compression parameters outside the supported range")
        cpu_start = time.thread_time()
        wall_start = time.perf_counter()
        result = PBC3.compress(img, config=config)
        encode_cpu_seconds = time.thread_time() - cpu_start
        encode_wall_seconds = time.perf_counter() - wall_start
        if cancelled.is_set():
            return Response(status_code=499)
    except Exception as exc:
        return JSONResponse({"error": f"Compression failed: {exc}"}, status_code=400)
    reconstructed = result.image                      # keep alpha if present
    mark("compress")

    mse = rgb_mse(img, reconstructed)
    mark("mse")

    original_raw = w * h * len(img.getbands())
    compressed = len(result.data)
    response = image_result({
        "width": w,
        "height": h,
        "original_raw_kb": round(original_raw / 1024, 2),
        "original_file_kb": round(len(raw_bytes) / 1024, 2),
        "compressed_kb": round(compressed / 1024, 2),
        "compression_rate": round(original_raw / compressed, 2) if compressed else 0,
        "compression_percent": round(compressed / original_raw * 100, 2) if original_raw else 0,
        "mse": mse,
        "psnr": psnr(mse),
        "compressed_bytes": compressed,
        "bpp": compressed * 8 / (w * h),
        "encode_seconds": result.encode_seconds,
        "time_seconds": result.encode_seconds,
        "stage_timings": stages,
        "encode_cpu_seconds": encode_cpu_seconds,
        "encode_wall_seconds": encode_wall_seconds,
        "params": {"mode": mode, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in kwargs.items()}},
    }, reconstructed, result.data, form.get("delivery"), mark)
    print(f"[compress] encode={result.encode_seconds:.3f}s cpu={encode_cpu_seconds:.3f}s wall={encode_wall_seconds:.3f}s stages={stages}", flush=True)
    return response


@lru_cache(maxsize=4)
def demo_frames(sample):
    with Image.open(Path(_HERE) / "static" / "samples" / f"{sample}.jpg") as source:
        original = ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"), (384, 384), Image.Resampling.LANCZOS)
    return render_demo_frames(original)


def render_demo_frames(original, should_stop=None):
    if should_stop and should_stop():
        raise HTTPException(503, "Demo yielded to interactive work")
    cfg = PBC3Config.quality(learned_filler_model_path=str(Path(_HERE) / "patch_policy.npz"), compute_final_mse=False)
    result = PBC3.compress(original, cfg)
    version, body = PBC3._open_body(result.data)
    br = BitReader(body)
    down, ow, oh, w, h, color, channels, channel_bits, bias, alpha, count, bases, warm, ww, wh, split = PBC3._read_header(br)
    canvas = np.zeros((h, w, channels), dtype=np.int32)
    for c, base in enumerate(bases):
        canvas[:, :, c] = base
    frames = [PBC3._canvas_to_image(canvas, color, alpha).resize(original.size)]
    for i in range(count):
        if should_stop and should_stop():
            raise HTTPException(503, "Demo yielded to interactive work")
        if warm and i == split:
            canvas = PBC3._resize_canvas(canvas, ww, wh)
        c, x, y, pw, ph, cell, values, _ = PBC3._read_patch(br, channel_bits, bias, version)
        ops.apply_grid(canvas[:, :, c], x, y, pw, ph, cell, values)
        frame = PBC3._canvas_to_image(canvas, color, alpha)
        frame = frame.resize(original.size, Image.Resampling.BICUBIC) if frame.size != original.size else frame
        frame = frame.convert("RGB")
        sx, sy = frame.width / canvas.shape[1], frame.height / canvas.shape[0]
        if i >= channels:
            ImageDraw.Draw(frame, "RGBA").rectangle((int(x*sx), int(y*sy), max(int(x*sx), min(frame.width-1, int((x+pw)*sx)-1)), max(int(y*sy), min(frame.height-1, int((y+ph)*sy)-1))), outline=(255, 59, 65, 105), width=1)
        frames.append(frame)
    frames[-1] = PBC3.decompress(result.data).image
    # WebP durations are milliseconds; final frame is held for one second.
    durations = [round((i+1)*4000/count)-round(i*4000/count) for i in range(count)] + [1000] if count else [5000]
    out, still, src = io.BytesIO(), io.BytesIO(), io.BytesIO()
    if should_stop and should_stop():
        raise HTTPException(503, "Demo yielded to interactive work")
    frames[0].save(out, format="WEBP", save_all=True, append_images=frames[1:], duration=durations, loop=1, lossless=True, method=0)
    frames[-1].save(still, format="WEBP", lossless=True, method=0)
    original.save(src, format="WEBP", lossless=True, method=0)
    return out.getvalue(), still.getvalue(), src.getvalue()


def build_demo_assets():
    directory = Path(_HERE) / "static" / "demo"
    directory.mkdir(exist_ok=True)
    for sample in (1, 2, 3, 4):
        for kind, data in zip(("animation", "final", "source"), demo_frames(sample)):
            (directory / f"{sample}-{kind}.webp").write_bytes(data)


_RANDOM_DEMO_SLOT = threading.BoundedSemaphore(1)
_RANDOM_TOPICS = ("nature", "city", "animals", "food", "architecture", "landscape", "technology", "sports", "flowers", "beach", "mountains", "street", "cats")


@app.get("/api/random_demo/{seed}")
async def random_demo(seed: int, request: Request):
    if not 0 <= seed <= 2**31 - 1:
        raise HTTPException(400, "Invalid seed")
    cancelled = threading.Event()
    job = asyncio.create_task(asyncio.to_thread(_random_demo, seed, cancelled))
    try:
        while not job.done():
            await asyncio.wait({job}, timeout=.2)
            if not job.done() and await request.is_disconnected():
                cancelled.set()
        return job.result()
    finally:
        cancelled.set()


def _random_demo(seed, cancelled=None):
    if not _RANDOM_DEMO_SLOT.acquire(blocking=False):
        raise HTTPException(503, "Random preview busy")
    try:
        def should_stop():
            return (cancelled is not None and cancelled.is_set()) or BENCHMARK_LOCK.locked() or bool(pbc3_benchmark.INTERACTIVE_PENDING)

        if should_stop() or pbc3_benchmark.MEASURE_LOCK.locked():
            raise HTTPException(503, "Codec busy")
        urls = (
            f"https://loremflickr.com/384/384/{_RANDOM_TOPICS[seed % len(_RANDOM_TOPICS)]}?lock={seed}",
            f"https://picsum.photos/seed/{seed}/384/384",
        )
        original = None
        for url in urls:
            if should_stop():
                raise HTTPException(503, "Demo yielded to interactive work")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=3) as response:
                    raw = response.read(2*1024*1024+1)
                if len(raw) > 2*1024*1024:
                    continue
                with Image.open(io.BytesIO(raw)) as source:
                    if source.width * source.height > 4_000_000:
                        continue
                    original = ImageOps.fit(ImageOps.exif_transpose(source).convert("RGB"), (384, 384), Image.Resampling.LANCZOS)
                break
            except Exception as exc:
                print(f"[random demo] provider failed: {type(exc).__name__}: {exc}", flush=True)
                continue
        if original is None:
            raise HTTPException(502, "Photo providers unavailable")
        if should_stop() or not pbc3_benchmark.MEASURE_LOCK.acquire(blocking=False):
            raise HTTPException(503, "Codec busy")
        try:
            start = time.perf_counter()
            assets = render_demo_frames(original, should_stop)
            print(f"[random demo] rendered in {time.perf_counter()-start:.3f}s", flush=True)
        finally:
            pbc3_benchmark.MEASURE_LOCK.release()
        boundary = uuid4().hex
        chunks = []
        for kind, asset in zip(("animation", "final", "source"), assets):
            chunks.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="{kind}"; filename="{kind}.webp"\r\nContent-Type: image/webp\r\n\r\n'.encode(), asset, b"\r\n"])
        chunks.append(f"--{boundary}--\r\n".encode())
        return Response(b"".join(chunks), media_type=f"multipart/form-data; boundary={boundary}", headers={"Cache-Control": "no-store"})
    finally:
        _RANDOM_DEMO_SLOT.release()


@app.get("/api/demo/{sample}/{kind}")
async def landing_demo(request: Request, sample: int, kind: str):
    if sample not in (1, 2, 3, 4) or kind not in ("animation", "final", "source"):
        raise HTTPException(404)
    asset = Path(_HERE) / "static" / "demo" / f"{sample}-{kind}.webp"
    if asset.is_file():
        return FileResponse(asset, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})
    return await run_codec(request, _landing_demo, sample, kind)


def _landing_demo(cancelled, sample, kind):
    data = demo_frames(sample)[("animation", "final", "source").index(kind)]
    return Response(data, media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/decode")
async def decode(request: Request, file: UploadFile = File(...), delivery: str = Form("")):
    return await run_codec(request, _decode, await read_upload(file), delivery)


def _decode(_cancelled, raw, delivery):

    try:
        dec_res = PBC3.decompress(bytes(raw))
        img = dec_res.image                            # keep alpha
        elapsed = dec_res.encode_seconds
    except Exception as exc:
        return JSONResponse({"error": f"Decode failed: {exc}"}, status_code=400)

    w, h = img.size
    original_raw = w * h * len(img.getbands())
    compressed = len(raw)

    return image_result({
        "width": w,
        "height": h,
        "original_raw_kb": round(original_raw / 1024, 2),
        "compressed_kb": round(compressed / 1024, 2),
        "compression_rate": round(original_raw / compressed, 2) if compressed else 0,
        "compression_percent": round(compressed / original_raw * 100, 2) if original_raw else 0,
        "time_seconds": elapsed,
        "decode_seconds": elapsed,
        "compressed_bytes": compressed,
        "bpp": compressed * 8 / (w * h),
        "decoded": True,
    }, img, raw, delivery)


# ====================================================================================================
#  CODEC MATCHING  -  encode an image to (as close as possible to) a target bpp in very few tries.
# ====================================================================================================

# Rough quality→bpp guidelines (per the project's reference images). Used only to seed the search
# with a sensible starting quality, so matching a target bpp takes 1-3 encodes instead of a full sweep.
BPP_GUIDE = {
    "JPEG": [(1, 0.17), (5, 0.21), (10, 0.29), (20, 0.44), (40, 0.65), (60, 0.85), (80, 1.26), (95, 2.77)],
    "AVIF": [(0, 0.01), (2, 0.02), (5, 0.04), (10, 0.06), (20, 0.12), (40, 0.30), (60, 0.68), (80, 1.16), (95, 2.69)],
    "WEBP": [(0, 0.06), (5, 0.13), (10, 0.17), (20, 0.25), (40, 0.40), (60, 0.55), (80, 0.85), (95, 1.80)],
    "JPEG2000": [(0, 0.03), (5, 0.05), (10, 0.08), (20, 0.14), (40, 0.30), (60, 0.65), (80, 1.20), (95, 2.50)],
    "JXL":  [(0, 0.02), (2, 0.03), (5, 0.05), (10, 0.08), (20, 0.15), (40, 0.34), (60, 0.70), (80, 1.20), (95, 2.60)],
}
# Quality samples for the tradeoff baselines (AVIF goes down to 0, JPEG stops at 1).
JPEG_QUALITIES = (1, 2, 3, 5, 8, 10, 20, 40, 60, 80, 95)
AVIF_QUALITIES = (0, 1, 2, 3, 5, 8, 10, 20, 40, 60, 80, 95)
WEBP_QUALITIES = (0, 1, 2, 3, 5, 8, 10, 20, 40, 60, 80, 95)
JP2_QUALITIES = (0, 1, 2, 3, 5, 8, 10, 20, 40, 60, 80, 95)
JXL_QUALITIES = (0, 1, 2, 3, 5, 8, 10, 20, 40, 60, 80, 95)

def _q_bounds(fmt):
    return (1, 95) if fmt == "JPEG" else (0, 95)


def _jp2_rate(q):
    q = max(0.0, min(95.0, float(q))) / 95.0
    return 200.0 ** (1.0 - q)


def _encode_codec_bytes(img, fmt, q):
    return pbc3_benchmark._encode_codec_bytes(img, fmt, q)


def _guess_quality(fmt, target_bpp):
    """Inverse-interpolate the guideline table to pick a starting quality for `target_bpp`."""
    g = BPP_GUIDE[fmt]
    qs = [q for q, _ in g]
    bs = [b for _, b in g]
    if target_bpp <= bs[0]:
        return qs[0]
    if target_bpp >= bs[-1]:
        return qs[-1]
    for i in range(1, len(g)):
        if target_bpp <= bs[i]:
            f = (target_bpp - bs[i - 1]) / (bs[i] - bs[i - 1])
            return int(round(qs[i - 1] + f * (qs[i] - qs[i - 1])))
    return qs[-1]


def _match_codec_gen(img, fmt, target_bpp, pixels, max_iters=12):
    """Yield {'q','bpp'} per new encode, then {'best': {...}} — the quality whose bpp is
    closest to target_bpp (bits/pixel). bpp rises ~monotonically with quality, so probe the
    floor, gallop upward (1,2,4,…) to bracket the target with proportional steps (no jump to
    the max), then interpolation-search inside the bracket. Ties prefer the lower quality."""
    qmin, qmax = _q_bounds(fmt)
    tried = {}
    best = {"ref": None}

    def better(r):
        b = best["ref"]
        if b is None:
            return True
        da, db = abs(r["bpp"] - target_bpp), abs(b["bpp"] - target_bpp)
        return da < db or (da == db and r["q"] < b["q"])

    def enc(q):
        q = int(max(qmin, min(qmax, round(q))))
        if q in tried:
            return tried[q], False
        try:
            t = time.perf_counter()
            data = _encode_codec_bytes(img, fmt, q)
            encode_seconds = time.perf_counter() - t
        except Exception:
            tried[q] = None
            return None, False
        r = {"q": q, "bpp": len(data) * 8 / pixels, "data": data, "encode_seconds": encode_seconds}
        tried[q] = r
        if better(r):
            best["ref"] = r
        return r, True

    lo, _ = enc(qmin)
    if lo:
        yield {"q": lo["q"], "bpp": lo["bpp"]}
    if lo is None or lo["bpp"] >= target_bpp:
        yield {"best": best["ref"]}            # nothing smaller than the floor exists
        return

    hi = None
    step = max(1, _guess_quality(fmt, target_bpp) - lo["q"])
    while lo["q"] < qmax:                       # gallop up to bracket the target
        r, isnew = enc(min(qmax, lo["q"] + step))
        if r is None:
            break
        if isnew:
            yield {"q": r["q"], "bpp": r["bpp"]}
        if r["bpp"] >= target_bpp:
            hi = r
            break
        lo = r
        step *= 2
    if hi is None:
        yield {"best": best["ref"]}            # even max quality is under target
        return

    for _ in range(max_iters):                  # interpolation search inside [lo, hi]
        if hi["q"] - lo["q"] <= 1:
            break
        span = hi["bpp"] - lo["bpp"]
        frac = (target_bpp - lo["bpp"]) / span if span > 0 else 0.5
        q = min(max(int(round(lo["q"] + frac * (hi["q"] - lo["q"]))), lo["q"] + 1), hi["q"] - 1)
        r, isnew = enc(q)
        if r is None:
            break
        if isnew:
            yield {"q": r["q"], "bpp": r["bpp"]}
        if target_bpp > 0 and abs(r["bpp"] - target_bpp) / target_bpp < 0.02:
            break
        if r["bpp"] > target_bpp:
            hi = r
        else:
            lo = r

    yield {"best": best["ref"]}


def _match_codec(img, fmt, target_bpp, pixels):
    best = None
    for m in _match_codec_gen(img, fmt, target_bpp, pixels):
        if "best" in m:
            best = m["best"]
    return best


# ====================================================================================================
#  SWEEP ANALYZER  -  read Optuna SQLite studies, compute Pareto fronts, codec baselines, artifacts.
# ====================================================================================================

@app.get("/api/presets")
def presets():
    return {name: vars(fn()) for name, fn in PBC3_PRESETS.items()}

@app.get("/api/benchmark/dataset")
def benchmark_dataset():
    return pbc3_benchmark.dataset_summary()


@app.get("/api/benchmark/status")
def benchmark_status():
    return pbc3_benchmark.status()


@app.post("/api/benchmark/start")
async def benchmark_start(request: Request):
    body = await request.json()
    return pbc3_benchmark.start(body.get("codecs"), body.get("n_trials", 1))


@app.post("/api/benchmark/stop")
def benchmark_stop():
    return pbc3_benchmark.stop()


@app.post("/api/benchmark/pause")
def benchmark_pause():
    return pbc3_benchmark.pause()


@app.post("/api/benchmark/resume")
def benchmark_resume():
    return pbc3_benchmark.resume()


@app.get("/api/benchmark/results")
def benchmark_results(mp_min: float = None, mp_max: float = None, run_id: str = "latest", image: str = None):
    return pbc3_benchmark.results(mp_min, mp_max, run_id, image)


@app.get("/api/benchmark/source/{name}")
def benchmark_source(name: str):
    paths = {p.name: p for p in pbc3_benchmark.dataset_paths()}
    if name not in paths:
        raise HTTPException(404)
    return FileResponse(paths[name])


@app.get("/api/benchmark/jobs")
def benchmark_jobs(codecs: str = None):
    selected = codecs.split(",") if codecs is not None else None
    if selected is not None and (not selected or any(c not in pbc3_benchmark.CODECS for c in selected)):
        raise HTTPException(400, "Invalid codec selection")
    available = experimental_codecs.availability()
    if selected and any(c in available and not available[c]["ready"] for c in selected):
        raise HTTPException(400, "An experimental codec is unavailable")
    return {"jobs": pbc3_benchmark._jobs(selected), "experimental": available}


@app.get("/api/benchmark/experimental")
def benchmark_experimental():
    return {"codecs": experimental_codecs.availability(), "variants": experimental_codecs.VARIANTS,
            "profiles": {c: experimental_codecs.profile(c) for c in experimental_codecs.VARIANTS}, "max_pixels": experimental_codecs.MAX_PIXELS}


_LIVE_SOURCES = {}
_LIVE_SOURCE_LOCK = threading.Lock()


@app.post("/api/benchmark/live_source")
async def live_source(image: UploadFile = File(...)):
    raw = await read_upload(image)
    img = await asyncio.to_thread(read_image, raw)
    token = uuid4().hex
    with _LIVE_SOURCE_LOCK:
        now = time.monotonic()
        for key in list(_LIVE_SOURCES):
            if now - _LIVE_SOURCES[key][1] > 600:
                del _LIVE_SOURCES[key]
        if len(_LIVE_SOURCES) >= 4:
            raise HTTPException(503, "Live benchmark slots are busy. Try again later.")
        _LIVE_SOURCES[token] = (raw, now)
    return dict(token=token, width=img.width, height=img.height)


@app.delete("/api/benchmark/live_source/{token}")
def release_live_source(token: str):
    with _LIVE_SOURCE_LOCK:
        _LIVE_SOURCES.pop(token, None)
    return {"ok": True}


@app.post("/api/benchmark/point")
async def benchmark_point(request: Request, token: str = Form(...),
                          codec: str = Form(...), variant: str = Form(...)):
    return await run_codec(request, _benchmark_point, _live_source_raw(token), codec, variant)


def _live_source_raw(token):
    with _LIVE_SOURCE_LOCK:
        entry = _LIVE_SOURCES.get(token)
        if entry is None or time.monotonic() - entry[1] > 600:
            raise HTTPException(410, "Live source expired. Resume to upload it again.")
        raw = entry[0]
        _LIVE_SOURCES[token] = (raw, time.monotonic())
    return raw


def _benchmark_config(codec, variant):
    if codec in experimental_codecs.VARIANTS:
        try:
            return experimental_codecs.variant_q(codec, variant)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    if codec == "PBC3" and variant in pbc3_benchmark.PBC3_PRESETS:
        return None
    if codec == "PNG" and variant == "lossless":
        return 0
    if codec in pbc3_benchmark.CODECS and codec not in ("PBC3", "PNG") and variant.startswith("q"):
        try:
            q = int(variant[1:])
            if 0 <= q <= 95 and (codec != "JPEG" or q >= 1):
                return q
        except ValueError:
            pass
    raise HTTPException(400, "Invalid codec or configuration")


def _benchmark_point(cancelled, raw, codec, variant):
    q = _benchmark_config(codec, variant)
    img = read_image(raw).convert("RGB")
    arr = np.asarray(img)
    if codec == "PBC3":
        enc, dec, bpp, mse, psnr_value, patches, stream_hash = pbc3_benchmark._eval_pbc3(arr, variant)
    else:
        enc, dec, bpp, mse, psnr_value = pbc3_benchmark._eval_codec(arr, codec, q)
        patches = stream_hash = None
    return dict(codec=codec, variant=variant, q=q, encode_seconds=enc, decode_seconds=dec,
                bpp=bpp, mse=mse, psnr=psnr_value, patches=patches, stream_sha256=stream_hash)


@app.post("/api/benchmark/reconstruct")
async def benchmark_reconstruct(request: Request, image: UploadFile = File(...),
                                codec: str = Form(...), variant: str = Form("")):
    return await run_codec(request, _benchmark_reconstruct, await read_upload(image), codec, variant)


def _benchmark_reconstruct(cancelled, raw, codec, variant):
    img = read_image(raw).convert("RGB")
    if codec == "Original":
        rec = img
        meta = {}
        data = b""
    else:
        q = _benchmark_config(codec, variant)
        if codec in experimental_codecs.VARIANTS:
            data, rec, enc, dec = experimental_codecs.roundtrip(img, codec, q)
            mse = rgb_mse(img, rec)
            meta = dict(bpp=len(data)*8/(img.width*img.height), mse=mse, psnr=psnr(mse),
                        encode_seconds=enc, decode_seconds=dec, bytes=len(data))
            return image_result(meta, rec, b"", "full")
        t = time.perf_counter()
        if codec == "PBC3":
            cfg = getattr(PBC3Config, variant)(compute_final_mse=False, learned_filler_model_path=str(Path(_HERE) / "patch_policy.npz"))
            data = PBC3.compress(img, cfg).data
        else:
            data = pbc3_benchmark._encode_codec_bytes(img, codec, q)
        enc = time.perf_counter() - t
        t = time.perf_counter()
        if codec == "PBC3":
            rec = PBC3.decompress(data).image.convert("RGB")
        else:
            with Image.open(io.BytesIO(data)) as decoded:
                rec = decoded.convert("RGB")
                rec.load()
        dec = time.perf_counter() - t
        mse = rgb_mse(img, rec)
        meta = dict(bpp=len(data)*8/(img.width*img.height), mse=mse, psnr=psnr(mse),
                    encode_seconds=enc, decode_seconds=dec, bytes=len(data))
    return image_result(meta, rec, b"", "full")


# Experimental PBC4 benchmarks are isolated from the production registry and SQLite runs.
_RESEARCH_TARGETS = OrderedDict()


@lru_cache(maxsize=1)
def _research_archive():
    return json.loads((Path(_HERE) / "pbc4_experimental" / "archive.json").read_text())


@app.get("/api/benchmark/research/catalog")
def research_catalog():
    archive = _research_archive()
    return dict(policies={c: p[0] for c, p in pbc4_research.POLICIES.items()},
                current=pbc4_research.CURRENT, featured=pbc4_research.FEATURED, presets=pbc4_research.PRESETS,
                extended=pbc4_research.EXTENDED, archive_label=archive["label"],
                archive_images=list(archive["images"]), archive_note=archive["note"])


@app.get("/api/benchmark/research/archive/{name}")
def research_archive(name: str):
    archive = _research_archive()
    item = archive["images"].get(name)
    paths = {p.name: p for p in pbc3_benchmark.dataset_paths()}
    if item is None or name not in paths:
        raise HTTPException(404, "Research image unavailable")
    if hashlib.sha256(paths[name].read_bytes()).hexdigest() != item["file_sha256"]:
        raise HTTPException(409, "Bundled source differs from the frozen research image")
    return dict(label=archive["label"], note=archive["note"], **item)


def _research_selection(codecs):
    selected = list(dict.fromkeys(codecs.split(",")))
    conventional = [c for c in selected if c not in pbc4_research.POLICIES]
    candidates = [c for c in selected if c in pbc4_research.POLICIES]
    jobs = benchmark_jobs(",".join(conventional))["jobs"] if conventional else []
    return jobs, candidates


@app.get("/api/benchmark/research/jobs")
def research_jobs(codecs: str, extended: bool = False):
    conventional, candidates = _research_selection(codecs)
    return dict(jobs=conventional + pbc4_research.jobs(candidates, extended))


def _research_targets(cancelled, raw, img):
    # Serialized by the existing codec work lock. Cache only the byte counts, never image bytes.
    key = hashlib.sha256(raw).hexdigest()
    if key not in _RESEARCH_TARGETS:
        measured = {}
        for preset in pbc4_research.PRESETS:
            if cancelled.is_set():
                raise HTTPException(499, "Benchmark stopped")
            cfg = PBC3_PRESETS[preset](compute_final_mse=False, learned_filler_model_path=str(Path(_HERE) / "patch_policy.npz"))
            measured[preset] = len(PBC3.compress(img, cfg).data)
        _RESEARCH_TARGETS[key] = pbc4_research.targets(measured)
        if len(_RESEARCH_TARGETS) > 16:
            _RESEARCH_TARGETS.popitem(last=False)
    _RESEARCH_TARGETS.move_to_end(key)
    return _RESEARCH_TARGETS[key]


def _research_prepare(cancelled, raw, candidates):
    if not candidates:
        return dict(targets={})
    img = read_image(raw).convert("RGB")
    targets = _research_targets(cancelled, raw, img)
    for codec in candidates:
        if cancelled.is_set():
            raise HTTPException(499, "Benchmark stopped")
        pbc4_research.warm(codec)
    return dict(targets=targets)


@app.post("/api/benchmark/research/prepare")
async def research_prepare(request: Request, token: str = Form(...), codecs: str = Form(...)):
    _, candidates = _research_selection(codecs)
    return await run_codec(request, _research_prepare, _live_source_raw(token), candidates)


def _research_roundtrip(cancelled, raw, codec, variant):
    if codec not in pbc4_research.POLICIES or variant not in pbc4_research.PRESETS + pbc4_research.EXTENDED:
        raise HTTPException(400, "Invalid PBC4 codec or preset")
    img = read_image(raw).convert("RGB")
    target = _research_targets(cancelled, raw, img)[variant]
    if cancelled.is_set():
        raise HTTPException(499, "Benchmark stopped")
    pbc4_research.warm(codec)
    arr = np.asarray(img)
    try:
        stream, rec, enc, dec = pbc4_research.roundtrip(arr, target, codec)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    mse = pbc3_benchmark._mse(arr, rec)
    meta = dict(codec=codec, variant=variant, q=None, target_bytes=target, bytes=len(stream),
                bpp=len(stream)*8/(img.width*img.height), mse=mse, psnr=psnr(mse),
                encode_seconds=enc, decode_seconds=dec, stream_sha256=hashlib.sha256(stream).hexdigest())
    return meta, Image.fromarray(rec)


def _research_point(cancelled, raw, codec, variant):
    if codec in pbc4_research.POLICIES:
        return _research_roundtrip(cancelled, raw, codec, variant)[0]
    return _benchmark_point(cancelled, raw, codec, variant)


@app.post("/api/benchmark/research/point")
async def research_point(request: Request, token: str = Form(...), codec: str = Form(...), variant: str = Form(...)):
    return await run_codec(request, _research_point, _live_source_raw(token), codec, variant)


def _research_reconstruct(cancelled, raw, codec, variant):
    if codec in pbc4_research.POLICIES:
        meta, rec = _research_roundtrip(cancelled, raw, codec, variant)
        return image_result(meta, rec, b"", "full")
    return _benchmark_reconstruct(cancelled, raw, codec, variant)


@app.post("/api/benchmark/research/reconstruct")
async def research_reconstruct(request: Request, image: UploadFile = File(...),
                               codec: str = Form(...), variant: str = Form("")):
    return await run_codec(request, _research_reconstruct, await read_upload(image), codec, variant)


def _research_archive_reconstruct(cancelled, name, codec, variant):
    archive = research_archive(name)
    source = next(p for p in pbc3_benchmark.dataset_paths() if p.name == name)
    img = read_image(source.read_bytes()).convert("RGB")
    if codec == "Original":
        return image_result({}, img, b"", "full")
    row = next((r for r in archive["rows"] if r["codec"] == codec and r["variant"] == variant), None)
    if row is None:
        raise HTTPException(400, "Not a measured archive point")
    if cancelled.is_set():
        raise HTTPException(499, "Benchmark stopped")
    if codec in pbc4_research.POLICIES:
        stream = pbc4_research.encode(np.asarray(img), row["target_bytes"], codec)
        rec = Image.fromarray(pbc4_research.decode(stream))
    elif codec == "PBC3":
        cfg = PBC3_PRESETS[variant](compute_final_mse=False, learned_filler_model_path=str(Path(_HERE) / "patch_policy.npz"))
        stream = PBC3.compress(img, cfg).data
        rec = PBC3.decompress(stream).image.convert("RGB")
    elif codec in ("JPEG", "AVIF"):
        params = row["params"]
        buf = io.BytesIO()
        if codec == "JPEG":
            img.save(buf, format=codec, quality=params["q"], optimize=params.get("optimize", True), subsampling=0 if params.get("subsampling") == "4:4:4" else 2)
        else:
            img.save(buf, format=codec, quality=params["q"], speed=params.get("speed", 8), subsampling=params.get("subsampling", "4:2:0"), max_threads=1)
        stream = buf.getvalue()
        with Image.open(io.BytesIO(stream)) as decoded:
            rec = decoded.convert("RGB")
    else:
        raise HTTPException(400, "Unsupported archive codec")
    if rec.size != img.size or hashlib.sha256(np.asarray(rec).tobytes()).hexdigest() != row["rgb_sha256"]:
        raise HTTPException(409, "Current codec build cannot reproduce this archived reconstruction. Run a fresh benchmark instead.")
    meta = dict(row, archive_pixels_verified=True, archive_stream_verified=hashlib.sha256(stream).hexdigest() == row["stream_sha256"])
    return image_result(meta, rec, b"", "full")


@app.post("/api/benchmark/research/archive/reconstruct")
async def research_archive_reconstruct(request: Request, name: str = Form(...),
                                       codec: str = Form(...), variant: str = Form("")):
    return await run_codec(request, _research_archive_reconstruct, name, codec, variant)


@app.get("/api/benchmark/download_db")
def benchmark_download_db():
    if not os.path.exists(pbc3_benchmark.DB_PATH):
        return JSONResponse({"error": "No benchmark database yet."}, status_code=404)
    if pbc3_benchmark.status()["running"]:
        raise HTTPException(409, "Wait until the database benchmark finishes before exporting.")
    return FileResponse(pbc3_benchmark.DB_PATH, filename="pbc3_benchmark.db", media_type="application/octet-stream")


@app.get("/api/benchmark/image/{name}")
def benchmark_image(name: str):
    paths = {p.name: p for p in pbc3_benchmark.dataset_paths()}
    if name not in paths:
        raise HTTPException(404)
    return Response(benchmark_thumbnail(name), media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})


@lru_cache(maxsize=32)
def benchmark_thumbnail(name):
    with Image.open(Path(pbc3_benchmark.DATA_DIR) / name) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
        im.thumbnail((320, 220))
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=80)
        return buf.getvalue()


@app.post("/api/match_codec")
async def match_codec(request: Request, image: UploadFile = File(...), pbc: UploadFile = File(...),
                      codec: str = Form("jpeg"), target_bpp: float = Form(...)):
    fmt = {"jpeg": "JPEG", "jp2": "JPEG2000", "avif": "AVIF", "webp": "WEBP", "jxl": "JXL", "pulse": "PULSE", "jpeg_ai": "JPEG_AI", "vvc": "VVC"}.get(codec)
    if fmt is None or not math.isfinite(target_bpp) or target_bpp <= 0:
        raise HTTPException(400, "Invalid comparison")
    return await run_codec(request, _compare, await read_upload(image), await read_upload(pbc), fmt, target_bpp)


def _compare(cancelled, raw, pbc, fmt, target):
    try:
        img = read_image(raw)
        pbc3_decoder.inspect(pbc)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
    enc_img = img if (img.mode == "RGBA" and fmt != "JPEG") else img.convert("RGB")
    pixels = img.width * img.height
    target = len(pbc) * 8 / pixels
    t = time.perf_counter()
    best = None
    if fmt in experimental_codecs.VARIANTS:
        info = experimental_codecs.availability()[fmt]
        if not info["ready"] or info.get("registry_ready") is False:
            raise HTTPException(503, f"{fmt} registry matching is unavailable: {info.get('registry_error') or info.get('reason') or 'roundtrip not validated'}")
        pulse_mode = experimental_codecs.pulse_backend() if fmt == "PULSE" else None
        try:
            best = match_rate(fmt, target, pixels,
                              lambda q: experimental_codecs.encode_candidate(img, fmt, q, pulse_mode=pulse_mode),
                              cancelled.is_set)
            if cancelled.is_set():
                return Response(status_code=499)
        except InterruptedError:
            return Response(status_code=499)
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(400, f"{fmt}: {exc}") from exc
        print(f"[match] {fmt} target={target:.6f} achieved={best['bpp']:.6f} "
              f"status={best['match_status']} probes={best['match_probes']} error={best['match_error']}", flush=True)
    else:
        for m in _match_codec_gen(enc_img, fmt, target, pixels):
            if cancelled.is_set():
                return Response(status_code=499)
            if "best" in m:
                best = m["best"]
    search_seconds = time.perf_counter() - t
    if not best:
        raise HTTPException(400, f"{fmt} encoding unavailable")
    if fmt in experimental_codecs.VARIANTS:
        if cancelled.is_set():
            return Response(status_code=499)
        try:
            rec, decode_seconds = experimental_codecs.decode_candidate(best["data"], fmt, best["q"], img.size,
                                                                         pulse_mode=pulse_mode)
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(400, f"{fmt} {best['variant']} decode: {exc}") from exc
    else:
        t = time.perf_counter()
        with Image.open(io.BytesIO(best["data"])) as decoded:
            rec = decoded.convert("RGBA" if img.mode == "RGBA" else "RGB")
            rec.load()
        decode_seconds = time.perf_counter() - t
    t = time.perf_counter()
    pbc_result = PBC3.decompress(pbc)
    pbc_decode_seconds = time.perf_counter() - t
    if pbc_result.image.size != img.size or rec.size != img.size:
        raise HTTPException(400, "Comparison dimensions differ")
    mse = rgb_mse(img, rec)
    pbc_mse = rgb_mse(img, pbc_result.image)
    meta = dict(q=best["q"], variant=best.get("variant"), bpp=best["bpp"], mse=mse, psnr=psnr(mse),
                compressed_bytes=len(best["data"]), size_kb=len(best["data"])/1024,
                encode_seconds=best["encode_seconds"], decode_seconds=decode_seconds,
                search_seconds=search_seconds, target_bpp=target,
                pbc_decode_seconds=pbc_decode_seconds, pbc_mse=pbc_mse,
                pbc_psnr=psnr(pbc_mse), target_gap=(best["bpp"] / target - 1),
                match_status=best.get("match_status"), match_error=best.get("match_error"),
                match_probes=best.get("match_probes"))
    # Full-resolution lossless reconstruction, binary instead of JSON/base64.
    return image_result(meta, rec, best["data"], "full")


@app.post("/api/animate")
async def animate(request: Request, file: UploadFile = File(...), original: UploadFile = File(None)):
    return await run_codec(request, _animate, await read_upload(file), await read_upload(original) if original else None)


def _animate(_cancelled, raw, original):
    import traceback
    orig_img = None
    if original is not None:
        try:
            orig_img = ImageOps.exif_transpose(Image.open(io.BytesIO(original))).convert("RGB")
        except Exception:
            orig_img = None
    fd, base = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    out_path = None
    try:
        pbc3_decoder.inspect(raw)
        out_path = animate_pbc3(
            bytes(raw), output_path=base, fps=3,
            separated_channels=True, show_errors=orig_img is not None,
            original_image=orig_img, output_size=(1920, 1080),
        )
        with open(out_path, "rb") as f:
            data = f.read()
        media = "image/gif" if out_path.lower().endswith(".gif") else "video/mp4"
        print(f"[animate] ok -> {os.path.basename(out_path)} ({len(data)/1024:.1f} KB)", flush=True)
        return Response(content=data, media_type=media)
    except Exception as exc:
        traceback.print_exc()
        print(f"[animate] FAILED: {exc}", flush=True)
        return JSONResponse({"error": f"Animation failed: {exc}"}, status_code=400)
    finally:
        for p in {base, out_path}:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

BOOT_ID = f"{time.time():.3f}"


@app.on_event("startup")
def _startup():
    print("[startup] warming production PBC3 paths...", flush=True)
    preload_numba()
    # Warm the actual learned policy and entropy/resize paths, not just search kernels.
    sample = Image.fromarray(np.random.default_rng(2003).integers(0, 256, (96, 96, 3), dtype=np.uint8))
    PBC3.decompress(PBC3.compress(sample, PBC3Config.high_quality(learned_filler_model_path=os.path.join(_HERE, "patch_policy.npz"), compute_final_mse=False)).data)
    print("[startup] done.", flush=True)
    print(f"[startup] BOOT_ID={BOOT_ID}", flush=True)


@app.get("/api/performance")
def performance():
    stats = {}
    for name in ("cpu.max", "cpu.stat", "cpu.pressure", "memory.current", "memory.max", "memory.events"):
        try:
            stats[name] = Path("/sys/fs/cgroup", name).read_text().strip()
        except OSError:
            pass
    idle = _RANDOM_DEMO_SLOT.acquire(blocking=False)
    if idle:
        _RANDOM_DEMO_SLOT.release()
    return {"boot_id": BOOT_ID, "interactive_pending": pbc3_benchmark.INTERACTIVE_PENDING,
            "codec_busy": pbc3_benchmark.MEASURE_LOCK.locked(), "benchmark_running": pbc3_benchmark.status()["running"],
            "random_demo_busy": not idle, "cpu": experimental_codecs.cpu_info(), "cgroup": stats}


@app.get("/api/health")
def health():
    return {"ok": True, "boot_id": BOOT_ID, "version": "3.1", "codec_revision": PBC3.CODEC_REVISION, "stream_version": PBC3.VERSION}


@app.head("/")
def head_root():
    return PlainTextResponse("")


@app.get("/healthz")
def healthz():
    return PlainTextResponse("ok")


@app.head("/healthz")
def head_healthz():
    return PlainTextResponse("")


class RevalidatedStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-cache"
        return response

static_files = RevalidatedStaticFiles(directory="static", html=True)
gzip_static = GZipMiddleware(static_files, minimum_size=1024, compresslevel=5)


async def serve_static(scope, receive, send):
    text_path = scope["path"] == "/" or scope["path"].endswith((".html", ".js", ".css"))
    full_get = scope["method"] == "GET" and not any(key == b"range" for key, _ in scope["headers"])
    handler = gzip_static if text_path and full_get else static_files
    await handler(scope, receive, send)


app.mount("/", serve_static, name="static")
