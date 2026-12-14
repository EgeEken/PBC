import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
import random
from uuid import uuid4
import platform
import PIL
import numba
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps, AvifImagePlugin

from PBC3 import PBC3, preload_numba
from pbc3_types import PBC3Config, BitReader
import experimental_codecs

# Native codec thread policy: one active coding thread for each measurement.
os.environ["OPJ_NUM_THREADS"] = "1"
AvifImagePlugin.DEFAULT_MAX_THREADS = 1

try:
    from pillow_jxl import JpegXLImagePlugin
except ImportError:
    JpegXLImagePlugin = None
if JpegXLImagePlugin is not None:
    JpegXLImagePlugin.DECODE_THREADS = 0  # libjxl: zero worker threads, caller only

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "hpt_data")
DB_PATH = os.path.join(PROJECT_DIR, "pbc3_benchmark.db")
IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")

PBC3_PRESETS = ("compression", "balanced", "quality", "high_quality")
JPEG_QUALITIES = (1, 3, 5, 10, 20, 40, 70, 95)
JP2_QUALITIES = (0, 1, 3, 5, 10, 20, 40, 70, 95)
WEBP_QUALITIES = (0, 1, 3, 5, 10, 20, 40, 70, 95)
JXL_QUALITIES = (0, 1, 3, 5, 10, 20, 40, 70, 95)
AVIF_QUALITIES = (0, 1, 3, 5, 10, 20, 40, 70, 95)
DEFAULT_CODECS = ("PBC3", "JPEG", "JPEG2000", "WEBP", "JXL", "AVIF", "PNG")
CODECS = DEFAULT_CODECS + tuple(experimental_codecs.VARIANTS)

JOB_LOCK = threading.Lock()
MEASURE_LOCK = threading.Lock()
INTERACTIVE_PENDING = 0
PENDING_LOCK = threading.Lock()
_LOCK = threading.Lock()
_STOP = threading.Event()
_RESUME = threading.Event()
_RESUME.set()
_THREAD = None
_STATE = {"running": False, "done": 0, "total": None, "current": None, "started": None, "error": None, "log": []}


def _log(msg):
    with _LOCK:
        _STATE["log"] = (_STATE["log"] + [f"{time.strftime('%H:%M:%S')} {msg}"])[-5000:]
    print(f"[benchmark] {msg}", flush=True)


def _new_bar():
    with _LOCK:
        _STATE["log"] = (_STATE["log"] + [""])[-5000:]


def _bar_tick():
    with _LOCK:
        if _STATE["log"]:
            _STATE["log"][-1] += "|"


def status():
    with _LOCK:
        s = dict(_STATE)
        s["log"] = list(_STATE["log"])
        now = time.time() if s["running"] else (s.get("ended") or time.time())
        elapsed = max(0, now - (s.get("started") or now) - s.get("paused_seconds", 0))
        if s.get("paused_at"):
            elapsed -= max(0, now - s["paused_at"])
        s["elapsed"] = max(0, elapsed)
        s["eta_total"] = s["elapsed"] * s["total"] / s["done"] if s.get("total") and s["done"] else None
        s["paused"] = not _RESUME.is_set() and s["running"]
        return s


def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            run_id TEXT NOT NULL,
            trial INTEGER NOT NULL,
            codec TEXT NOT NULL,
            variant TEXT NOT NULL,
            q REAL,
            image TEXT NOT NULL,
            mp REAL NOT NULL,
            encode_seconds REAL NOT NULL,
            decode_seconds REAL NOT NULL,
            bpp REAL NOT NULL,
            mse REAL NOT NULL,
            psnr REAL NOT NULL
        )
    """)
    con.execute("CREATE INDEX IF NOT EXISTS idx_results_codec ON results(codec, variant, q)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_results_mp ON results(mp)")
    columns = {r[1] for r in con.execute("PRAGMA table_info(results)")}
    for name, kind in (("patches", "INTEGER"), ("stream_sha256", "TEXT")):
        if name not in columns:
            con.execute(f"ALTER TABLE results ADD COLUMN {name} {kind}")
    con.execute("CREATE TABLE IF NOT EXISTS run_metadata (run_id TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
    con.commit()
    return con


def dataset_paths():
    return sorted(p for p in Path(DATA_DIR).iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"))


@lru_cache(maxsize=1)
def dataset_summary():
    images = []
    for p in dataset_paths():
        try:
            with Image.open(p) as im:
                w, h = im.size
                if im.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
                images.append({"name": p.name, "mp": w*h/1e6, "width": w, "height": h})
        except Exception as exc:
            _log(f"skipped {p.name}: {exc}")
    return {"count": len(images), "images": images}


def _mse(a, b):
    if a.shape != b.shape:
        raise ValueError("Reconstruction shape differs from source")
    total = sum(float(np.sum((a[i:i+256].astype(np.float32) - b[i:i+256].astype(np.float32)) ** 2, dtype=np.float64))
                for i in range(0, a.shape[0], 256))
    return total / a.size


def _psnr(mse):
    return 99.0 if mse == 0 else float(10.0 * math.log10(255.0**2/mse))


def _jp2_rate(q):
    q = max(0.0, min(95.0, float(q))) / 95.0
    return 200.0 ** (1.0 - q)


def _encode_codec_bytes(img, fmt, q):
    buf = io.BytesIO()
    if fmt == "JPEG2000":
        img.save(buf, format="JPEG2000", quality_mode="rates", quality_layers=[_jp2_rate(q)])
    elif fmt == "PNG":
        img.save(buf, format="PNG")
    elif fmt == "AVIF":
        img.save(buf, format=fmt, quality=int(q), speed=6, max_threads=1)
    elif fmt == "JXL":
        img.save(buf, format=fmt, quality=int(q), num_threads=0)
    else:
        img.save(buf, format=fmt, quality=int(q))
    return buf.getvalue()


def _eval_pbc3(arr, preset):
    pixels = arr.shape[0] * arr.shape[1]
    cfg = getattr(PBC3Config, preset)(compute_final_mse=False, learned_filler_model_path=os.path.join(PROJECT_DIR, "patch_policy.npz"))
    t = time.perf_counter()
    res = PBC3.compress(Image.fromarray(arr), config=cfg)
    enc = time.perf_counter() - t
    t = time.perf_counter()
    dec = PBC3.decompress(res.data)
    dec_s = time.perf_counter() - t
    assert dec.image.size == (arr.shape[1], arr.shape[0])
    recon = np.asarray(dec.image.convert("RGB"))
    if not np.array_equal(recon, np.asarray(res.image.convert("RGB"))):
        raise ValueError("Independent decode differs from encoder reconstruction")
    mse = _mse(arr, recon)
    _, body = PBC3._open_body(res.data)
    patches = PBC3._read_header(BitReader(body))[10]
    return enc, dec_s, float(len(res.data) * 8 / pixels), mse, _psnr(mse), patches, hashlib.sha256(res.data).hexdigest()


def _eval_codec(arr, fmt, q):
    pixels = arr.shape[0] * arr.shape[1]
    img = Image.fromarray(arr)
    if fmt in experimental_codecs.VARIANTS:
        data, rec, enc, dec = experimental_codecs.roundtrip(img, fmt, q)
        mse = _mse(arr, np.asarray(rec))
        return enc, dec, float(len(data)*8/pixels), mse, _psnr(mse)
    t = time.perf_counter()
    data = _encode_codec_bytes(img, fmt, q)
    enc = time.perf_counter() - t
    t = time.perf_counter()
    rec_img = Image.open(io.BytesIO(data)).convert("RGB")
    rec_img.load()
    dec_s = time.perf_counter() - t
    recon = np.asarray(rec_img)
    mse = _mse(arr, recon)
    return enc, dec_s, float(len(data) * 8 / pixels), mse, _psnr(mse)


def evaluate(arr, codec, variant, q):
    with MEASURE_LOCK:
        if codec == "PBC3":
            enc, dec, bpp, mse, psnr, patches, stream_hash = _eval_pbc3(arr, variant)
        else:
            enc, dec, bpp, mse, psnr = _eval_codec(arr, codec, q)
            patches = stream_hash = None
    return dict(codec=codec, variant=variant, q=q, encode_seconds=enc, decode_seconds=dec,
                bpp=bpp, mse=mse, psnr=psnr, patches=patches, stream_sha256=stream_hash)


def _jobs(codecs):
    jobs = []
    selected = set(DEFAULT_CODECS if codecs is None else codecs)
    if "PBC3" in selected:
        jobs += [("PBC3", p, None) for p in PBC3_PRESETS]
    for codec, fmt, qs in (
        ("JPEG", "JPEG", JPEG_QUALITIES),
        ("JPEG2000", "JPEG2000", JP2_QUALITIES),
        ("WEBP", "WEBP", WEBP_QUALITIES),
        ("JXL", "JXL", JXL_QUALITIES),
        ("AVIF", "AVIF", AVIF_QUALITIES),
    ):
        if codec in selected:
            jobs += [(codec, f"q{q}", q) for q in qs]
    if "PNG" in selected:
        jobs.append(("PNG", "lossless", 0))
    for codec, variants in experimental_codecs.VARIANTS.items():
        if codec in selected:
            jobs.extend((codec, variant, q) for variant, q in variants)
    return jobs


def start(codecs=None, n_trials=1):
    global _THREAD
    try:
        n_trials = max(1, min(5, int(n_trials or 1)))
        selected = [c for c in (DEFAULT_CODECS if codecs is None else codecs) if c in CODECS]
        available = experimental_codecs.availability()
        unavailable = [c for c in selected if c in available and not available[c]["ready"]]
        if unavailable:
            return {"error": "Unavailable codecs: " + ", ".join(unavailable)}
    except (ValueError, TypeError):
        return {"error": "Invalid benchmark options"}
    if not selected or not JOB_LOCK.acquire(blocking=False):
        return {"error": "Select codecs or wait for the active benchmark to finish."}
    _STOP.clear()
    _RESUME.set()
    with _LOCK:
        _STATE.update(running=True, done=0, total=None, current=None, started=time.time(), error=None, log=[], run_id=None, paused_at=None, paused_seconds=0, ended=None)
    try:
        _THREAD = threading.Thread(target=_run, args=(selected, n_trials), daemon=True)
        _THREAD.start()
    except BaseException:
        with _LOCK:
            _STATE["running"] = False
        JOB_LOCK.release()
        raise
    return {"started": True, "codecs": selected, "n_trials": n_trials}


def pause():
    with _LOCK:
        if _STATE["running"] and not _STOP.is_set():
            _RESUME.clear()
    return status()


def resume():
    with _LOCK:
        _RESUME.set()
    return status()


def checkpoint():
    with _LOCK:
        if not _RESUME.is_set() and not _STOP.is_set():
            _STATE["paused_at"] = time.time()
    _RESUME.wait()
    with _LOCK:
        if _STATE.get("paused_at"):
            _STATE["paused_seconds"] += time.time() - _STATE["paused_at"]
            _STATE["paused_at"] = None
    return not _STOP.is_set()


def stop():
    _STOP.set()
    _RESUME.set()
    return {"stopping": True}


def _insert(con, row):
    con.execute("""
        INSERT INTO results
        (ts, run_id, trial, codec, variant, q, image, mp, encode_seconds, decode_seconds, bpp, mse, psnr, patches, stream_sha256)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, row)


def _run(codecs, n_trials):
    try:
        images = dataset_summary()["images"]
        if not images:
            raise RuntimeError("No images found in hpt_data/")
        jobs = _jobs(codecs)
        total = n_trials * len(jobs) * len(images)
        run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        with _LOCK:
            _STATE.update(total=total, run_id=run_id)
        metadata = dict(n_trials=n_trials, images=[im["name"] for im in images], codecs=codecs,
                        jobs=[list(j) for j in jobs], label="PBC 3.1 / v16 — single-thread benchmark", thread_policy="single-thread-v1",
                        codec_revision=PBC3.CODEC_REVISION, rng_mode="release", seed=2003,
                        python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
                        pillow=PIL.__version__, numpy=np.__version__, numba=numba.__version__,
                        experimental_codecs={c: experimental_codecs.availability()[c] for c in codecs if c in experimental_codecs.VARIANTS},
                        experimental_profiles={c: experimental_codecs.PROFILE[c] for c in codecs if c in experimental_codecs.VARIANTS},
                        preprocessing="EXIF transpose, RGB; source-resolution reconstruction",
                        timings="warmed codec calls, encode includes PBC preview, excludes metric calculation and file IO",
                        source_sha256={name: hashlib.sha256((Path(PROJECT_DIR)/name).read_bytes()).hexdigest()
                            for name in ("PBC3.py","pbc3_ops.py","pbc3_heads.py","learned_filler.py","pbc3_features.py","pbc3_types.py","pbc3_entropy.py","pbc3_exact_search.py","pbc3_resize.py")},
                        model_sha256=hashlib.sha256((Path(PROJECT_DIR)/"patch_policy.npz").read_bytes()).hexdigest(),
                        input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dataset_paths()},
                        native_codec_settings={"PBC3": {"NUMBA_NUM_THREADS": numba.get_num_threads()}, "AVIF": {"speed": 6, "max_threads": 1, "decode_max_threads": AvifImagePlugin.DEFAULT_MAX_THREADS}, "JPEG": "single-threaded Pillow/libjpeg path", "JPEG2000": {"quality_mode": "rates", "OPJ_NUM_THREADS": os.environ["OPJ_NUM_THREADS"]}, "WEBP": "single-threaded Pillow/libwebp path", "JXL": {"num_threads": 0, "decode_threads": JpegXLImagePlugin.DECODE_THREADS if JpegXLImagePlugin is not None else None, "effort": 7}, "PNG": "single-threaded Pillow/zlib path"},
                        presets={p: vars(getattr(PBC3Config,p)(compute_final_mse=False)) for p in PBC3_PRESETS})
        done = 0
        con = _connect()
        try:
            con.execute("INSERT INTO run_metadata VALUES (?, ?)", (run_id, json.dumps(metadata)))
            con.commit()
            rng = random.Random(2003)
            for trial in range(1, n_trials + 1):
                order = list(images)
                rng.shuffle(order)
                for im in order:
                    if not checkpoint():
                        return
                    with Image.open(Path(DATA_DIR)/im["name"]) as source:
                        arr = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
                    shuffled = list(jobs)
                    rng.shuffle(shuffled)
                    for codec, variant, q in shuffled:
                        if not checkpoint():
                            return
                        with _LOCK:
                            _STATE["current"] = dict(trial=trial, codec=codec, variant=variant, image=im["name"])
                        try:
                            while INTERACTIVE_PENDING:
                                if not checkpoint():
                                    return
                                time.sleep(.05)
                            r = evaluate(arr, codec, variant, q)
                            _insert(con, (time.time(), run_id, trial, codec, variant, q, im["name"], im["mp"],
                                         r["encode_seconds"], r["decode_seconds"], r["bpp"], r["mse"], r["psnr"], r["patches"], r["stream_sha256"]))
                            con.commit()
                        except Exception as exc:
                            _log(f"{codec} {variant} failed on {im['name']}: {exc}")
                        done += 1
                        with _LOCK:
                            _STATE["done"] = done
                        time.sleep(.005)
        finally:
            con.close()
    except Exception as exc:
        with _LOCK:
            _STATE["error"] = str(exc)
        _log(f"ERROR: {exc}")
    finally:
        with _LOCK:
            _STATE.update(running=False, current=None, ended=time.time(), paused_at=None)
        JOB_LOCK.release()
        _log("benchmark stopped")


def results(mp_min=None, mp_max=None, run_id="latest", image=None):
    if not os.path.exists(DB_PATH):
        return {"exists": False, "rows": [], "points": [], "runs": [], "selection": run_id, "selected_run": None}
    con = sqlite3.connect("file:" + DB_PATH.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        records = con.execute("SELECT run_id, ts, trial, codec, variant, image FROM results ORDER BY ts DESC").fetchall()
        metadata = {r["run_id"]: json.loads(r["metadata"]) for r in con.execute("SELECT * FROM run_metadata")} if con.execute("SELECT 1 FROM sqlite_master WHERE name='run_metadata' AND type='table'").fetchone() else {}
        groups = {}
        for row in records:
            groups.setdefault(row["run_id"], []).append(row)
        runs = []
        state = status()
        for name, group in groups.items():
            codecs = sorted({r["codec"] for r in group})
            images = {r["image"] for r in group}
            trials = sorted({r["trial"] for r in group})
            planned = metadata.get(name)
            documented = isinstance(planned, dict) and all(k in planned for k in ("codecs", "n_trials", "images"))
            expected_points = {(c, v) for c, v, _ in (planned.get("jobs") or _jobs(planned["codecs"]))} if documented else {(r["codec"], r["variant"]) for r in group}
            keys = {(r["trial"], r["codec"], r["variant"], r["image"]) for r in group}
            expected = {(t, c, v, im) for t in range(1, int(planned["n_trials"]) + 1 if documented else max(trials) + 1)
                for c, v in expected_points for im in (planned["images"] if documented else images)}
            running = state["running"] and state.get("run_id") == name
            complete = keys == expected and len(keys) == len(group) and not running
            runs.append(dict(run_id=name, first_ts=min(r["ts"] for r in group), last_ts=max(r["ts"] for r in group),
                count=len(group), images=len(images), trials=len(trials), points=len(expected_points), codecs=codecs,
                metadata=planned, coverage_complete=complete, status="running" if running else (("complete" if documented else "complete coverage (inferred)") if complete else "incomplete coverage")))
        selected = (next((r["run_id"] for r in runs if r["coverage_complete"] and len(r["codecs"]) > 1), None)
                    or next((r["run_id"] for r in runs if r["coverage_complete"]), None)
                    or (runs[0]["run_id"] if runs else None)) if run_id == "latest" else run_id
        if run_id == "complete":
            selected = next((r["run_id"] for r in runs if r["coverage_complete"] and (image is None or any(row["image"] == image for row in groups[r["run_id"]]))), None)
        if run_id == "all":
            selected = None
        where, args = [], []
        if run_id != "all":
            where.append("run_id = ?"); args.append(selected)
        if image is not None:
            where.append("image = ?"); args.append(image)
        if mp_min is not None:
            where.append("mp >= ?"); args.append(float(mp_min))
        if mp_max is not None:
            where.append("mp <= ?"); args.append(float(mp_max))
        w = "WHERE " + " AND ".join(where) if where else ""
        rows = [dict(r) for r in con.execute(f"SELECT * FROM results {w} ORDER BY id", args)]
        points = [dict(r) for r in con.execute(f"""
            SELECT codec, variant, q, COUNT(*) AS count, COUNT(DISTINCT image) AS images,
                   AVG(encode_seconds) AS encode_seconds, AVG(decode_seconds) AS decode_seconds,
                   AVG(bpp) AS bpp, AVG(mse) AS mse, AVG(psnr) AS psnr
            FROM results {w}
            GROUP BY codec, variant, q
            ORDER BY codec, q, variant
        """, args)]
        return {"exists": True, "rows": rows, "points": points, "count": len(rows), "runs": runs,
            "selection": run_id, "selected_run": selected,
            "selection_status": "historical composite" if run_id == "all" else next((r["status"] for r in runs if r["run_id"] == selected), "missing run / no complete coverage"),
            "coverage_note": "New runs retain requested image/trial coverage and codec/RNG metadata. Historical coverage is inferred; entirely missing images, codecs or trailing trials cannot be detected."}
    finally:
        con.close()


