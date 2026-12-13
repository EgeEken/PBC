import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import types

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numba
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

HERE = Path(__file__).resolve().parent
PRESETS = ("compression", "balanced", "quality", "high_quality")
CHECKPOINT = "df8ea77d1c804c8fad35ecb6e3cd0e0267300081"
FIELDS = ("image", "width", "height", "codec", "preset", "trial", "encode_ms", "decode_ms",
          "bytes", "bpp", "ratio", "mse", "psnr", "stream_sha256", "pixel_sha256")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def load_reference(repo, revision, filename, name):
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__file__ = str(repo / filename)
    exec(compile(git(repo, "show", f"{revision}:{filename}"), module.__file__, "exec"), module.__dict__)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("reference")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--space", action="store_true")
    parser.add_argument("--alternatives", action="store_true")
    parser.add_argument("--only-alternatives", action="store_true")
    parser.add_argument("--alternative-trials", type=int, default=1)
    parser.add_argument("--hosted", action="store_true")
    parser.add_argument("--github-release", action="store_true")
    args = parser.parse_args(argv)
    repo, dataset = args.repo.resolve(), args.dataset.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(repo), str(HERE / "vendor")]
    if args.github_release:
        runtime = repo / "research_pass1" / "release"
        sys.path.insert(0, str(runtime))
        manifest = json.loads((HERE / "pbc312_github_sources.json").read_text())
        for name, sha256 in manifest.items():
            assert hashlib.sha256((runtime / name).read_text(encoding="utf-8").encode()).hexdigest() == sha256, name
    elif not args.space:
        sys.path.append(str(HERE / "space"))
    import pbc3_benchmark as benchmark
    from PBC3 import PBC3, preload_numba
    from pbc3_types import PBC3Config

    if args.github_release:
        from pbc312_github import PBC312
        versions = [("PBC3.1", PBC3, None), ("PBC3.1.2", PBC312, None)]
    elif args.space:
        import pbc3_stream as stream
        candidate = stream.write_grid, stream.read_grid
        if args.hosted:
            from pbc312_reference import write_grid
            reference = write_grid, stream.read_grid
        else:
            baseline = load_reference(repo, args.reference, "pbc3_stream.py", "baseline_stream")
            reference = baseline.write_grid, baseline.read_grid
        versions = [("PBC3.1", PBC3, reference), ("PBC3.1.2", PBC3, candidate)]
    else:
        baseline = load_reference(repo, args.reference, "PBC3.py", "baseline_pbc")
        versions = [("PBC3.1", baseline.PBC3, None), ("PBC3.1.2", PBC3, None)]

    model = repo / "patch_policy.npz"
    raw = model.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == CHECKPOINT
    configs = {p: getattr(PBC3Config, p)(learned_filler_model_path=str(model)) for p in PRESETS}
    assert all(c.learned_filler_enabled for c in configs.values())
    paths = sorted(p for p in dataset.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"})
    assert paths
    affinity = None
    if args.hosted and hasattr(os, "sched_getaffinity"):
        affinity = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {affinity})
    cpu_info = Path("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[1].strip() for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")), None) if cpu_info.exists() else os.environ.get("PBC_BENCHMARK_CPU")
    env = dict(cpu=cpu, affinity=affinity, platform=platform.platform(), python=sys.version, numpy=np.__version__,
               pillow=pillow_version, numba=numba.__version__, checkpoint=CHECKPOINT, model=str(model),
               baseline=args.reference if args.hosted else git(repo, "rev-parse", args.reference).decode().strip(),
               head="8245f239f22fa0bcbadb884557ee373b85fdfb78" if args.github_release else
               None if args.hosted else git(repo, "rev-parse", "HEAD").decode().strip(),
               trials=args.trials, alternative_trials=args.alternative_trials,
               threads={k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
               images={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
               warmup="preload_numba and one encode/decode per codec and preset on first dataset image",
               configs={p: asdict(c) for p, c in configs.items()})
    environment = "alternatives-environment.json" if args.only_alternatives else "environment.json"
    (args.output / environment).write_text(json.dumps(env, indent=2))
    os.chdir(repo)
    if not args.only_alternatives:
        if args.space:
            preload_numba(str(model))
        else:
            preload_numba()

    def activate(grids):
        if grids is not None:
            stream.write_grid, stream.read_grid = grids

    def load(path):
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB")

    def row(path, image, arr, name, preset, trial, enc, dec, data, reconstructed):
        pixels = image.width * image.height
        mse = benchmark._mse(arr, np.asarray(reconstructed.convert("RGB").resize(image.size)))
        return dict(image=path.name, width=image.width, height=image.height, codec=name,
                    preset=preset, trial=trial + 1, encode_ms=enc / 1e6, decode_ms=dec / 1e6,
                    bytes=len(data), bpp=len(data) * 8 / pixels, ratio=pixels * 3 / len(data),
                    mse=mse, psnr=benchmark._psnr(mse),
                    stream_sha256=hashlib.sha256(data).hexdigest(),
                    pixel_sha256=hashlib.sha256(reconstructed.tobytes()).hexdigest())

    warm = load(paths[0])
    if not args.only_alternatives:
        for _, codec, grids in versions:
            activate(grids)
            for config in configs.values():
                codec.decompress(codec.compress(warm, config=config).data)

        with (args.output / "trials.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, FIELDS)
            writer.writeheader()
            for image_number, path in enumerate(paths):
                image = load(path)
                arr = np.asarray(image)

                for preset_number, (preset, config) in enumerate(configs.items()):
                    expected = None
                    for trial in range(args.trials):
                        order = (image_number + preset_number + trial) % 2
                        for name, codec, grids in versions[::1 if order == 0 else -1]:
                            activate(grids)
                            start = time.perf_counter_ns()
                            result = codec.compress(image, config=config)
                            encoded = time.perf_counter_ns()
                            decoded = codec.decompress(result.data).image
                            finished = time.perf_counter_ns()
                            observed = (result.data, decoded.mode, decoded.size, decoded.tobytes(),
                                        result.image.mode, result.image.size, result.image.tobytes())
                            if expected is None:
                                expected = observed
                            assert expected == observed, (path.name, preset, trial, name)
                            writer.writerow(row(path, image, arr, name, preset, trial, encoded - start,
                                                finished - encoded, result.data, decoded))
                        output.flush()
                print(f"PBC {image_number + 1}/{len(paths)} {path.name}", flush=True)

    if args.alternatives or args.only_alternatives:
        with (args.output / "alternative_trials.csv").open("w", newline="") as output, \
                (args.output / "alternative_errors.csv").open("w", newline="") as failures:
            writer = csv.DictWriter(output, FIELDS)
            writer.writeheader()
            errors = csv.writer(failures)
            errors.writerow(("codec", "preset", "image", "error"))
            for codec, preset, quality in benchmark._jobs(benchmark.CODECS[1:]):
                try:
                    Image.open(io.BytesIO(benchmark._encode_codec_bytes(warm, codec, quality))).load()
                except Exception as error:
                    errors.writerow((codec, preset, paths[0].name, str(error)))
                    continue
                for path in paths:
                    image = load(path)
                    arr = np.asarray(image)
                    for trial in range(args.alternative_trials):
                        start = time.perf_counter_ns()
                        data = benchmark._encode_codec_bytes(image, codec, quality)
                        encoded = time.perf_counter_ns()
                        decoded = Image.open(io.BytesIO(data)).convert("RGB")
                        decoded.load()
                        finished = time.perf_counter_ns()
                        writer.writerow(row(path, image, arr, codec, preset, trial, encoded - start, finished - encoded, data, decoded))
                output.flush()
                print(f"{codec} {preset}", flush=True)


if __name__ == "__main__":
    main()
