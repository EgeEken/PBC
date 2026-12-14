"""Registry rate searches, independent of benchmark operating points."""

JPEG_AI_MATCH_RANGE = (1, 400)
TOLERANCE = .02


def match_rate(codec, target, pixels, encode, cancelled=lambda: False):
    if target <= 0 or pixels <= 0:
        raise ValueError("Invalid target bitrate or image size")
    tested = {}
    error = None
    best = None
    status = "nearest_tested"

    def probe(q):
        nonlocal best, error
        if cancelled():
            raise InterruptedError("Comparison cancelled")
        if q in tested:
            return tested[q]
        try:
            data, enc = encode(q)
        except (RuntimeError, ValueError, OSError) as exc:
            if best is None:
                raise
            error = f"{codec} configuration {q}: {exc}"
            return None
        bpp = len(data) * 8 / pixels
        if bpp <= 0:
            raise ValueError("Empty encoded stream")
        tested[q] = bpp
        if best is None or abs(bpp-target) < abs(best["bpp"]-target):
            best = dict(q=q, bpp=bpp, data=data, encode_seconds=enc)
        return bpp

    def close(rate):
        return rate is not None and abs(rate-target) <= target*TOLERANCE

    if codec == "JPEG_AI":
        minimum, maximum = JPEG_AI_MATCH_RANGE
        q = min(maximum, max(minimum, round(target*100)))
        for _ in range(3):
            actual = probe(q)
            if actual is None or close(actual):
                break
            lower = [(r, b) for r, b in tested.items() if b < target]
            upper = [(r, b) for r, b in tested.items() if b > target]
            if lower and upper:
                lo, a = max(lower, key=lambda x: x[1])
                hi, b = min(upper, key=lambda x: x[1])
                new = round(lo+(hi-lo)*(target-a)/(b-a))
                if lo < hi-1:
                    new = min(hi-1, max(lo+1, new))
            else:
                new = round(q*target/actual)
                if new == q:
                    new += 1 if actual < target else -1
            new = min(maximum, max(minimum, new))
            if new in tested:
                break
            q = new
    elif codec in ("PULSE", "VVC"):
        last = 7 if codec == "PULSE" else 63
        quality = (lambda i: i) if codec == "PULSE" else (lambda i: 63-i)
        lo, low = 0, probe(quality(0))
        if low >= target:
            status = "lowest_rate_endpoint"
        elif not close(low):
            # PULSE has only eight levels. VVC brackets progressively so a
            # moderate target does not require an expensive QP0 encode.
            hi = last if codec == "PULSE" else 8
            while True:
                high = probe(quality(hi))
                if high is None or close(high) or high >= target or hi == last:
                    break
                lo, low = hi, high
                hi = min(last, hi*2)
            if high is not None and not close(high):
                if high < target:
                    status = "highest_rate_endpoint"
                else:
                    while hi-lo > 1:
                        span = hi-lo
                        fraction = (target-low)/(high-low) if high > low else .5
                        fraction = min(.75, max(.25, fraction))
                        mid = min(hi-1, max(lo+1, round(lo+span*fraction)))
                        rate = probe(quality(mid))
                        if rate is None or close(rate):
                            break
                        if rate < target:
                            lo, low = mid, rate
                        else:
                            hi, high = mid, rate
    else:
        raise ValueError("Unsupported experimental codec")

    if cancelled():
        raise InterruptedError("Comparison cancelled")
    best["variant"] = ("r" if codec == "JPEG_AI" else "qp") + str(best["q"])
    best["match_status"] = "matched" if close(best["bpp"]) else ("probe_failed" if error else status)
    best["match_error"] = error
    best["match_probes"] = [{"q": q, "bpp": rate} for q, rate in tested.items()]
    return best
