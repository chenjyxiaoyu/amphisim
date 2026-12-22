"""Locate and export the first differing sample with its available neighbors."""

import numpy as np


def first_difference(reference, candidate, *, atol=0.0, rtol=0.0):
    """Return the first chronological mismatch on time-aligned recorded fields."""
    if reference.keys() != candidate.keys() or "t" not in reference:
        raise ValueError("comparison requires the same history fields")
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("comparison tolerances must be finite and nonnegative")
    n = min(len(reference["t"]), len(candidate["t"]))
    first = n
    field = None
    for name in ("t", *sorted(reference.keys() - {"t"})):
        a, b = reference[name], candidate[name]
        if a.shape[1:] != b.shape[1:]:
            raise ValueError(f"incompatible field shape: {name}")
        count = min(n, len(a), len(b))
        equal = np.isclose(a[:count], b[:count], atol=atol, rtol=rtol)
        mismatch = np.flatnonzero(~equal.reshape(count, int(np.prod(a.shape[1:]))).all(axis=1))
        if mismatch.size and mismatch[0] < first:
            first, field = int(mismatch[0]), name
    if field is None and len(reference["t"]) == len(candidate["t"]):
        return None
    return difference_window(first, reference=reference, candidate=candidate,
                             channel=field or "sample_count")


def difference_window(index: int, **sources):
    """Provide explicit missing step ranges and reason for each requested stream."""
    channel = sources.pop("channel")
    start, stop = index - 5, index + 6
    windows = {}
    for name, history in sources.items():
        count = len(history.get("t", ()))
        lo, hi = min(count, max(0, start)), min(count, max(0, stop))
        windows[name] = {
            "sample_indices": list(range(lo, hi)),
            "missing_before_start": list(range(start, min(0, stop))),
            "missing_after_end": list(range(max(count, start, 0), stop)),
            "history": {field: values[lo:hi] for field, values in history.items()},
        }
    return {"sample_index": index, "channel": channel, "requested_indices": list(range(start, stop)),
            "streams": windows}
