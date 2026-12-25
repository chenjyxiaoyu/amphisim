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


def replay_difference(expected, actual, *, rotor_ids=(), quaternion=False):
    """Describe the first differing component using the C05 equivalence tolerances."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    if quaternion and np.dot(expected, actual) < 0:
        actual = -actual
    mismatch = np.flatnonzero(~np.isclose(expected, actual, atol=1e-12, rtol=1e-12))
    if not mismatch.size:
        return None
    index = int(mismatch[0])
    return {
        "component": index, "rotor_id": rotor_ids[index] if rotor_ids else None,
        "expected": float(expected.flat[index]), "actual": float(actual.flat[index]),
        "max_abs_error": float(np.max(abs(expected - actual))),
    }



def diagnostic_difference(expected, actual, path="diagnostics"):
    """Compare a terminal diagnostic tree, keeping discrete fields exact."""
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        children = ((f"{path}.{key}", expected[key], actual[key]) for key in expected)
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        children = ((f"{path}[{i}]", a, b) for i, (a, b) in enumerate(zip(expected, actual, strict=True)))
    else:
        if type(expected) is float and type(actual) is float:
            values = replay_difference(expected, actual)
            return None if values is None else {"field": path, **values}
        if type(expected) is type(actual) and expected == actual:
            return None
        return {"field": path, "expected": expected, "actual": actual}
    for key, a, b in children:
        difference = diagnostic_difference(a, b, key)
        if difference is not None:
            return difference
    return None
