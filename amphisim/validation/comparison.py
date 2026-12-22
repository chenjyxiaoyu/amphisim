"""Export the first difference between two same-model static-water archives."""

import argparse
import json
from pathlib import Path

from amphisim.results.comparison import first_difference
from amphisim.results.reader import open_archive
from amphisim.results.six_dof import json_ready


def compare_archives(reference_path, candidate_path, output_path, *, atol=0.0, rtol=0.0):
    reference = open_archive(reference_path)
    candidate = open_archive(candidate_path)
    digest = reference.config["resolved_config"].get("model_digest")
    if not digest or digest != candidate.config["resolved_config"].get("model_digest"):
        raise ValueError("archive model digests do not match")
    first = reference.config["runtime"].get("first_sample_step", 0)
    if first != candidate.config["runtime"].get("first_sample_step", 0):
        raise ValueError("archive first sample steps do not match")
    a = {name: values for name, values in reference.history.items() if name != "step_t"}
    b = {name: values for name, values in candidate.history.items() if name != "step_t"}
    result = first_difference(a, b, atol=atol, rtol=rtol)
    if result is not None:
        result.update(model_digest=digest, step=first + result["sample_index"],
                      reference_directory=str(reference_path), candidate_directory=str(candidate_path))
    with Path(output_path).open("x", encoding="utf-8") as stream:
        json.dump(json_ready(result), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        result = compare_archives(args.reference, args.candidate, args.output, atol=args.atol, rtol=args.rtol)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
    return int(result is not None)


if __name__ == "__main__":
    raise SystemExit(main())
