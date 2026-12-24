"""Precompute mandatory levels in reverse order alongside an existing forward run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
import shutil

from amphisim.validation.recovery_staged import DEST,OUT,Pair,collect,levels,read_json,source_identity


def prefetch(job):
    case,identity = job
    target = DEST/case.label
    if target.exists():
        return
    while True:
        available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        if shutil.disk_usage(DEST).free < 10*2**30:
            raise OSError("insufficient free space")
        if available > 5*1024**2:
            break
        sleep(20)
    start = monotonic()
    with TemporaryDirectory(dir=OUT) as tmp:
        staging = Path(tmp)
        collect(case,identity,destination=staging)
        if target.exists():
            return
        try:
            (staging/case.label).rename(target)
        except OSError:
            if not target.exists():
                raise
            return
    print("cached",case.label,round(monotonic()-start,2),flush=True)


def main(workers):
    plan = read_json(DEST/"plan.json")
    identity = {k:v for k,v in source_identity()["files"].items()
                if not k.startswith("amphisim/validation/")}
    if identity!=plan["identity"]:
        raise ValueError("model or input changed")
    jobs = [(v,identity) for spec in reversed(plan["base"])
            for v in levels(Pair(**spec))[:2] if not (DEST/v.label).exists()]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(prefetch,jobs))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    main(parser.parse_args().workers)
