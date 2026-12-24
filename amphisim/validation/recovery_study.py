"""Run the supplemental study in an isolated archive batch."""
import argparse
from pathlib import Path

from amphisim.validation.recovery_sources import freeze
from amphisim.validation.recovery_motion import scan
from amphisim.validation.recovery_drive import replay
from amphisim.validation.recovery_archive import rebuild
from amphisim.validation.recovery_open import run_open, compare_open
from amphisim.validation.shallow_refine import refine
from amphisim.validation.recovery_resolution import resolution
from amphisim.validation.recovery_report import report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    if Path(args.batch).name!=args.batch or args.batch in ("",".",".."):
        parser.error("batch must be a new child directory")
    root = Path("runs/shallow-recovery")
    out = root/args.batch
    out.mkdir()
    for i in range(1,8):
        (out/f"R{i:02}").mkdir()
    freeze(root,out)
    scan(root/"R01",out/"R03")
    replay(root,out/"R04")
    rebuild(root/"R05",out/"R05")
    run_open(out/"R06/open")
    compare_open(out/"R06/open")
    refine(root,out/"R06",args.workers,args.pilot)
    resolution(root,out/"R06")
    report(root,out)


if __name__=="__main__":
    main()

