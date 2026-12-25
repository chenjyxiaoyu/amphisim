"""Offline inspection of the specific UVA Dataverse v1 files. No simulation imports."""
from pathlib import Path
from itertools import groupby
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np
import csv
import hashlib
import math

PAPER = Path("../paper")
ROOT = PAPER / "data"
G = 9.80665
FORCE = "AllTrialsForceData"
DEPTH = "VortexContactDepth"
# Table 1. Rounded radii in millimetres. Sheet numbers differ across workbooks.
ROTORS = {1: (51, 3, 1), 2: (64, 3, 2), 3: (76, 3, 4),
          4: (52, 2, 5), 5: (76, 2, 7), 6: (64, 4, 8)}
EXPECTED = {FORCE: "8ea8f628312eb272c945e05d043970d1",
            DEPTH: "361dff69cdbb55fdc757147f618225f2"}


def input_file(name):
    path = ROOT / f"CombinedCSVs_{name}.xlsx"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != EXPECTED[name]:
            raise ValueError(f"Unexpected version of {path.name}")
    return path


def read_rows(path, sheet, rotor, width):
    """Stream the pinned workbooks. Resolve shared strings including numeric cells."""
    with ZipFile(path) as book:
        names = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        if not names[sheet-1].get("name").startswith(f"Rotor{rotor}_"):
            raise ValueError("Rotor mismatch")
        strings = ["".join(cell.itertext()) for cell in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        with book.open(f"xl/worksheets/sheet{sheet}.xml") as xml:
            for _, row in ET.iterparse(xml):
                if not row.tag.endswith("}row"):
                    continue
                line = int(row.get("r"))
                values = []
                for i, cell in enumerate(row):
                    if cell.get("r") != f"{chr(65+i)}{line}":
                        raise ValueError(f"Missing column in row {line}")
                    val = cell.findtext("{*}v")
                    values.append(strings[int(val)] if cell.get("t") == "s" else val)
                row.clear()
                if len(values) != width:
                    raise ValueError(f"Bad width at row {line}")
                if line > 1 or (rotor == 4 and width == 9):
                    yield line, values


def critical_depth(out):
    path = input_file(DEPTH)
    with (out / "contact-depth.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow("rotor,sheet,row,radius_mm,blades,level_raw,speed_mm_s,z_D,rpm_signed,z_R,Fr_proxy".split(","))
        for rotor, (radius, blades, sheet) in ROTORS.items():
            pairs = []
            for line, values in read_rows(path, sheet, rotor, 4):
                level, speed, depth, rpm = map(float, values)
                fr = abs(rpm) / 60 * math.sqrt(radius / 1000 / G)
                pairs.append((fr, 2 * depth))
                w.writerow([rotor, sheet, line, radius, blades, level, speed, depth, rpm, 2*depth, round(fr, 9)])
            slope = sum(x*y for x, y in pairs) / sum(x*x for x, _ in pairs)
            print(f"Rotor {rotor}: {len(pairs)} depth rows, diagnostic slope {slope:.5f}")


def longest_clock_segment(times):
    """Indices are inclusive. No sorting, gap filling or index-based clock repair."""
    cuts = [0]
    for i in range(1, len(times)):
        if abs(times[i] - times[i-1] - .0025) > .000100001:
            cuts.append(i)
    cuts.append(len(times))
    segments = [(a, b-1) for a, b in zip(cuts, cuts[1:])]
    return max(segments, key=lambda s: s[1] - s[0]), len(segments) - 1




def validate(z, zr, spin, rotor):
    if rotor not in (2,5) or not np.isfinite([z,zr,spin]).all():
        raise ValueError("invalid rotor or sample")
    if zr != 2*z or spin*(1 if rotor == 5 else -1) <= 0:
        raise ValueError("depth conversion or signed rpm")


def extract(out):
    critical_depth(out)
    path = input_file(FORCE)
    seen = set()
    with (out/'trial-audit.csv').open('x') as stream:
        w = csv.writer(stream)
        w.writerow('rotor trial speed level direction start end first last gaps count split sha256 speed_actual rpm torque lift_min lift_max drift candidate_rows'.split())
        for rotor, sheet in [(2,2),(5,6)]:
            rows = read_rows(path,sheet,rotor,9)
            for key, records in groupby(rows,lambda r:tuple(r[1][5:])):
                trial,speed,level,direction = key
                raw = np.array([(line,*map(float,v[:5])) for line,v in records])
                digest = hashlib.sha256(raw[:,1:].tobytes()).hexdigest()
                if digest in seen or not np.isfinite(raw).all():
                    raise ValueError(key)
                seen.add(digest)
                (i,j), gaps = longest_clock_segment(raw[:,1])
                line,t,z,rpm,lift,q = raw[i:j+1].T
                zr = z*2
                spin = np.median(rpm)
                validate(z[0],zr[0],spin,rotor)
                core = (zr > -1.5)&(zr < 2.5)
                velocity = np.polyfit(t[core],zr[core]*ROTORS[rotor][0],1)[0]
                good = abs(velocity/float(speed)-(1 if direction=='WA' else -1)) < .08
                drift = np.max(abs(np.diff(zr)))
                split = 'source_check' if rotor==2 else ('reserve_speed' if round(float(speed)) in (60,140) else 'development')
                mask = core & good & (abs(rpm)>abs(spin)*.1) & (t>.075)
                chunk = out/f'{rotor}-{int(line[0])}.npz'
                np.savez(chunk,raw=raw,clock=[i,j],z_R=zr,candidate=mask)
                chunk.chmod(0o444)
                w.writerow([rotor,*key,int(raw[0,0]),int(raw[-1,0]),int(line[0]),int(line[-1]),gaps,len(line),split,digest,velocity,spin,np.median(q),lift.min(),lift.max(),drift,mask.sum()])
    rows = read_rows(path,4,4,9)
    header = next(rows)[1]
    with (out/'quarantine.csv').open('x') as stream:
        w = csv.writer(stream)
        w.writerows([['sheet','row','reason'],[5,'all','4a distinct'],[4,'all','repeated headers']])
        for line,v in rows:
            if v == header:
                w.writerow([4,line,'header'])


if __name__ == '__main__':
    out = Path('runs/shallow-recovery/external-v1')
    out.mkdir(exist_ok=False,parents=True)
    extract(out)
