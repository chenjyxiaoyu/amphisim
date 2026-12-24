"""Full-time contact windows for the fixed-speed study."""
from itertools import product
import csv
import numpy as np

from amphisim.validation.contact_control import read_json
from amphisim.validation.shallow_matrix import (evaluate, histories, endpoints, grid, event_windows,
                                                hub_weights, metrics, fixed_corrections, write_csv)


def contact_windows(h,j,b,r):
    t = h["t"]
    windows = event_windows(h,j,b)
    points = h["disk_point_clearance_m"][:,j]
    wet = (points<0).sum(axis=1)
    dry = points.min(axis=1)>=b
    deep = points.max(axis=1)<=-r
    for label,mask in (("first_wet",(wet[1:]>0)&(wet[:-1]==0)),
                       ("last_wet",(wet[1:]==0)&(wet[:-1]>0)),
                       ("release",dry[1:]&~dry[:-1]),("soft_return",~dry[1:]&dry[:-1]),
                       ("deep",deep[1:]&~deep[:-1])):
        for i in np.flatnonzero(mask)+1:
            windows[f"{label}/{i}"] = (t[i]-.1,t[i]+.1)
    for name,(start,stop) in list(windows.items()):
        if name.startswith("dry/"):
            mask = (t>=start)&(t<stop)&(np.diff(h["rpm"][:,j],prepend=h["rpm"][0,j])>0)
            if mask.any():
                windows["accelerating/"+name] = (t[mask][0],stop)
    return windows


def measure(t,y,start,stop):
    lo,hi = np.searchsorted(t,[start,stop])
    if lo>=hi:
        return dict(peak=None,peak_s=None,impulse=None,abs_impulse=None,trapezoid=None,
                    duration=0,jump=None,left=None,right=None)
    span = slice(max(lo-1,0),min(hi+1,len(t)))
    result = metrics(t[span],y[span],start,stop)
    i = int(np.searchsorted(t,result["peak_s"]))
    return dict(result,duration=min(stop,t[-1])-max(start,t[0]),
                jump=np.max(abs(np.diff(y[lo:hi])),initial=0.),
                left=y[i-1] if i else None,right=y[i+1] if i+1<len(t) else None)


def scan(frozen,out):
    maxima = {}
    with (out/"contact-windows.csv").open("w") as stream:
        writer = None
        for name,model,h,_ in histories(frozen):
            t = h["t"]
            air,contrast = endpoints(h)
            b = model.propeller_map.params.band_m
            r = model.wet_step.grid.radius_m
            windows = [contact_windows(h,j,b,r) for j in range(4)]
            dry = h["disk_point_clearance_m"].min(axis=-1)>=b
            init = None if name=="H15" else read_json(frozen/name/"initial.json")["state"]["medium"]["weights"]
            for p,m in [*product(grid(),(0.,1.)),(("hub_curve",1.,0.),1.)]:
                if p[0]=="hub_curve":
                    used = hub_weights(model,h)
                else:
                    used = evaluate(model,h,p,m,initial=init)[3]
                    if np.any(used[dry]):
                        raise ValueError("dry contact")
                direct = contrast*used
                parts = dict(direct=direct,residual=direct*dry[...,None])
                if name!="H15":
                    near,film = fixed_corrections(model,h,used,air)
                    parts.update(air=air,near=near,film=film,total=air+direct+(near+film))
                for j in range(4):
                    for label,(start,stop) in windows[j].items():
                        for kind,values in parts.items():
                            for k,c in enumerate("TQ"):
                                row = dict(history=name,law=p[0],depth=p[1],shallow=p[2],memory=m,
                                    rotor=f"M{j+1}",channel=c,kind=kind,window=label,start=start,stop=stop,
                                    **measure(t,values[:,j,k],start,stop))
                                if writer is None:
                                    writer = csv.DictWriter(stream,fieldnames=list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                                for metric in ("peak","impulse","jump"):
                                    if row[metric] is None:
                                        continue
                                    group = name,j,c,kind,label.split("/")[0],metric
                                    best = maxima.setdefault(group,[])
                                    if best and abs(row[metric])>abs(best[0][metric]):
                                        best.clear()
                                    if not best or abs(row[metric])==abs(best[0][metric]):
                                        best.append(dict(row,metric=metric))
    write_csv(out/"extrema.csv",[row for rows in maxima.values() for row in rows])
