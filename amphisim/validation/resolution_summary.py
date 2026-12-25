"""Keep metric-specific decisions and unresolved comparisons separate."""
from collections import defaultdict
from .resolution_audit import DEST, table, save, write
from .divergence import investigate


def phase_rows():
    groups = defaultdict(list)
    for row in table(DEST/'phase.csv'):
        key = tuple(row[k] for k in ('name','center','rotor','points','offset'))
        groups[key].append(row)
    for key,group in groups.items():
        name,center,rotor,points,offset = key
        if [int(r['index']) for r in group]!=list(range(int(center)-5,int(center)+6)):
            raise ValueError('incomplete phase window')
        ref = groups[name,center,rotor,points,'0']
        for k in 'TQ':
            for metric,limit in [('peak',.05),('impulse',.02)]:
                def value(rows):
                    y = [float(r[k]) for r in rows]
                    return max(y,key=abs) if metric=='peak' else sum(y[:-1])*.001
                yield dict(name=name,center=center,rotor=rotor,points=points,offset=offset,
                           channel=k,metric=metric,**investigate(value(ref),value(group),k,limit))


def summary():
    save(DEST/'phase-metrics.csv',list(phase_rows()))
    result = {}
    for file,flag in [('resolution-by-metric','stable'),('window-metrics','stable'),
                      ('event-matches','resolved'),('phase-metrics','stable'),
                      ('first-difference','position_ok'),('first-difference','tilt_ok')]:
        rows = table(DEST/(file+'.csv'))
        result[file+'_'+flag] = dict(total=len(rows),unresolved=sum(r[flag]=='False' for r in rows))
    result['flips'] = [r for r in table(DEST/'first-difference.csv') if r['mission_flip']=='True']
    write(DEST/'summary.json',result)
    print(result)


if __name__=='__main__':
    summary()
