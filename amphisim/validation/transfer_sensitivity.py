"""Post-lock uncertainty probes. Never tune on reserve-speed scores."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,sosfilt
from amphisim.propeller.hub_curve import density_target
from .rotor_transfer import ROOT,OUT,PIN,G,rows,trial,coordinate,verify,read,sha256,save,model
from .film_platform import impact
from .surface_transfer import check_signal


def bandwidth():
    folder = ROOT/'R20'
    path = folder/'external-curves.json'
    verify(read(folder/'holdout.json')['candidate'],sha256(path))
    verify(PIN,sha256(OUT/'partitions.csv'))
    curves = read(path)
    curve = model(dict(arm='')).wet_step.curve
    rpm_filter,force_filter = [butter(2,hz,fs=400,output='sos') for hz in (10,20)]
    for r in rows(OUT/'partitions.csv'):
        for m,data in trial(r):
            if data is None:
                continue
            t,z,n,y,valid,u = data
            R,d = m['R'],m['direction']
            f = curves[d+m['channel']]
            x = coordinate(z,d,m['Fr'])
            mask = valid & (x>=f['x'][0]) & (x<=f['x'][-1])
            candidate = np.interp(x,f['x'],f['y'])
            if d=='WA':
                targets = curve.target(z*R,m['water_rpm'],radius_m=R,gravity_mps2=G,
                                       band_m=.005,strategy='linear')[0]
                original = targets[:,int(m['channel']=='sensorQ')]
            else:
                original = density_target(z*R,R,.005,1.225,1000.)[0]
            # Both endpoint coefficients inferred at their own reference speeds.
            # No inertial or torque-sensor bias correction is identifiable.
            for mode,rpm in [('as_recorded',n),('extra10',sosfiltfilt(rpm_filter,n)),
                             ('causal10',sosfilt(rpm_filter,n))]:
                wet = m['wet']*(rpm/m['water_rpm'])**2
                dry = m['dry']*(rpm/m['air_rpm'])**2
                for law,w in [('original',original),('development',candidate)]:
                    predicted = wet*w+dry*(1-w)
                    for method,filtered in [('raw',predicted),('matched20',sosfiltfilt(force_filter,predicted)),
                                            ('causal20',sosfilt(force_filter,predicted))]:
                        err = filtered-y
                        duration = np.diff(t)*(mask[1:]&mask[:-1])
                        yield dict(key=m['key'],split=m['split'],direction=d,channel=m['channel'],
                            law=law,rpm=mode,force=method,n=mask.sum(),bias=err[mask].mean(),
                            rmse=np.sqrt(np.mean(err[mask]**2)),impulse=duration@err[:-1])


def impact_limits():
    m = model(dict(arm=''))
    for dt in (.001,.0005,.00025):
        for wet in (False,True):
            traces = []
            list(impact(m,1.,.25,dt,wet,transport_trace=traces))
            for carry in (False,True):
                base,growth = [np.array([r[int(carry),flag] for r in traces]) for flag in (False,True)]
                support = np.array([r['contact'] for r in traces])
                extra = growth-base
                mean = extra[support].mean(0)
                # Uniform redistribution over partial wetting. Replace growth, never add to it.
                substitute = base+mean
                check_signal('redistribution',substitute[support].sum(0)*dt,growth[support].sum(0)*dt)
                for mode,values in [('off',base),('growth',growth),('uniform',substitute)]:
                    data = values[support]
                    yield dict(dt=dt,wet=wet,carry=carry,mode=mode,peak_N=data[:,0].max(),
                               impulse_Ns=data[:,0].sum()*dt,peak_Nm=abs(data[:,1:]).max(0).tolist(),
                               moment_Nms=(data[:,1:].sum(0)*dt).tolist())


if __name__=='__main__':
    save(ROOT/'R20/bandwidth.csv',list(bandwidth()))
    save(ROOT/'R23/exclusive-impact.csv',list(impact_limits()))
