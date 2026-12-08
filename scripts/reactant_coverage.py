#!/usr/bin/env python3
"""Proposal #42: diagnostic reactant coverage, with explicit synthetic controls.

Run from repository root: python scripts/reactant_coverage.py --bootstrap 100
No simulation input is modified. All energies are kcal/mol, coordinates Angstrom.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import time

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp, ndtr
import pmf

KT = pmf.KB * 300
ROOT = Path(__file__).resolve().parents[1]
LOWERS = [-2.5, -4.0, -4.5, -4.8]


def toy_F(x, sigma):
    """Two deliberately synthetic reactant wells, not a fit to either phase."""
    x = np.asarray(x)
    u = np.stack([0.5*((x+3.6517)/sigma)**2,
                  0.703/KT + 0.5*((x+2.1105)/0.25)**2])
    return -KT*logsumexp(-u, axis=0)


def toy_Z(lo, hi, sigma):
    return math.sqrt(2*math.pi)*(sigma*(ndtr((hi+3.6517)/sigma)-ndtr((lo+3.6517)/sigma))
           + math.exp(-0.703/KT)*0.25*(ndtr((hi+2.1105)/0.25)-ndtr((lo+2.1105)/0.25)))


def normalized_basin_F(x, F, kT=KT, length_A=1.0):
    """Uniform-bin density PMF integral divided by explicit reference length."""
    x, F = np.asarray(x), np.asarray(F)
    if len(x)<2 or length_A <= 0 or not np.isfinite(F).all():
        raise ValueError('Need a finite, fully sampled basin and positive reference length')
    dx = np.diff(x)
    if not np.allclose(dx, dx[0]):
        raise ValueError('Uniform bins required')
    return float(-kT*(logsumexp(-F/kT) + math.log(dx[0]/length_A)))


def edge_diagnostic(x, F, lower, upper=-1.0, band_A=0.2, kT=KT):
    """Descriptive closure screen, not proof of complete conformational coverage.

    The edge band is inside the first umbrella centre, not the rare sample tail.
    Compare its density-averaged F with the reactant minimum on [lower, upper].
    Bootstrap this *difference*, preserving covariance and the arbitrary PMF zero.
    """
    x, F = np.asarray(x), np.asarray(F)
    r = (x >= lower) & (x <= upper)
    e = r & (x < lower+band_A)
    if not r.any() or not e.any() or not np.isfinite(F[r]).all():
        return {'resolved': False}
    ids = np.flatnonzero(r)
    i = ids[np.argmin(F[r])]
    edge_F = -kT*(logsumexp(-F[e]/kT)-math.log(e.sum()))
    rise = float(edge_F-F[i])
    margin = float(x[i]-lower)
    return {'resolved': True, 'minimum_rc_A': float(x[i]),
            'minimum_margin_A': margin, 'edge_rise_kcal_mol': rise,
            'point_screen_pass': bool(margin >= 0.3 and rise >= 3*kT)}


def read_b1():
    rc, win = [], []
    with (ROOT/'data/b1/gas.extxyz').open() as f:
        while True:
            line=f.readline()
            if not line: break
            n=int(line)
            fields=dict(t.split('=',1) for t in shlex.split(f.readline()) if '=' in t)
            rc.append(float(fields['rc'])); win.append(int(fields['window_id']))
            for _ in range(n): f.readline()
    return np.array(rc), np.array(win)


def run(out, n_boot):
    started=time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    rcmeta=json.loads((ROOT/'system/rc.json').read_text())['umbrella']
    results={'temperature_K':300, 'kT_kcal_mol':KT,
        'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'input_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
                       ['system/rc.json','system/energies.json','data/b1/gas.extxyz','scripts/pmf.py']},
        'synthetic':[], 'overlap':[], 'synthetic_wham':[]}
    for k in [100.,50.]:
        sig=math.sqrt(KT/k)
        for spacing in [.1,.2,.25]:
            results['overlap'].append({'k_harmonic_kcal_mol_A2':k,'k_amber_kcal_mol_A2':k/2,
                'spacing_A':spacing,'flat_pmf_sigma_A':sig,
                'gaussian_overlap_coefficient':float(2*ndtr(-spacing/(2*sig)))})
    for name,sigma in [('narrow_control',.30),('broad_stress_control',.55)]:
        fullZ=toy_Z(-8.,-1.,sigma)
        fullx=np.linspace(-8.,-1.,70001)
        fullmin=float(toy_F(fullx,sigma).min())
        for lo in LOWERS:
            x=np.linspace(lo,-1.,10001)
            F=toy_F(x,sigma); z=toy_Z(lo,-1.,sigma)
            results['synthetic'].append({'case':name,'sigma_extended_A':sigma,'lower_A':lo,
                'retained_reactant_probability':z/fullZ,
                'missing_probability':1-z/fullZ,
                'minimum_rc_A':float(x[np.argmin(F)]),
                'minimum_reference_barrier_underestimate_kcal_mol':float(F.min()-fullmin),
                'basin_reference_barrier_underestimate_kcal_mol':float(KT*math.log(fullZ/z)),
                'quadrature_minus_cdf_A':float(quad(lambda t:math.exp(-float(toy_F(t,sigma))/KT),lo,-1.,epsabs=1e-11)[0]-z),
                'diagnostic':edge_diagnostic(x,F,lo)})
        for lo in [-2.5,-4.8]:
            rng=np.random.default_rng(42)
            centers=np.round(np.arange(lo,-1.09,.1),8)
            fine=np.linspace(-6.,-.5,11001)
            samples=[]; windows=[]
            for i,c in enumerate(centers):
                u=toy_F(fine,sigma)+50*(fine-c)**2
                prob=np.exp(-(u-u.min())/KT); prob/=prob.sum()
                samples.append(rng.choice(fine,3000,p=prob)); windows.append(np.full(3000,i))
            edges=np.linspace(lo,-1.,round((-1.-lo)/.025)+1)
            x,F,_=pmf.wham(np.concatenate(samples),np.concatenate(windows),centers,100,KT,edges)
            exact=toy_F(x,sigma)
            anchor=np.abs(x+2.1105)<.1
            F=F-np.mean(F[anchor]-exact[anchor])
            rms=float(np.sqrt(np.mean((F-exact)**2)))
            basin_error=normalized_basin_F(x,F)-normalized_basin_F(x,exact)
            if rms > .15 or abs(basin_error) > .15:
                raise RuntimeError('Synthetic WHAM did not recover the known profile within 0.15 kcal/mol')
            results['synthetic_wham'].append({'case':name,'lower_A':lo,'n_per_window':3000,
                'seed':42,'profile_rmse_kcal_mol':rms,'basin_F_error_kcal_mol':basin_error,
                'note':'Independent biased draws; truncated histogram support. Not MD kinetics.'})
    rc,window=read_b1()
    centers=np.array(rcmeta['centers']); k=rcmeta['force_constant']['k_harmonic']
    edges=pmf.edges_for(rc)
    x,F,_=pmf.wham(rc,window,centers,k,KT,edges)
    diag=edge_diagnostic(x,F,float(centers[0]))
    rng=np.random.default_rng(142)
    groups=[np.flatnonzero(window==i) for i in range(len(centers))]
    rises=[]; bars=[]; mins=[]; profiles=[]
    for b in range(n_boot):
        pick=np.concatenate([rng.choice(g,len(g)) for g in groups])
        xb,Fb,_=pmf.wham(rc[pick],window[pick],centers,k,KT,edges)
        db=edge_diagnostic(xb,Fb,float(centers[0]))
        if db['resolved']:
            rises.append(db['edge_rise_kcal_mol']); mins.append(db['minimum_rc_A'])
        bars.append(pmf.barrier(xb,Fb)[0])
        # Match zero using same fixed reactant anchor band in each resample.
        anchor=(x>=-2.4)&(x<=-2.1)
        profiles.append(Fb-np.mean(Fb[anchor]))
        print(f'real-data bootstrap {b+1}/{n_boot}',flush=True)
    realbar=pmf.barrier(x,F)
    near=(x<realbar[1])&np.isfinite(F)
    observed_min=float(x[np.flatnonzero(near)[np.argmin(F[near])]])
    results['b1_gas']={'n_candidates':len(rc),'selected_filter_used':False,
        'observed_rc_range_A':[float(rc.min()),float(rc.max())],
        'histogram_bin_width_A':float(x[1]-x[0]),'bootstrap_seed':142,'n_bootstrap':n_boot,
        'minimum_over_all_observed_reactant_bins_A':observed_min,
        'barrier_kcal_mol':float(realbar[0]),'ts_rc_A':float(realbar[1]),
        'barrier_bootstrap_sd_kcal_mol':float(np.nanstd(bars,ddof=1)),
        'n_valid_barrier_bootstrap':int(np.isfinite(bars).sum()),
        'edge_diagnostic':diag,'n_valid_edge_bootstrap':len(rises),
        'edge_rise_bootstrap_95_percentile_interval_kcal_mol':np.percentile(rises,[2.5,97.5]).tolist(),
        'bootstrap_minimum_rc_range_A':[min(mins),max(mins)],
        'limitation':'Capped decorrelated B1 candidates, DFTB2 only. Conditional bootstrap excludes systematic, model and hidden-mode errors.'}
    results['elapsed_wall_seconds']=time.perf_counter()-started
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    anchor=(x>=-2.4)&(x<=-2.1); Frel=F-np.mean(F[anchor])
    # Conservatively leave SD unavailable if any resample has an empty bin.
    # Do not silently drop unresolved replicates to shrink the uncertainty.
    with np.errstate(invalid='ignore'):
        sd=np.std(profiles,axis=0,ddof=1)
    np.savetxt(out/'b1_gas_pmf.csv',np.column_stack([x,Frel,sd]),delimiter=',',
               header='rc_A,F_relative_to_reactant_anchor_kcal_mol,bootstrap_sd_kcal_mol',comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,3.7))
    for name,sig,color in [('Narrow control',.3,'#176789'),('Broad stress control',.55,'#b65f32')]:
        q=np.linspace(-5.5,-1.,1000)
        axs[0].plot(q,toy_F(q,sig),label=name,color=color)
    axs[0].axvline(-2.5,ls='--',color='black',label='Current first centre')
    axs[0].set(xlabel='Reaction coordinate (Å)',ylabel='Synthetic PMF (kcal/mol)',ylim=(-.1,5))
    axs[0].legend(fontsize=8);axs[0].set_title('Synthetic controls')
    for name,color in [('narrow_control','#176789'),('broad_stress_control','#b65f32')]:
        rows=[r for r in results['synthetic'] if r['case']==name]
        axs[1].plot([r['lower_A'] for r in rows],[100*r['missing_probability'] for r in rows],'o-',color=color)
    axs[1].set(xlabel='Analysis lower boundary (Å)',ylabel='Missing reactant probability (%)',title='An interior minimum is insufficient')
    axs[2].plot(x,Frel,color='#176789');axs[2].fill_between(x,Frel-sd,Frel+sd,color='#176789',alpha=.2)
    axs[2].axvline(-2.5,ls='--',color='black')
    axs[2].set(xlim=(-2.75,-1.8),ylim=(-.8,1.5),xlabel='Reaction coordinate (Å)',
               ylabel='Relative PMF (kcal/mol)',title='Real B1 gas: open left plateau')
    fig.tight_layout();fig.savefig(out/'coverage.png',dpi=180);plt.close(fig)
    print(json.dumps(results['b1_gas'],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'validation/reactant_coverage')
    p.add_argument('--bootstrap',type=int,default=100)
    a=p.parse_args()
    if a.bootstrap<2: p.error('--bootstrap must be at least 2')
    run(a.out,a.bootstrap)
