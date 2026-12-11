"""Create tables and a figure from the saved #162 results; no WHAM replay."""
import csv
import json
from pathlib import Path
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
METHODS=['ML','cumulant2','bin_exp','weighted_wham']
LABELS={'ML':'ML/MM','cumulant2':'DFT cumulant2','bin_exp':'DFT bin exponential','weighted_wham':'DFT weighted WHAM'}


def load(tag,width=.1):
    return json.loads((HERE/'data'/f'{tag}_b{width:.2f}.json').read_text())


def item(tag,method,bounds=(-4.3,-1.5),width=.1):
    return next(m for m in load(tag,width)['metrics'] if m['method']==method and m['R_A']==list(bounds))


def compare(gas,water,method,bounds=(-4.3,-1.5),width=.1):
    """Independent-phase difference of means; keep paired reference changes paired.

    Multiple replicas: SEM across replicas. Single replica/pool: conditional
    within-source bootstrap SD. No imputation or selective dropping of replicas.
    """
    groups=[]
    for tags in (gas,water):
        entries=[item(t,method,bounds,width) for t in tags]
        if any(m['central'][0] is None for m in entries):
            return None
        values=np.array([m['central'][:3] for m in entries])
        if len(tags)>1:
            variance=values.var(axis=0,ddof=1)/len(tags)
        else:
            variance=np.array([np.nan if s['sd'] is None else s['sd']**2 for s in entries[0]['bootstrap']])
        groups.append((values.mean(axis=0),variance))
    return groups[1][0]-groups[0][0],np.sqrt(groups[1][1]+groups[0][1])


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    baseline_g=[f'baseline_gas_r{r}' for r in range(4)]
    baseline_w=['baseline_water_r0']
    gas=[f'replicas_gas_r{r}' for r in range(3)]
    water=[f'replicas_water_r{r}' for r in range(3)]
    groups=[('Historical #127/#130',baseline_g,baseline_w,['ML','weighted_wham']),
            ('Historical #133, replicas 0–2',gas,water,METHODS),
            ('Historical #133, pooled 0–2',['pooled_gas_012'],['pooled_water_012'],METHODS),
            ('Historical #133, pooled gas 0–3',['pooled_gas_0123'],['pooled_water_012'],METHODS)]
    rows=[]
    for p in sorted((HERE/'data').glob('*.json')):
        d=json.loads(p.read_text())
        for m in d['metrics']:
            c=m['central']
            ml=next(v for v in d['metrics'] if v['method']=='ML' and v['R_A']==m['R_A'])
            paired=m.get('paired_DFT_minus_ML',[{},{}])
            rows.append(dict(dataset=d['dataset'],nominal_width_A=d['requested_width_A'],method=m['method'],
                             R_lower_A=m['R_A'][0],R_upper_A=m['R_A'][1],B_min_kcal_mol=c[0],B_basin_kcal_mol=c[1],
                             shift_kcal_mol=c[2],effective_width_A=c[4],TS_A=c[5],
                             B_min_boot_SD=m['bootstrap'][0]['sd'],B_basin_boot_SD=m['bootstrap'][1]['sd'],
                             paired_shift_boot_SD=m['bootstrap'][2]['sd'],valid=m['bootstrap'][2]['valid'],
                             total=m['bootstrap'][2]['total'],
                             DFT_minus_ML_min_kcal_mol=(c[0]-ml['central'][0]) if c[0] is not None and ml['central'][0] is not None and m['method']!='ML' else None,
                             DFT_minus_ML_basin_kcal_mol=(c[1]-ml['central'][1]) if c[1] is not None and ml['central'][1] is not None and m['method']!='ML' else None,
                             paired_DFT_minus_ML_min_SD=paired[0].get('sd'),
                             paired_DFT_minus_ML_basin_SD=paired[1].get('sd'),
                             paired_DFT_minus_ML_valid=paired[0].get('valid')))
    with (HERE/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for label,g,w,methods in groups:
        for method in methods:
            result=compare(g,w,method)
            if result is None:
                continue
            diff,err=result
            sensitivity=[]
            for bounds in [(-4.4,-2),(-4.4,-1.8),(-4.4,-1.5),(-4.3,-2),(-4.3,-1.8),(-4.3,-1.5),
                           (-4.1,-2),(-4.1,-1.8),(-4.1,-1.5),(-3.9,-2),(-3.9,-1.8),(-3.9,-1.5)]:
                value=compare(g,w,method,bounds)
                if value is not None:
                    sensitivity.append(float(value[0][2]))
            summary.append(dict(dataset=label,method=method,delta_min=diff[0],delta_basin=diff[1],
                                paired_change=diff[2],error_min=err[0],error_basin=err[1],error_change=err[2],
                                sensitivity_min=min(sensitivity),sensitivity_max=max(sensitivity),valid_limits=len(sensitivity)))
    (HERE/'comparisons.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    lines=['| Historical data | Estimator | ΔΔ B_min | ΔΔ B_basin | Paired change | Range over RC limits |',
           '|---|---|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['dataset']} | {LABELS[r['method']]} | {r['delta_min']:+.3f} ± {r['error_min']:.3f} | "
                     f"{r['delta_basin']:+.3f} ± {r['error_basin']:.3f} | {r['paired_change']:+.3f} ± {r['error_change']:.3f} | "
                     f"{r['sensitivity_min']:+.3f} to {r['sensitivity_max']:+.3f} ({r['valid_limits']}/12) |")
    (HERE/'comparison_table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Compare replayed legacy definitions against the original committed results.
    checks=[]
    for r in range(4):
        for width,suffix in ((.1,'010'),(.05,'005')):
            expected=json.loads((ROOT/f'results/gas_v3/summary_r{r}_b{suffix}.json').read_text())
            for method,key in [('ML','ML/MM'),('weighted_wham','DFT/MM')]:
                got=item(f'baseline_gas_r{r}',method,width=width)['legacy_barrier']
                error=abs(got-expected[key]['barrier'])
                assert error<2e-5,(r,width,method,error)
                checks.append(error)
    for phase,indices in [('gas',range(4)),('water',range(3))]:
        for r in indices:
            stem=f'gas_omm_r{r}' if phase=='gas' else f'water_r{r}_merged'
            text=(ROOT/f'results/water_v3_replicas/estimators/{stem}.txt').read_text()
            for method,key in zip(METHODS,['ML/MM','DFT/MM cumulant2','DFT/MM per-bin exp','DFT/MM weighted WHAM']):
                expected=float(re.search(r'barrier '+re.escape(key)+r'\s+(\S+)',text)[1])
                got=item(f'replicas_{phase}_r{r}',method)['legacy_barrier']
                if np.isnan(expected):
                    assert got is None
                else:
                    error=abs(got-expected); assert error<.006,(stem,key,got,expected)
                    checks.append(error)
    for method,expected in [('ML',26.10),('weighted_wham',26.32)]:
        got=item('baseline_water_r0',method)['legacy_barrier']
        assert abs(got-expected)<.006,(method,got,expected)
    print('Historical central-value replay checks passed; max deviation from rounded tables:',max(checks))
    print('\n'.join(lines))
    # Paired shift, not absolute historical solvent-effect claim.
    fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    colors={'gas':'#ca6b36','water':'#287c9c'}
    for phase,tags in [('gas',gas),('water',water)]:
        offset=-.12 if phase=='gas' else .12
        for j,method in enumerate(METHODS):
            vals=np.array([item(t,method)['central'][2] for t in tags])
            axs[0].scatter(np.full(3,j+offset)+np.array([-.03,0,.03]),vals,s=28,color=colors[phase],alpha=.7)
            axs[0].errorbar(j+offset,vals.mean(),yerr=vals.std(ddof=1)/np.sqrt(3),fmt='_',ms=15,
                            capsize=3,color=colors[phase],label=phase if j==0 else None)
    for j,method in enumerate(METHODS):
        diff,err=compare(gas,water,method)
        axs[1].errorbar(j,diff[2],yerr=err[2],fmt='o',capsize=4,color='#524679')
    for ax in axs:
        ax.axhline(0,color='.65',lw=.8);ax.spines[['top','right']].set_visible(False)
        ax.set_xticks(range(4),['ML/MM','Cumulant','Bin exp.','Weighted\nWHAM'])
        ax.set_xlim(-.5,3.5)
    axs[0].set_ylabel('Basin − minimum reference (kcal/mol)')
    axs[0].set_title('Historical #133: each replica');axs[0].legend(frameon=False)
    axs[1].set_ylabel('Change in water − gas (kcal/mol)')
    axs[1].set_title('Paired reference change: mean ± SEM')
    fig.suptitle('Reference definition on the same historical 1D samples\nR = [−4.3, −1.5] Å; L = 1 Å; 300 K',fontsize=11)
    fig.savefig(HERE/'reference_effect.png',dpi=180)
