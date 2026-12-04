"""Run from repository root: python -m src.evaluation.e06b_report_results
Uses existing E06B saved predictions; does not train or change them.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.physics.gravity_forward import calculate_gravity, OBS_X, OBS_Y

DEFAULT = {'compact':'sample_000016','multiple':'sample_000009',
           'dipping':'sample_000032','salt_dome':'sample_000001'}
LABELS = {'compact':'A - Single compact body','multiple':'B - Multiple compact bodies',
          'dipping':'C - Dipping elongated body','salt_dome':'D - Salt-dome analogue'}

def metrics(obs, pred):
    r = obs-pred
    norm = float(np.linalg.norm(r))
    denom = float(np.linalg.norm(obs))
    return dict(n_observations=r.size, phi_d_mgal2=norm**2,
                sqrt_phi_d_mgal=norm, relative_misfit_pct=100*norm/denom if denom else float('nan'),
                rmse_mgal=float(np.sqrt(np.mean(r**2))),
                mae_mgal=float(np.mean(abs(r))), mean_residual_mgal=float(np.mean(r)))

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def plot(obs,pred,row,dest):
    residual=obs-pred
    scale=max(abs(obs).max(),abs(pred).max(),1e-12)
    rscale=max(abs(residual).max(),1e-12)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    dx=OBS_X[1]-OBS_X[0]; dy=OBS_Y[1]-OBS_Y[0]
    extent=[OBS_X[0]-dx/2,OBS_X[-1]+dx/2,OBS_Y[0]-dy/2,OBS_Y[-1]+dy/2]
    for ax,arr,title,lim in zip(axes,[obs,pred,residual],['Observed gravity','Predicted gravity','Residual (observed - predicted)'],[scale,scale,rscale]):
        im=ax.imshow(arr,origin='lower',extent=extent,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
        ax.set(title=title,xlabel='Easting (m)',ylabel='Northing (m)',xlim=(OBS_X[0],OBS_X[-1]),ylim=(OBS_Y[0],OBS_Y[-1]))
        fig.colorbar(im,ax=ax,shrink=.75,label='mGal')
    fig.suptitle(f"{LABELS[row['geometry']]} | {row['sample']}\n"+rf"$\sqrt{{\phi_d}}$ = {row['sqrt_phi_d_mgal']:.4g} mGal; relative misfit = {row['relative_misfit_pct']:.2f}%; RMSE = {row['rmse_mgal']:.4g} mGal")
    fig.savefig(dest,dpi=300,bbox_inches='tight'); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions-root',type=Path,default=Path('outputs/ml/predict/E06B'))
    p.add_argument('--output',type=Path,default=Path('outputs/ml/predict/E06B/report_revision'))
    for g,s in DEFAULT.items(): p.add_argument('--'+g.replace('_','-'),default=s)
    args=p.parse_args()
    chosen={g:getattr(args,g) for g in DEFAULT}
    paths=sorted(args.predictions_root.glob('**/predictions/test/*.npz'))
    if not paths: raise FileNotFoundError('No E06B test predictions found')
    index={}
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            g=str(f['geometry'].item()).lower() if 'geometry' in f else path.parent.parent.parent.name
        key=(g,path.stem)
        if key in index: raise ValueError(f'Duplicate prediction: {key}')
        index[key]=path
    counts={g:sum(k[0]==g for k in index) for g in DEFAULT}
    if len(index)!=100 or any(n!=25 for n in counts.values()): raise ValueError(f'Expected 100 E06B test predictions, 25 per category; found {len(index)}, {counts}')
    for g,s in chosen.items():
        if (g,s) not in index: raise ValueError(f'Representative {(g,s)} not found. Available: {[k[1] for k in index if k[0]==g]}')
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]; reps=[]
    for (g,s),path in index.items():
        with np.load(path,allow_pickle=False) as f:
            obs=np.asarray(f['gravity'],dtype=float).squeeze(); density=np.asarray(f['prediction'],dtype=float).squeeze()
            for key,expected in [('dx_m',10),('dy_m',10),('dz_m',10),('observation_height_m',0),('noise_percent',0)]:
                if key in f and not np.isclose(float(f[key].item()),expected): raise ValueError(f'{path}: unexpected {key}')
            if 'observation_component' in f and str(f['observation_component'].item()).lower()!='gz': raise ValueError(f'{path}: expected Gz')
        if obs.shape!=(81,81) or density.shape!=(24,64,64) or not np.isfinite(obs).all() or not np.isfinite(density).all(): raise ValueError(f'Invalid sample {path}')
        pred=calculate_gravity(density,component='gz')
        row=dict(geometry=g,sample=s,**metrics(obs,pred)); rows.append(row)
        if chosen[g]==s:
            reps.append(row); plot(obs,pred,row,args.output/f'{g}_{s}_gravity.png')
            np.savez_compressed(args.output/f'{g}_{s}_gravity.npz',observed=obs,predicted=pred,residual=obs-pred)
        print(f'{len(rows)}/100 {g} {s}: RMSE={row["rmse_mgal"]:.6g}',flush=True)
    write_csv(args.output/'gravity_metrics_per_sample.csv',rows)
    write_csv(args.output/'representative_metrics.csv',reps)
    summary=[]
    for g in [*DEFAULT,'overall']:
        group=[r for r in rows if r['geometry']==g or g=='overall']
        result=dict(geometry=g,n_samples=len(group))
        for key in ['sqrt_phi_d_mgal','relative_misfit_pct','rmse_mgal','mae_mgal','mean_residual_mgal']:
            v=np.array([r[key] for r in group]); v=v[np.isfinite(v)]
            result['mean_'+key]=float(v.mean()) if len(v) else float('nan')
            result['std_'+key]=float(v.std()) if len(v) else float('nan')
        result['pooled_sqrt_phi_d_mgal']=float(np.sqrt(sum(r['phi_d_mgal2'] for r in group)))
        result['pooled_rmse_mgal']=result['pooled_sqrt_phi_d_mgal']/np.sqrt(sum(r['n_observations'] for r in group))
        summary.append(result)
    write_csv(args.output/'gravity_metrics_by_geometry.csv',summary)
    print(f'Saved report outputs to {args.output}')

if __name__=='__main__': main()
