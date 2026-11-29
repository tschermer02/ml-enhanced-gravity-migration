"""Run from repository root; exports full-model Plotly HTML and rotating GIFs."""
import argparse
import math
from io import BytesIO
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from src.visualization.plotting import _load
from src.visualization.plotly_3d import _domain_edges, _voxel_surface


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='E06B')
    p.add_argument('--prediction-root', type=Path, default=Path('outputs/ml/predict'), help='Directory containing experiment folders')
    p.add_argument('--output-root', type=Path, default=None, help='Optional separate output directory')
    p.add_argument('--samples', nargs='+', type=int, default=[16,9,32,1])
    p.add_argument('--frames', type=int, default=60)
    p.add_argument('--duration', type=float, default=10)
    p.add_argument('--threshold', type=float, default=.1)
    p.add_argument('--migration-threshold', type=float, default=.3)
    p.add_argument('--html-only', action='store_true')
    a = p.parse_args()
    if a.frames < 2 or a.duration <= 0 or a.threshold <= 0 or not 0 < a.migration_threshold < 1:
        p.error('Invalid rendering settings')
    root = a.prediction_root / a.name
    if not root.is_dir():
        p.error(f'Prediction directory not found: {root}')
    found = 0
    for number in a.samples:
        stem = f'sample_{number:06d}'
        paths = sorted(root.glob(f'**/predictions/test/{stem}.npz'))
        if not paths:
            print(f'Not found: {stem} beneath {root}'); continue
        for path in paths:
            found += 1
            truth, mig, pred = _load(path, 'normalized')
            nz,ny,nx = truth.shape
            z,y,x = np.indices(truth.shape)
            coords = dict(x=(x.ravel()+.5)*10,y=(y.ravel()+.5)*10,z=(z.ravel()+.5)*10)
            fig = make_subplots(rows=1,cols=3,specs=[[{'type':'scene'}]*3],subplot_titles=['True density','Normalized migration','Predicted density'],horizontal_spacing=.035)
            for col in (1,2,3):
                fig.add_trace(_domain_edges(nx,ny,nz),row=1,col=col)
            for col,vol in [(1,truth),(3,pred)]:
                for sign,color,label in [(1,'#b2182b','Positive contrast'),(-1,'#2166ac','Negative contrast')]:
                    trace = _voxel_surface(sign*vol >= a.threshold,color=color,name=label)
                    if trace is not None:
                        trace.showlegend = False
                        fig.add_trace(trace,row=1,col=col)
            for sign,color,label in [(1,'#b2182b','Positive migration'),(-1,'#2166ac','Negative migration')]:
                v = sign*mig
                if v.max() <= a.migration_threshold: continue
                fig.add_trace(go.Isosurface(**coords,value=v.ravel(),isomin=a.migration_threshold,isomax=float(v.max()),surface_count=4,opacity=.18,colorscale=[[0,color],[1,color]],showscale=False,showlegend=False,caps=dict(x_show=False,y_show=False,z_show=False),name=label),row=1,col=2)
            scene = dict(xaxis=dict(title='East (m)',range=[0,nx*10]),yaxis=dict(title='North (m)',range=[0,ny*10]),zaxis=dict(title='Depth (m)',range=[nz*10,0]),aspectmode='manual',aspectratio=dict(x=1,y=1,z=nz/max(nx,ny)),camera=dict(eye=dict(x=1.6,y=1.6,z=1.0)))
            fig.update_layout(scene=scene,scene2=scene,scene3=scene,template='plotly_white',font=dict(family='Calibri, Arial, sans-serif',size=19,color='#202020'),paper_bgcolor='white',width=1800,height=700,margin=dict(l=15,r=15,t=85,b=35),title=dict(text=stem,x=.5),showlegend=False)
            fig.update_annotations(font_size=25)
            outdir=path.parent.parent.parent/'figures'/'test'
            if a.output_root is not None:
                outdir = a.output_root / a.name / path.parent.parent.parent.relative_to(root) / 'figures' / 'test'
            outdir.mkdir(parents=True,exist_ok=True)
            out=outdir/f'{stem}_triplet_3d'
            fig.write_html(str(out.with_suffix('.html')),include_plotlyjs=True)
            print('Saved',out.with_suffix('.html'),flush=True)
            if a.html_only: continue
            images=[]
            for i in range(a.frames):
                angle=2*math.pi*i/a.frames
                camera=dict(eye=dict(x=2.05*math.cos(angle),y=2.05*math.sin(angle),z=1.0))
                fig.update_layout(scene_camera=camera,scene2_camera=camera,scene3_camera=camera)
                with Image.open(BytesIO(fig.to_image(format='png',width=1800,height=700,scale=1))) as im:
                    images.append(im.convert('RGB'))
                print(f'{stem}: frame {i+1}/{a.frames}',flush=True)
            images[0].save(out.with_suffix('.gif'),save_all=True,append_images=images[1:],duration=round(a.duration*1000/a.frames),loop=0,disposal=2,optimize=False)
            print('Saved',out.with_suffix('.gif'),flush=True)

    if not found:
        p.error('No matching prediction archives found')

if __name__=='__main__': main()
