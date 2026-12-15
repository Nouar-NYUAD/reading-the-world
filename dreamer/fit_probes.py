"""Validation-selected linear ridge probes; Dreamer weights stay frozen."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


def r2(y,p):
    denom=((y-y.mean(0))**2).sum(0)
    return np.divide(denom-((y-p)**2).sum(0),denom,out=np.full(y.shape[1],np.nan),where=denom>1e-9*len(y))


def safe(obj):
    if isinstance(obj,dict):return {k:safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [safe(v) for v in obj]
    if isinstance(obj,np.ndarray):return safe(obj.tolist())
    if isinstance(obj,(np.floating,float)):return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,np.integer):return int(obj)
    return obj


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',required=True);a=p.parse_args()
    root=Path(a.directory);meta=json.loads((root/'extracted.json').read_text());names=meta['state_names']
    train=np.load(root/'train.npz');val=np.load(root/'val.npz')
    X=np.asarray(train['X'],np.float64);Y=np.asarray(train['Y'],np.float64)
    xm,xs=X.mean(0),X.std(0)+1e-6;ym,ys=Y.mean(0),Y.std(0)+1e-6
    active=Y.std(0)>1e-6;assert active.any()
    X=(X-xm)/xs;Y=(Y-ym)/ys
    V=(val['X']-xm)/xs;T=(val['Y']-ym)/ys
    # The dual solve keeps the eigendecomposition at <= ~4k rows rather than
    # decomposing 5,120 latent coordinates once per regularization candidate.
    gram=X@X.T;values,vectors=eigh(gram,check_finite=False,driver='evd')
    values=np.maximum(values,0);projected=vectors.T@Y
    validation_projection=(V@X.T)@vectors
    trials=[]
    for alpha in [.01,.1,1.,10.,100.,1000.]:
        pred=validation_projection@(projected/(values[:,None]+alpha))
        trials.append({'alpha':alpha,'validation_standardized_mse':float(np.mean((pred[:,active]-T[:,active])**2))})
    best=min(trials,key=lambda x:x['validation_standardized_mse'])
    coef=vectors@(projected/(values[:,None]+best['alpha']));weight=X.T@coef
    def predict(x):return (((np.asarray(x,np.float64)-xm)/xs)@weight)*ys+ym
    out={'provenance':meta,'probe':'linear ridge, all Dreamer parameters frozen',
         'selection':{'trials':trials,'chosen':best,'test_or_intervention_scores_used':False},
         'training_examples':len(X),'validation_examples':len(V),'scores':{}}
    predictions={}
    for split in ['train','val','std','rc']:
        z=np.load(root/f'{split}.npz');pred=predict(z['X']);score=r2(z['Y'],pred)
        out['scores'][split]={'examples':len(pred),'r2':dict(zip(names,score)),
            'mean_r2':float(np.nanmean(score)),
            'standardized_rmse':dict(zip(names,np.sqrt(np.mean(((pred-z['Y'])/ys)**2,0))))}
        predictions[split+'_truth']=z['Y'];predictions[split+'_prediction']=pred
        predictions[split+'_episode']=z['episode'];predictions[split+'_index']=z['index']
    pairs=np.load(root/'cf.npz');pa=predict(pairs['XA']);pb=predict(pairs['XB'])
    scale=np.asarray(meta['counterfactual_sd'])
    delta=(pairs['SB']-pairs['SA'])/scale;read_delta=(pb-pa)/scale
    interventions={};paper_rows={}
    for kind in sorted(set(pairs['kind'])):
        mask=pairs['kind']==kind;changed=np.max(np.abs(delta[mask]),0)>.05
        current={};paper={'n':int(mask.sum()),'changed':{},'unchanged':{}}
        for j,name in enumerate(names):
            true=delta[mask,j];read=read_delta[mask,j]
            if changed[j]:
                good=np.abs(true)>.05
                current[name]={'changed':True,'correlation':float(np.corrcoef(true,read)[0,1]) if np.std(true)>1e-10 and np.std(read)>1e-10 else None,
                    'slope':float(np.dot(true,read)/np.dot(true,true)) if np.dot(true,true)>1e-12 else None,
                    'sign_agreement':float(np.mean(np.sign(true[good])==np.sign(read[good]))) if good.any() else None,
                    'standardized_change_mae':float(np.mean(np.abs(read-true)))}
                v=current[name];paper['changed'][name]={'corr':v['correlation'],'slope':v['slope'],'sign_agree':v['sign_agreement']}
            else:
                spur=float(np.mean(np.abs(read)));own=float(np.mean(np.abs((pa[mask,j]-pairs['SA'][mask,j])/scale[j])))
                current[name]={'changed':False,'standardized_spurious_change':spur,
                    'standardized_factual_error':own,'spurious_change_over_own_error':spur/own if own>1e-12 else None}
                paper['unchanged'][name]={'reader_change':spur,'reader_error':own}
        interventions[str(kind)]={'pairs':int(mask.sum()),'variables':current}
        paper_rows[str(kind)]=paper
    out['interventions']=interventions
    out['interpretation']='Diagnostic state decoding and reader-level render-only interventions; not a ten-step latent-imagination counterfactual result.'
    np.savez_compressed(root/'probe.npz',weight=weight,x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys)
    np.savez_compressed(root/'predictions.npz',**predictions,cf_before=pairs['SA'],cf_after=pairs['SB'],
        cf_prediction_before=pa,cf_prediction_after=pb,cf_kind=pairs['kind'],cf_episode=pairs['episode'])
    if meta['game']=='obst':
        j=names.index('obs_lat');truth=pairs['SB'][:,j]-pairs['SA'][:,j];read=pb[:,j]-pa[:,j]
        road=[names.index(n) for n in ['offset','heading','ang3','ang6','ang12','ang20','fwd_speed']]
        paper_format={'n_pairs':len(pa),'obs_lat_change_corr':float(np.corrcoef(truth,read)[0,1]),
            'obs_lat_change_slope':float(np.polyfit(truth,read,1)[0]),
            'obs_lat_sign_agreement':float(np.mean(np.sign(read[np.abs(truth)>1])==np.sign(truth[np.abs(truth)>1]))),
            'road_change_std':{names[j]:float(np.mean(np.abs(pb[:,j]-pa[:,j]))/scale[j]) for j in road},
            'road_err_std':{names[j]:float(np.mean(np.abs(pa[:,j]-pairs['SA'][:,j]))/scale[j]) for j in road}}
    else:
        paper_format={'game':meta['game'],'n_pairs':len(pa),'readers':{'frozen_dreamer':paper_rows}}
    (root/'reader_scores.json').write_text(json.dumps(safe(paper_format),indent=2,allow_nan=False)+'\n')
    (root/'metrics.json').write_text(json.dumps(safe(out),indent=2,allow_nan=False)+'\n')
    print(json.dumps(safe({'chosen_alpha':best['alpha'],'scores':out['scores']})),flush=True)


if __name__=='__main__':main()
