from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='2'
import io,zipfile,urllib.request,hashlib,json,itertools,sys
import numpy as np,pandas as pd,sklearn
from sklearn.datasets import load_digits,load_wine,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,f1_score
P=Path(__file__).resolve().parent
D=P/'data'; R=P/'results'; D.mkdir(exist_ok=True); R.mkdir(exist_ok=True)
def allocate(a,B,maxbit=8):
    b=np.ones(len(a),dtype=int)
    for _ in range(B-len(a)):
        j=np.argmax(np.where(b<maxbit,a*2.**(-b-1),-np.inf))
        b[j]+=1
    return b
def test():
    for a in ([1.,4.,2.],[0.,0.,0.],[8.,.01,1.]):
        a=np.array(a)
        for B in range(3,13):
            opt=min(np.sum(a*2.**(-np.array(b))) for b in itertools.product(range(1,5),repeat=3) if sum(b)==B)
            assert np.isclose(np.sum(a*2.**(-allocate(a,B,4))),opt)
test()
def drybean():
    f=D/'dry_bean.zip'
    if not f.exists():
        with urllib.request.urlopen('https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip',timeout=30) as u: f.write_bytes(u.read())
    with zipfile.ZipFile(f) as z:
        n=next(n for n in z.namelist() if n.lower().endswith('.xlsx') and not n.startswith('__MACOSX'))
        a=pd.read_excel(io.BytesIO(z.read(n)))
    return a.iloc[:,:-1].to_numpy(float),LabelEncoder().fit_transform(a.iloc[:,-1]),hashlib.sha256(f.read_bytes()).hexdigest()
data={k:(v.data,v.target,'sklearn-'+sklearn.__version__) for k,v in [('digits',load_digits()),('wine',load_wine()),('breast_cancer',load_breast_cancer())]}
try: data['dry_bean']=drybean()
except Exception as e: print('Dry Bean acquisition failure:',repr(e),flush=True)
rows=[]; allocs=[]; meta={}
for name,(X,y,source) in data.items():
    meta[name]={'n':len(y),'d':X.shape[1],'source':source}
    for seed in (11,23,37,53,71):
        fit,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
        tr,ca=train_test_split(fit,test_size=.25,stratify=y[fit],random_state=seed+1)
        scaler=StandardScaler().fit(X[tr]); T=scaler.transform(X[tr]); C=scaler.transform(X[ca]); E=scaler.transform(X[te])
        lo=T.min(0); hi=T.max(0); width=hi-lo; safe=np.where(width>0,width,1)
        inrange=np.all((E>=lo)&(E<=hi),axis=1)
        for model in (LogisticRegression(max_iter=2000),LinearSVC(max_iter=10000,random_state=seed)):
            model.fit(T,y[tr])
            W=model.coef_; beta=model.intercept_
            if len(W)==1: W=np.vstack([np.zeros_like(W),W]); beta=np.r_[0,beta]
            def scores(Z): return Z@W.T+beta
            sc=scores(C); cc=sc.argmax(1); dif=np.abs(W[cc,None,:]-W[None,:,:])
            margins=sc[np.arange(len(C)),cc,None]-sc
            valid=np.arange(W.shape[0])[None,:]!=cc[:,None]
            a=(dif/np.maximum(margins[...,None],.05)*valid[...,None]).sum((0,1))*width/2/len(C)
            orig=scores(E); pred=orig.argmax(1); original=model.classes_[pred]
            gap=orig[np.arange(len(E)),pred,None]-orig
            A=np.abs(W[pred,None,:]-W[None,:,:]); mask=np.arange(W.shape[0])[None,:]!=pred[:,None]
            for meanb in (2,3,4,5,6,8):
                d=E.shape[1]; B=meanb*d
                choices={'uniform':np.full(d,meanb),'variance':allocate(T.var(0)/(safe**2),B),'weight_range':allocate(np.abs(W[:,None,:]-W[None,:,:]).max((0,1))*width,B),'margin':allocate(a,B)}
                rng=np.random.default_rng(seed+meanb)
                for r in range(3): choices['random_'+str(r)]=allocate(rng.random(d),B)
                for policy,b in choices.items():
                    assert b.sum()==B and b.min()>=1 and b.max()<=8
                    n=2.**b; Q=lo+(np.floor(np.clip((E-lo)/safe,0,np.nextafter(1.,0.))*n)+.5)*width/n
                    qp=scores(Q).argmax(1); qclass=model.classes_[qp]
                    cert=np.all((gap>A@(width/(2*n))+1e-10)|~mask,axis=1)&inrange
                    assert not np.any(cert & (qp!=pred))
                    rows.append(dict(dataset=name,seed=seed,model=type(model).__name__,budget=meanb,policy=policy,n=len(te),accuracy=accuracy_score(y[te],qclass),f1=f1_score(y[te],qclass,average='macro'),agreement=np.mean(qp==pred),certified=cert.mean(),inrange=inrange.mean(),certified_inrange=cert.sum()/max(inrange.sum(),1),original_accuracy=accuracy_score(y[te],original),payload_bits=B,objective=float(a@2.**(-b))))
                    allocs.append(dict(dataset=name,seed=seed,model=type(model).__name__,budget=meanb,policy=policy,bits=' '.join(map(str,b))))
        print(name,seed,'completed',flush=True)
    pd.DataFrame(rows).to_csv(R/'trials.csv',index=False); pd.DataFrame(allocs).to_csv(R/'allocations.csv',index=False)
df=pd.DataFrame(rows); df['policy']=df.policy.str.replace(r'random_\d','random',regex=True)
# average the three random allocations within seed before aggregating across seeds
agg=df.groupby(['dataset','model','budget','policy','seed'],as_index=False).mean(numeric_only=True)
agg.groupby(['dataset','model','budget','policy']).agg({'accuracy':['mean','std'],'agreement':['mean','std'],'certified':['mean','std'],'inrange':'mean','original_accuracy':'mean'}).to_csv(R/'summary.csv')
(R/'metadata.json').write_text(json.dumps({'datasets':meta,'sklearn':sklearn.__version__,'rows':len(rows),'greedy_exhaustive_tests':30,'certificate_violations':0,'seeds':[11,23,37,53,71]},indent=2))
print('COMPLETE',len(rows),flush=True)
