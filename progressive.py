from pathlib import Path
P=Path(__file__).resolve().parent
exec((P/'receiver_audit.py').read_text().split('rows=[]; allocations=[]')[0])
rows=[]
for name,(X,y,_) in data.items():
    for seed in (11,23,37,53,71):
        fit,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
        tr,ca=train_test_split(fit,test_size=.25,stratify=y[fit],random_state=seed+1)
        scaler=StandardScaler().fit(X[tr]); T=scaler.transform(X[tr]); C=scaler.transform(X[ca]); E=scaler.transform(X[te])
        lo=T.min(0); hi=T.max(0); width=hi-lo; safe=np.where(width>0,width,1); d=T.shape[1]
        for model in (LogisticRegression(max_iter=2000),LinearSVC(max_iter=10000,random_state=seed)):
            model.fit(T,y[tr]); W=model.coef_; beta=model.intercept_
            if len(W)==1: W=np.vstack([np.zeros_like(W),W]); beta=np.r_[0,beta]
            sc=C@W.T+beta; cc=sc.argmax(1); margins=sc[np.arange(len(C)),cc,None]-sc
            dif=np.abs(W[cc,None,:]-W[None,:,:]); mask=np.arange(len(W))[None,:]!=cc[:,None]
            a=(dif/np.maximum(margins[...,None],.05)*mask[...,None]).sum((0,1))*width/2/len(C)
            weight=np.abs(W[:,None,:]-W[None,:,:]).max((0,1))*width
            for policy in ('uniform','weight_range','margin'):
                first=np.full(len(E),8); done=np.zeros(len(E),bool); prediction=np.zeros(len(E),int); prior=np.ones(d,int)
                prevcert=np.zeros(len(E),bool)
                for k in range(2,9):
                    b=np.full(d,k) if policy=='uniform' else allocate(a if policy=='margin' else weight,k*d)
                    assert np.all(b>=prior); prior=b
                    cert,_,p,qp,inside=certificate(E,b,W,beta,lo,width,safe,hi=hi)
                    assert np.all(~prevcert|cert); prevcert=cert
                    new=~done&cert; first[new]=k; prediction[new]=qp[new]; done|=new
                    if k==8: prediction[~done]=qp[~done]
                assert not np.any(done&(prediction!=p))
                # one range flag plus one feedback bit per stage except final, no headers/latency.
                bits=d*first+1+np.minimum(first-1,6)
                rows.append(dict(dataset=name,seed=seed,model=type(model).__name__,policy=policy,n=len(E),mean_feature_bits=first.mean(),mean_total_bits=bits.mean(),relative_payload=bits.mean()/(8*d+1),certified=done.mean(),agreement=np.mean(prediction==p),accuracy=accuracy_score(y[te],model.classes_[prediction]),inrange=inside.mean()))
        print(name,seed,flush=True)
    pd.DataFrame(rows).to_csv(R/'progressive_trials.csv',index=False)
df=pd.DataFrame(rows); df.groupby(['dataset','policy']).mean(numeric_only=True).to_csv(R/'progressive_summary.csv')
print(df.groupby('policy')[['mean_feature_bits','relative_payload','certified','agreement','accuracy']].mean().round(4).to_string(),flush=True)
print('COMPLETE',len(df),flush=True)
