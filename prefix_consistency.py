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
        code=np.floor(np.clip((E-lo)/safe,0,np.nextafter(1.,0.))*256).astype(np.uint16)
        inside=np.all((E>=lo)&(E<=hi),axis=1)
        for model in (LogisticRegression(max_iter=2000),LinearSVC(max_iter=10000,random_state=seed)):
            model.fit(T,y[tr]); W=model.coef_; beta=model.intercept_
            if len(W)==1: W=np.vstack([np.zeros_like(W),W]); beta=np.r_[0,beta]
            sc=C@W.T+beta; cc=sc.argmax(1); margins=sc[np.arange(len(C)),cc,None]-sc
            dif=np.abs(W[cc,None,:]-W[None,:,:]); mask=np.arange(len(W))[None,:]!=cc[:,None]
            a=(dif/np.maximum(margins[...,None],.05)*mask[...,None]).sum((0,1))*width/2/len(C)
            weight=np.abs(W[:,None,:]-W[None,:,:]).max((0,1))*width
            orig=(E@W.T+beta).argmax(1); assert np.array_equal(model.classes_[orig],model.predict(E))
            final=(lo+(code+.5)*width/256)@W.T+beta; final=final.argmax(1)
            for policy in ('uniform','weight_range','margin'):
                first=np.full(len(E),8); done=np.zeros(len(E),bool); pred=final.copy()
                prev=np.zeros_like(code); prior=np.zeros(d,int); pre_cert=np.zeros(len(E),bool)
                for k in range(2,9):
                    b=np.full(d,k) if policy=='uniform' else allocate(a if policy=='margin' else weight,k*d)
                    delta=b-prior
                    prefix=code >> (8-b)
                    # Incremental fragments are appended to previously received prefixes.
                    fragment=prefix & ((1<<delta)-1)
                    rx=(prev<<delta)|fragment
                    assert np.array_equal(rx,prefix)
                    Q=lo+(rx+.5)*width/(2.**b)
                    scores=Q@W.T+beta; c=scores.argmax(1)
                    gaps=scores[np.arange(len(E)),c,None]-scores
                    radius=np.abs(W[c,None,:]-W[None,:,:])@(width/2.**(b+1))
                    valid=inside&np.all((gaps>radius+1e-10)|(np.arange(len(W))[None,:]==c[:,None]),axis=1)
                    assert not np.any(valid&(c!=orig)); assert not np.any(pre_cert&~valid)
                    new=~done&valid; first[new]=k; pred[new]=c[new]; done|=new; pre_cert=valid
                    prior=b; prev=rx
                assert np.array_equal(pred,final)
                packets=first-1
                bits=d*first+1+np.minimum(first-1,6)
                # alternative accounting: each forward and feedback message byte padded, no headers.
                bytebits=np.full(len(E),8*np.ceil((2*d+1)/8))
                for stage in range(2,9):
                    if stage<8: bytebits+=8*(first>=stage)
                    if stage>2: bytebits+=8*np.ceil(d/8)*(first>=stage)
                fixed_byte=8*np.ceil((8*d+1)/8)
                rows.append(dict(dataset=name,seed=seed,model=type(model).__name__,policy=policy,n=len(E),relative_payload=bits.mean()/(8*d+1),byte_padded_ratio=bytebits.mean()/fixed_byte,mean_forward_messages=packets.mean(),certified=done.mean(),agreement=np.mean(pred==orig)))
    print(name,flush=True)
df=pd.DataFrame(rows); df.to_csv(R/'prefix_consistency.csv',index=False)
print(df.groupby('policy').mean(numeric_only=True).round(4).to_string(),flush=True)
