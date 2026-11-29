# Reuse the exact frozen acquisition and greedy code, without re-running its main loop.
from pathlib import Path
P=Path(__file__).resolve().parent
exec(compile((P/'run.py').read_text().split('rows=[]; allocs=[]; meta={}')[0],str(P/'run.py'),'exec'))
def certificate(X,b,W,beta,lo,width,safe,receiver=True,hi=None):
    n=2.**b; Q=lo+(np.floor(np.clip((X-lo)/safe,0,np.nextafter(1.,0.))*n)+.5)*width/n
    orig=X@W.T+beta; quant=Q@W.T+beta
    p=orig.argmax(1); qp=quant.argmax(1); S=quant if receiver else orig
    c=qp if receiver else p
    gap=S[np.arange(len(X)),c,None]-S
    bounds=np.abs(W[c,None,:]-W[None,:,:])@(width/(2*n))
    mask=np.arange(len(W))[None,:]!=c[:,None]
    assert hi is not None
    inside=np.all((X>=lo)&(X<=hi),axis=1)
    slack=np.min(np.where(mask,gap-bounds,np.inf),axis=1)
    ok=inside&(slack>1e-10)
    assert not np.any(ok&(p!=qp))
    return ok,slack,p,qp,inside
def search(C,start,W,beta,lo,width,safe,hi,rng,steps=100):
    # Only calibration set; strict receiver certificate. Lexicographic tie on clipped slack.
    def score(b):
        ok,s,_,_,inside=certificate(C,b,W,beta,lo,width,safe,hi=hi)
        return (int(ok.sum()),float(np.clip(s[inside],-2,2).sum()))
    b=start.copy(); val=score(b); initial=val[0]
    for _ in range(steps):
        donor=np.flatnonzero(b>1); recv=np.flatnonzero(b<8)
        if not len(donor) or not len(recv): break
        i=rng.choice(donor); j=rng.choice(recv)
        if i==j: continue
        candidate=b.copy(); candidate[i]-=1; candidate[j]+=1
        v=score(candidate)
        if v>val: b=candidate; val=v
    return b,initial,val[0]
rows=[]; allocations=[]
for name,(X,y,source) in data.items():
    for seed in (11,23,37,53,71):
        fit,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
        tr,ca=train_test_split(fit,test_size=.25,stratify=y[fit],random_state=seed+1)
        scaler=StandardScaler().fit(X[tr]); T=scaler.transform(X[tr]); C=scaler.transform(X[ca]); E=scaler.transform(X[te])
        lo=T.min(0); hi=T.max(0); width=hi-lo; safe=np.where(width>0,width,1)
        for model in (LogisticRegression(max_iter=2000),LinearSVC(max_iter=10000,random_state=seed)):
            model.fit(T,y[tr]); W=model.coef_; beta=model.intercept_
            if len(W)==1: W=np.vstack([np.zeros_like(W),W]); beta=np.r_[0,beta]
            sc=C@W.T+beta; cc=sc.argmax(1); margins=sc[np.arange(len(C)),cc,None]-sc
            dif=np.abs(W[cc,None,:]-W[None,:,:]); mask=np.arange(len(W))[None,:]!=cc[:,None]
            a=(dif/np.maximum(margins[...,None],.05)*mask[...,None]).sum((0,1))*width/2/len(C)
            for budget in (2,3,4,6):
                d=E.shape[1]; B=budget*d
                choices={'uniform':np.full(d,budget),'weight_range':allocate(np.abs(W[:,None,:]-W[None,:,:]).max((0,1))*width,B),'margin':allocate(a,B)}
                rng=np.random.default_rng(seed*100+budget)
                best=None
                for start in ('weight_range','margin'):
                    bb,initial,final=search(C,choices[start],W,beta,lo,width,safe,hi,rng)
                    if best is None or final>best[0]: best=(final,bb)
                choices['receiver_search']=best[1]
                for policy,b in choices.items():
                    assert b.sum()==B and b.min()>=1 and b.max()<=8
                    cert,_,p,qp,inside=certificate(E,b,W,beta,lo,width,safe,hi=hi)
                    sender,*_=certificate(E,b,W,beta,lo,width,safe,False,hi=hi)
                    cal,*_=certificate(C,b,W,beta,lo,width,safe,hi=hi)
                    rows.append(dict(dataset=name,seed=seed,model=type(model).__name__,budget=budget,policy=policy,n=len(te),agreement=np.mean(p==qp),receiver_cert=cert.mean(),sender_cert=sender.mean(),inrange=inside.mean(),accuracy=accuracy_score(y[te],model.classes_[qp]),cal_receiver=cal.mean(),payload_with_range_flag=B+1))
                    allocations.append(dict(dataset=name,seed=seed,model=type(model).__name__,budget=budget,policy=policy,bits=' '.join(map(str,b))))
        print(name,seed,flush=True)
    pd.DataFrame(rows).to_csv(R/'receiver_trials.csv',index=False); pd.DataFrame(allocations).to_csv(R/'receiver_allocations.csv',index=False)
df=pd.DataFrame(rows)
df.groupby(['budget','policy'])[['agreement','receiver_cert','sender_cert','accuracy','cal_receiver']].mean().to_csv(R/'receiver_summary.csv')
print(df.groupby(['budget','policy'])[['agreement','receiver_cert','cal_receiver']].mean().round(4).to_string(),flush=True)
print('COMPLETE',len(df),flush=True)
