from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent/'results'
q=pd.read_csv(R/'progressive_trials.csv')
p=pd.read_csv(R/'prefix_consistency.csv')
j=q.merge(p,on=['dataset','seed','model','policy'],suffixes=('','_prefix'),validate='one_to_one')
assert len(j)==120
j[j.policy=='margin'].groupby('dataset')[['mean_feature_bits','relative_payload','byte_padded_ratio','certified','agreement','inrange']].mean().to_csv(R/'quantization_dataset_summary.csv')
w=j.pivot(index=['dataset','seed','model'],columns='policy',values=['relative_payload','byte_padded_ratio','certified','agreement'])
rows=[]
for baseline in ['uniform','weight_range']:
    for metric in ['relative_payload','byte_padded_ratio']:
        dif=w[metric]['margin']-w[metric][baseline]; eps=1e-12
        rows.append(dict(baseline=baseline,metric=metric,lower=int((dif<-eps).sum()),equal=int((dif.abs()<=eps).sum()),higher=int((dif>eps).sum()),mean_difference=float(dif.mean())))
pd.DataFrame(rows).to_csv(R/'quantization_paired_payload.csv',index=False)
