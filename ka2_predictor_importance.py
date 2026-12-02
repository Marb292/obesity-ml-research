import numpy as np, pandas as pd
from pathlib import Path
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
source=(root/'ka2_validation.py').read_text().split('rows=[]; reports=[]')[0]
exec(compile(source,str(root/'ka2_validation.py'),'exec'))
rows=[]
cv=StratifiedGroupKFold(5,shuffle=True,random_state=42)
for fold,(a,b) in enumerate(cv.split(X,y,g),1):
    m=clone(model).fit(X.iloc[a],y.iloc[a])
    r=permutation_importance(m,X.iloc[b],y.iloc[b],scoring='f1_macro',n_repeats=3,random_state=42+fold,n_jobs=2)
    for j,c in enumerate(X.columns):
        rows.append(dict(fold=fold,predictor=c,mean_importance=r.importances_mean[j],repeat_sd=r.importances_std[j]))
    print('fold',fold,flush=True)
pd.DataFrame(rows).to_csv(root/'predictor_importance.csv',index=False)
print(pd.DataFrame(rows).groupby('predictor').mean_importance.agg(['mean','std','min','max']).sort_values('mean',ascending=False))
