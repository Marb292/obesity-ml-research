import pandas as pd, numpy as np, sklearn, sys
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
from sklearn.neighbors import radius_neighbors_graph
from sklearn.base import clone
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('ObesityDataSet_raw_and_data_sinthetic.csv')
d=pd.read_csv(p).drop_duplicates().reset_index(drop=True)
y=d.pop('NObeyesdad'); X=d.drop(columns=['Height','Weight']); X,trtest,y,ytest=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
num=X.select_dtypes(include='number').columns.tolist(); cat=X.columns.difference(num).tolist()
# Outcome-blind grouping: exact categorical match, numeric differences <= 5% of prespecified survey scale spans (age 1 year, others 0.1 units). Connected components ensure no direct neighbor pair crosses folds.
spans={'Age':1,'FCVC':.1,'NCP':.1,'CH2O':.1,'FAF':.1,'TUE':.1}
model=Pipeline([('preprocessing',ColumnTransformer([('numeric',StandardScaler(),num),('categorical',OneHotEncoder(handle_unknown='ignore'),cat)])),('classifier',RandomForestClassifier(n_estimators=200,max_depth=10,min_samples_leaf=2,random_state=42,n_jobs=4))])
rows=[]
for factor in [1]:
 g=np.zeros(len(X),dtype=int); offset=0
 for _,inds in X.groupby(cat,sort=False).indices.items():
  Z=X.iloc[inds][num].to_numpy()/np.array([spans[c]*factor for c in num]); G=radius_neighbors_graph(Z,radius=1.00000001,metric='chebyshev',mode='connectivity'); n,lab=connected_components(G,directed=False); g[inds]=lab+offset; offset+=n
 for seed in [42,7,21,73,101]:
  for fold,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,g),1):
   pred=clone(model).fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b]); rows.append(dict(tolerance_multiplier=factor,seed=seed,fold=fold,n=len(b),groups=offset,multi_groups=int(sum(np.bincount(g)>1)),largest_group=int(max(np.bincount(g))),overlap_rows=int(np.isin(g[b],g[a]).sum()),macro_f1=f1_score(y.iloc[b],pred,average='macro'),balanced_accuracy=balanced_accuracy_score(y.iloc[b],pred),**{'support_'+str(k):int(v) for k,v in y.iloc[b].value_counts().items()}))
  print(factor,seed,flush=True)
res=pd.DataFrame(rows); res.to_csv(Path(__file__).with_name('repeated_grouped_validation.csv'),index=False); print(res.groupby('tolerance_multiplier').agg(mean=('macro_f1','mean'),sd=('macro_f1','std'),groups=('groups','first'),multi=('multi_groups','first'),largest=('largest_group','first'),overlap=('overlap_rows','sum'))); print(res.groupby(['tolerance_multiplier','seed']).macro_f1.mean()); print(sklearn.__version__)
