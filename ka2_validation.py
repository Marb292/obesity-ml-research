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
g=np.zeros(len(X),dtype=int); offset=0
for _,inds in X.groupby(cat,sort=False).indices.items():
    Z=X.iloc[inds][num].to_numpy()/np.array([spans[c] for c in num]); G=radius_neighbors_graph(Z,radius=1.00000001,metric='chebyshev',mode='connectivity'); n,lab=connected_components(G,directed=False); g[inds]=lab+offset; offset+=n
print('groups',offset,'multi groups',sum(np.bincount(g)>1),'max',max(np.bincount(g)), 'rows in multi',sum(np.bincount(g)[np.bincount(g)>1]),flush=True)
model=Pipeline([('preprocessing',ColumnTransformer([('numeric',StandardScaler(),num),('categorical',OneHotEncoder(handle_unknown='ignore'),cat)])),('classifier',RandomForestClassifier(n_estimators=200,max_depth=10,min_samples_leaf=2,random_state=42,n_jobs=1))])
# integer-response proxy, not verified provenance
proxy=np.isclose(X[num].to_numpy(),np.round(X[num].to_numpy()),atol=1e-8,rtol=0).all(axis=1)
print('proxy n',proxy.sum(), 'classes',y.iloc[np.flatnonzero(proxy)].value_counts().to_dict(),flush=True)
rows=[]; reports=[]
for name,cv in [('Stratified',StratifiedKFold(5,shuffle=True,random_state=42)),('Grouped',StratifiedGroupKFold(5,shuffle=True,random_state=42))]:
    pred=np.empty(len(y),object)
    for i,(a,b) in enumerate(cv.split(X,y,g),1):
        m=clone(model).fit(X.iloc[a],y.iloc[a]); pred[b]=m.predict(X.iloc[b]); overlap=np.isin(g[b],g[a]).sum(); rows.append(dict(strategy=name,fold=i,n=len(b),macro_f1=f1_score(y.iloc[b],pred[b],average='macro'),balanced_accuracy=balanced_accuracy_score(y.iloc[b],pred[b]),overlap_rows=overlap)); print(rows[-1],flush=True)
    rep=pd.DataFrame(classification_report(y,pred,output_dict=True)).T; rep['strategy']=name; reports.append(rep)
    print(name,'proxy macro F1',f1_score(y.iloc[np.flatnonzero(proxy)],pred[proxy],average='macro'),flush=True)
    pd.DataFrame({'actual':y.to_numpy(),'predicted':pred,'proxy':proxy,'group':g}).to_csv(Path(__file__).with_name(name.lower()+'_oof.csv'),index=False)
res=pd.DataFrame(rows); res.to_csv(Path(__file__).with_name('validation_folds.csv'),index=False); pd.concat(reports).to_csv(Path(__file__).with_name('validation_class_metrics.csv')); print(res.groupby('strategy').macro_f1.agg(['mean','std','min','max'])); print('sklearn',sklearn.__version__)
