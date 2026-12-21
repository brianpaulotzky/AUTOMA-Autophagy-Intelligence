import argparse, json, time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

p=argparse.ArgumentParser()
p.add_argument("csv")
a=p.parse_args()
d=pd.read_csv(a.csv)[["gene","hour","activity"]].dropna()
d["hour"]=pd.to_numeric(d.hour,errors="raise")
d["activity"]=pd.to_numeric(d.activity,errors="raise")
if d.duplicated(["gene","hour"]).any():
    raise ValueError("Duplicate gene-hour records; resolve replicates explicitly")
d=d.sort_values(["gene","hour"])
g=d.groupby("gene")
d["target"]=g.activity.shift(-1)
d["next_hour"]=g.hour.shift(-1)
d=d.loc[d.next_hour-d.hour==1].dropna()
x=d[["hour","activity"]]
y=d.target
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(x,y,d.gene))
m=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,n_jobs=2,random_state=42)
t=time.perf_counter()
m.fit(x.iloc[tr],y.iloc[tr])
elapsed=time.perf_counter()-t
def metrics(pred):
    return dict(mae=mean_absolute_error(y.iloc[te],pred),rmse=mean_squared_error(y.iloc[te],pred)**.5,r2=r2_score(y.iloc[te],pred))
result=dict(random_forest=metrics(m.predict(x.iloc[te])),persistence=metrics(x.iloc[te].activity),training_seconds=elapsed,train_genes=int(d.iloc[tr].gene.nunique()),test_genes=int(d.iloc[te].gene.nunique()))
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
