import argparse, json, time
from pathlib import Path
import pandas as pd
from xgboost import XGBRegressor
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
d["lag1"]=g.activity.shift(1).fillna(d.activity)
d["lag2"]=g.activity.shift(2).fillna(d.lag1)
d["rolling3"]=g.activity.transform(lambda s:s.rolling(3,min_periods=1).mean())
d["delta"]=d.activity-d.lag1
d["replenished"]=(d.hour>=12).astype(int)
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
features=["hour","activity","lag1","lag2","rolling3","delta","replenished"]
z=d[features]
for name, model in [("random_forest_temporal",RandomForestRegressor(n_estimators=100,min_samples_leaf=5,n_jobs=2,random_state=42)),("xgboost",XGBRegressor(n_estimators=250,max_depth=5,learning_rate=.08,n_jobs=2,random_state=42,tree_method="hist"))]:
    t=time.perf_counter()
    model.fit(z.iloc[tr],y.iloc[tr])
    duration=time.perf_counter()-t
    result[name]=metrics(model.predict(z.iloc[te]))
    result[name]["training_seconds"]=duration
assert not set(d.iloc[tr].gene)&set(d.iloc[te].gene)
Path("results").mkdir(exist_ok=True)
Path("results/metrics.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
