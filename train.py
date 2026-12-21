import argparse, json, time
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, GridSearchCV
from xgboost import XGBRegressor, DMatrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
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
d["rolling5"]=g.activity.transform(lambda s:s.rolling(5,min_periods=1).mean())
d["std5"]=g.activity.transform(lambda s:s.rolling(5,min_periods=1).std()).fillna(0)
d["expanding"]=g.activity.transform(lambda s:s.expanding().mean())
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
# Tune on fit genes only; reserve separate calibration genes for uncertainty.
fit,cal=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=43).split(z.iloc[tr],y.iloc[tr],d.gene.iloc[tr]))
fit,cal=tr[fit],tr[cal]
assert not set(d.gene.iloc[fit]) & set(d.gene.iloc[cal])
w=d[features+["rolling5","std5","expanding"]]
search=GridSearchCV(XGBRegressor(n_jobs=2,random_state=42,tree_method="hist"),{"max_depth":[3,5,7],"n_estimators":[200,400],"learning_rate":[.04,.08]},cv=GroupKFold(3),scoring="neg_root_mean_squared_error",n_jobs=1)
t=time.perf_counter()
search.fit(w.iloc[fit],y.iloc[fit],groups=d.gene.iloc[fit])
duration=time.perf_counter()-t
pred=search.predict(w.iloc[te])
residual=np.abs(y.iloc[cal].to_numpy()-search.predict(w.iloc[cal]))
# Calibrate on maximum residual per gene for simultaneous trajectory coverage.
scores=pd.Series(residual).groupby(d.gene.iloc[cal].to_numpy()).max().to_numpy()
rank=min(len(scores),int(np.ceil((len(scores)+1)*.9)))
q=float(np.sort(scores)[rank-1])
covered=np.abs(y.iloc[te].to_numpy()-pred)<=q
result["xgboost_tuned"]=dict(metrics(pred),training_seconds=duration,best_params=search.best_params_,cv_rmse=-search.best_score_,calibration_genes=len(scores),interval_half_width=q,point_coverage=float(covered.mean()),gene_coverage=float(pd.Series(covered).groupby(d.gene.iloc[te].to_numpy()).all().mean()),fit_genes=int(d.gene.iloc[fit].nunique()))
# Synthetic anomaly challenge: inject abnormal next-hour measurements only on held-out genes.
rng=np.random.default_rng(44)
actual=y.iloc[te].to_numpy().copy()
labels=np.zeros(len(actual),dtype=int)
idx=rng.choice(len(actual),size=int(.05*len(actual)),replace=False)
labels[idx]=1
actual[idx]+=np.where(actual[idx]>50,-1,1)*rng.uniform(15,35,len(idx))
actual=np.clip(actual,0,100)
cal_res=y.iloc[cal].to_numpy()-search.predict(w.iloc[cal])
test_res=actual-pred
a_cal=np.column_stack([cal_res,np.abs(cal_res),w.iloc[cal].hour])
a_test=np.column_stack([test_res,np.abs(test_res),w.iloc[te].hour])
detector=IsolationForest(n_estimators=100,contamination=.05,random_state=42,n_jobs=2)
t=time.perf_counter()
detector.fit(a_cal)
duration=time.perf_counter()-t
score=-detector.score_samples(a_test)
flag=detector.predict(a_test)==-1
def anomaly_metrics(s,f):
    return dict(pr_auc=average_precision_score(labels,s),roc_auc=roc_auc_score(labels,s),precision=precision_score(labels,f,zero_division=0),recall=recall_score(labels,f),f1=f1_score(labels,f))
result["anomaly_detection"]=dict(isolation_forest=anomaly_metrics(score,flag),residual_baseline=anomaly_metrics(np.abs(test_res),np.abs(test_res)>np.quantile(np.abs(cal_res),.95)),training_seconds=duration,injected_anomalies=int(labels.sum()),test_observations=len(labels),challenge="Synthetic next-hour spikes and drops; detection after observation, not prospective diagnosis")
# V3.1: choose detector and threshold exclusively on calibration genes.
from sklearn.metrics import precision_recall_curve
t=time.perf_counter()
cp=search.predict(w.iloc[cal])
ca=y.iloc[cal].to_numpy().copy()
cl=np.zeros(len(ca),dtype=int)
crng=np.random.default_rng(46)
ci=crng.choice(len(ca),int(.05*len(ca)),replace=False)
cl[ci]=1
ca[ci]+=np.where(ca[ci]>50,-1,1)*crng.uniform(15,35,len(ci))
ca=np.clip(ca,0,100)
ch=w.iloc[cal].hour.to_numpy().astype(int)
th=w.iloc[te].hour.to_numpy().astype(int)
scales={int(h):max(1.,float(np.median(np.abs(cal_res[ch==h])))) for h in np.unique(ch)}
cs=np.array([scales.get(h,1.) for h in ch])
ts=np.array([scales.get(h,1.) for h in th])
candidates=[]
for name,cscore,tscore in [("absolute_residual",np.abs(ca-cp),np.abs(test_res)),("hour_normalized",np.abs(ca-cp)/cs,np.abs(test_res)/ts)]:
    pp,rr,tt=precision_recall_curve(cl,cscore)
    eligible=np.flatnonzero(rr[:-1]>=.90)
    k=eligible[np.argmax(pp[eligible])]
    candidates.append((float(pp[k]),float(rr[k]),name,float(tt[k]),tscore))
pcal,rcal,name,threshold,selected=max(candidates,key=lambda a:(a[0],a[1]))
alerts=selected>=threshold
pp,rr,_=precision_recall_curve(labels,selected)
points=np.linspace(0,len(pp)-1,min(150,len(pp)),dtype=int)
examples=[]
for i in np.argsort(-selected)[:50]:
    ratio=float(selected[i]/max(threshold,1e-9))
    examples.append(dict(gene=str(d.gene.iloc[te[i]]),hour=int(th[i]+1),observed=float(actual[i]),predicted=float(pred[i]),residual=float(test_res[i]),score=float(selected[i]),severity="critical" if ratio>=2 else "high" if ratio>=1.5 else "moderate" if ratio>=1 else "low",injected=bool(labels[i])))
result["anomaly_v31"]=dict(anomaly_metrics(selected,alerts),method=name,threshold=threshold,calibration_precision=pcal,calibration_recall=rcal,seconds=time.perf_counter()-t,false_positives=int(np.sum(alerts & (labels==0))),true_positives=int(np.sum(alerts & (labels==1))),false_negatives=int(np.sum(~alerts & (labels==1))),curve=[dict(recall=float(rr[i]),precision=float(pp[i])) for i in points],examples=examples)
# V3.3 fixed-model stress tests on held-out genes.
stress_start=time.perf_counter()
stress_rng=np.random.default_rng(47)
stress=[]
for noise in [0,3,6,12]:
    for magnitude in [5,10,20,30]:
        clean=y.iloc[te].to_numpy()
        noisy=np.clip(clean+stress_rng.normal(0,noise,len(clean)),0,100)
        observed=noisy.copy()
        observed[idx]+=np.where(observed[idx]>50,-1,1)*magnitude
        observed=np.clip(observed,0,100)
        sr=np.abs(observed-pred)
        ss=sr/ts if name=="hour_normalized" else sr
        stress.append(dict(noise_sd=noise,anomaly_magnitude=magnitude,forecast_rmse=float(np.sqrt(np.mean((noisy-pred)**2))),**anomaly_metrics(ss,ss>=threshold)))
result["robustness_v33"]=dict(scenarios=stress,seconds=time.perf_counter()-stress_start,method="Fixed model and threshold; additional measurement noise and injected target shifts on held-out genes; no retraining")
# V3.4: perturb historical inputs only, reconstruct causal features.
input_start=time.perf_counter()
input_rng=np.random.default_rng(48)
input_results=[]
original=d.iloc[te][["gene","hour","activity"]].copy().reset_index(drop=True)
for noise in [0,3,6,12]:
    for missing in [0,.1,.25,.4]:
        hist=original.copy()
        hist["activity"]=np.clip(hist.activity.to_numpy()+input_rng.normal(0,noise,len(hist)),0,100)
        mask=input_rng.random(len(hist))<missing
        hist.loc[mask,"activity"]=np.nan
        # Forward fill only; initial missing values use a fit-only median.
        hist["activity"]=hist.groupby("gene").activity.ffill().fillna(float(d.iloc[fit].activity.median()))
        hg=hist.groupby("gene")
        hist["lag1"]=hg.activity.shift(1).fillna(hist.activity)
        hist["lag2"]=hg.activity.shift(2).fillna(hist.lag1)
        hist["rolling3"]=hg.activity.transform(lambda s:s.rolling(3,min_periods=1).mean())
        hist["delta"]=hist.activity-hist.lag1
        hist["replenished"]=(hist.hour>=12).astype(int)
        hist["rolling5"]=hg.activity.transform(lambda s:s.rolling(5,min_periods=1).mean())
        hist["std5"]=hg.activity.transform(lambda s:s.rolling(5,min_periods=1).std()).fillna(0)
        hist["expanding"]=hg.activity.transform(lambda s:s.expanding().mean())
        hp=search.predict(hist[list(w.columns)])
        input_results.append(dict(noise_sd=noise,missing_fraction=missing,actual_missing_fraction=float(mask.mean()),**metrics(hp)))
result["input_resilience_v34"]=dict(scenarios=input_results,seconds=time.perf_counter()-input_start,method="Causal forward fill and fit-only median fallback; fixed model; unperturbed held-out targets")
# Native TreeSHAP contributions on a deterministic held-out sample.
sample=w.iloc[te].sample(n=min(2000,len(te)),random_state=45)
booster=search.best_estimator_.get_booster()
t=time.perf_counter()
contrib=booster.predict(DMatrix(sample),pred_contribs=True)
explain_seconds=time.perf_counter()-t
expected=search.predict(sample)
assert np.allclose(contrib.sum(axis=1),expected,atol=1e-3)
importance=np.abs(contrib[:,:-1]).mean(axis=0)
result["explainability"]=dict(method="Native XGBoost TreeSHAP",sample_size=len(sample),seconds=explain_seconds,mean_absolute_shap=[dict(feature=str(name),value=float(value)) for name,value in sorted(zip(sample.columns,importance),key=lambda pair:-pair[1])],example=dict(prediction=float(expected[0]),base_value=float(contrib[0,-1]),contributions=[dict(feature=str(name),value=float(value)) for name,value in zip(sample.columns,contrib[0,:-1])]),max_additivity_error=float(np.max(np.abs(contrib.sum(axis=1)-expected))))
Path("results").mkdir(exist_ok=True)
# Export the fitted trees for dependency-free browser inference.
trees=[json.loads(tree) for tree in booster.get_dump(dump_format="json")]
def tree_value(node,row):
    while "leaf" not in node:
        value=row[node["split"]]
        child=node["missing"] if pd.isna(value) else node["yes"] if value<node["split_condition"] else node["no"]
        node=next(n for n in node["children"] if n["nodeid"]==child)
    return node["leaf"]
probe=sample.iloc[:20]
sums=np.array([sum(tree_value(tree,row) for tree in trees) for _,row in probe.iterrows()])
bias=float(search.predict(probe)[0]-sums[0])
assert np.allclose(sums+bias,search.predict(probe),atol=1e-3)
result["browser_model"]=dict(features=list(w.columns),bias=bias,trees=trees,interval_half_width=q,parity_examples=[dict(features=row.to_dict(),prediction=float(p)) for (_,row),p in zip(probe.iterrows(),search.predict(probe))])
Path("results/metrics.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="browser_model"},indent=2))
