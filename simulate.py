"""Synthetic engineering benchmark; not measured biology."""
import numpy as np
import pandas as pd
rng=np.random.default_rng(42)
rows=[]
for i in range(5919):
    baseline=rng.uniform(2,20)
    amplitude=rng.uniform(5,75)
    rate=rng.uniform(.08,.7)
    decay=rng.uniform(.08,.65)
    delay=rng.uniform(0,4)
    for h in range(20):
        peak=amplitude*(1-np.exp(-rate*max(0,min(h,12)-delay)))
        activity=baseline+peak*np.exp(-decay*max(0,h-12))+rng.normal(0,3)
        rows.append((f"SIM_{i:05}",h,float(np.clip(activity,0,100))))
pd.DataFrame(rows,columns=["gene","hour","activity"]).to_csv("synthetic.csv",index=False)
print("SYNTHETIC observations:",len(rows))
