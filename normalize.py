"""Normalize published DNN classification percentages, not fitted curves."""
import argparse
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument("workbook")
p.add_argument("--gene-column",required=True)
p.add_argument("--output",default="data.csv")
a=p.parse_args()
d=pd.read_excel(a.workbook,sheet_name="Autophagy % DNN predictions")
print("Source columns:",list(d.columns))
d=d[[a.gene_column,"Time","P1_binary_30"]].rename(columns={a.gene_column:"gene","Time":"hour","P1_binary_30":"activity"}).dropna()
d["hour"]=pd.to_numeric(d.hour,errors="raise")
d["activity"]=pd.to_numeric(d.activity,errors="raise")
if not d.activity.between(0,100).all(): raise ValueError("Expected percentage")
if d.duplicated(["gene","hour"]).any(): raise ValueError("Replicates require explicit review")
d.to_csv(a.output,index=False)
print("Rows:",len(d),"Genes:",d.gene.nunique())
