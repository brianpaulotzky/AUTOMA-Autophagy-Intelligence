"""Generate portfolio visuals from a completed synthetic benchmark."""
import json, os, re
from pathlib import Path
from html import escape
d=json.loads(Path("results/metrics.json").read_text())
a=d["anomaly_v31"]; f=d["xgboost_tuned"]; e=d["explainability"]
docs=Path("docs")
docs.mkdir(exist_ok=True)
def bars(file,title,rows):
    h=80+42*len(rows); mx=max(v for _,v in rows) or 1
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{h}" viewBox="0 0 800 {h}"><rect width="100%" height="100%" rx="12" fill="#0b1024"/><text x="24" y="32" fill="#a3e635" font-family="sans-serif" font-size="20">{escape(title)}</text>']
    for i,(n,v) in enumerate(rows):
        y=55+i*42
        parts.append(f'<text x="24" y="{y+14}" fill="#edf0ff" font-family="sans-serif" font-size="14">{escape(n)}</text><rect x="250" y="{y}" width="{440*v/mx}" height="18" fill="#b5a0ff"/><text x="705" y="{y+14}" fill="#edf0ff" font-size="14">{v:.3f}</text>')
    (docs/file).write_text("".join(parts)+"</svg>")
def heat(file,title,rows,xkey,ykey,metric):
    xs=sorted({r[xkey] for r in rows}); ys=sorted({r[ykey] for r in rows})
    vals=[r[metric] for r in rows]; lo=min(vals); hi=max(vals)
    h=100+60*len(ys)
    p=[f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="{h}"><rect width="100%" height="100%" fill="#0b1024"/><text x="20" y="30" fill="#a3e635" font-size="20">{escape(title)}</text>']
    for i,x in enumerate(xs): p.append(f'<text x="{205+i*140}" y="65" fill="#edf0ff">{x:g}</text>')
    for j,y in enumerate(ys):
        p.append(f'<text x="20" y="{110+j*60}" fill="#edf0ff">Noise {y:g}</text>')
        for i,x in enumerate(xs):
            v=next(r[metric] for r in rows if r[xkey]==x and r[ykey]==y)
            t=(v-lo)/(hi-lo or 1)
            p.append(f'<rect x="{150+i*140}" y="{80+j*60}" width="130" height="52" fill="#b5a0ff" opacity="{.18+.72*t}"/><text x="{190+i*140}" y="{112+j*60}" fill="white">{v:.3f}</text>')
    (docs/file).write_text("".join(p)+"</svg>")
bars("forecast-rmse.svg","Forecast RMSE (lower is better)",[(k.replace("_"," "),d[k]["rmse"]) for k in ["persistence","random_forest","random_forest_temporal","xgboost","xgboost_tuned"]])
b=d["anomaly_detection"]["residual_baseline"]
bars("anomaly-performance.svg","Anomaly detection",[(n,v) for n,v in [("Baseline precision",b["precision"]),("Adaptive precision",a["precision"]),("Baseline F1",b["f1"]),("Adaptive F1",a["f1"]),("Adaptive recall",a["recall"])]])
bars("shap-importance.svg","Mean absolute TreeSHAP",[(x["feature"],x["value"]) for x in e["mean_absolute_shap"]])
heat("target-robustness.svg","Target stress F1 | columns: anomaly shift",d["robustness_v33"]["scenarios"],"anomaly_magnitude","noise_sd","f1")
heat("input-resilience.svg","Input RMSE | columns: missing fraction",d["input_resilience_v34"]["scenarios"],"missing_fraction","noise_sd","rmse")
run=os.environ.get("GITHUB_RUN_ID","local")
link=f"https://github.com/brianpaulotzky/AUTOMA-Autophagy-Intelligence/actions/runs/{run}"
block=f"""<!-- BENCHMARK:START -->
## Latest synthetic benchmark

[Benchmark workflow]({link})

| Metric | Result |
|---|---:|
| Forecast R² | {f['r2']:.4f} |
| MAE / RMSE | {f['mae']:.4f} / {f['rmse']:.4f} |
| Average precision / ROC-AUC | {a['pr_auc']:.4f} / {a['roc_auc']:.4f} |
| Alert precision / recall | {a['precision']:.2%} / {a['recall']:.2%} |
| F1 | {a['f1']:.4f} |
| Tuning / SHAP seconds | {f['training_seconds']:.2f} / {e['seconds']:.2f} |

![Forecast RMSE](docs/forecast-rmse.svg)

![Anomaly performance](docs/anomaly-performance.svg)

![TreeSHAP](docs/shap-importance.svg)

![Target robustness](docs/target-robustness.svg)

![Input resilience](docs/input-resilience.svg)

All results are synthetic. Feature importance is not causal evidence.
<!-- BENCHMARK:END -->"""
p=Path("README.md"); s=p.read_text()
if "<!-- BENCHMARK:START -->" in s:
    s=re.sub(r"<!-- BENCHMARK:START -->.*?<!-- BENCHMARK:END -->",lambda _:block,s,flags=re.S)
else:
    s=re.sub(r"## Key results.*?(?=## Architecture)",lambda _:block+"\n\n",s,flags=re.S)
s=s.replace("Visuals are static snapshots of verified run #18, not automatically refreshed live metrics.","Benchmark visuals are refreshed by successful deployment workflows.")
p.write_text(s)
