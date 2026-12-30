"""Generate figures from recorded pilot JSON, no synthetic result fill."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("--summary",default="results/pilot/banking77-classical-summary.json")
p.add_argument("--output",default="figures")
a=p.parse_args()
x=json.loads(Path(a.summary).read_text())
if x["status"]!="exploratory_real_data_pilot":
    raise ValueError("Expected real exploratory pilot data")
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none"})
fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
colors=["#146C80","#C56B26"]
for i,m in enumerate(x["models"]):
    clean=next(s for s in m["scenarios"] if s["kind"]=="clean")
    swap=[clean]+[s for s in m["scenarios"] if s["kind"]=="swap"]
    ax[0].plot([100*(s["realized_rate"] or 0) for s in swap],[100*s["macro_f1"] for s in swap],
        marker="o",color=colors[i],label=m["model"].replace("tfidf-",""))
    ax[1].bar([i-.17,i+.17],[100*clean["raw_calibration"]["ece"],100*clean["calibrated"]["ece"]],width=.31,
              color=["#A7B8C6",colors[i]],label=("Raw score softmax" if i==0 else None))
ax[0].set(xlabel="Achieved eligible-word modification (%)",ylabel="Macro F1 (%)",title="Character-swap stress test")
ax[0].legend(frameon=False)
ax[0].grid(alpha=.15)
ax[1].set_xticks([0,1],["Logistic regression","Linear SVM"])
ax[1].set(ylabel="15-bin ECE (%)",title="Clean-score calibration")
ax[1].text(.5,-.20,"Gray: raw score softmax | Color: temperature-scaled",ha="center",transform=ax[1].transAxes,fontsize=9)
fig.suptitle("BANKING77 • exploratory internal holdout (n=1,001; one seed)",fontsize=13,fontweight="bold")
fig.text(.5,-.035,"Not official test results. Corruption labels have not been independently audited.",ha="center",fontsize=9)
for fmt in ("svg","pdf","png"):
    fig.savefig(out/f"banking77-pilot.{fmt}",dpi=250,bbox_inches="tight")
