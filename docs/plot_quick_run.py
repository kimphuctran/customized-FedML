"""Render summary and score traces from a FATRAF simulation output directory."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def render(run:Path,output:Path):
    d=json.loads((run/"summary.json").read_text())
    names=list(d["clients"])
    fig,axs=plt.subplots(len(names)+1,1,figsize=(12,8),layout="constrained",gridspec_kw={"height_ratios":[1.25]+[1]*len(names)})
    top=axs[0];x=np.arange(len(names));metrics=["precision","recall","f1"]
    for i,(m,col) in enumerate(zip(metrics,["#50758b","#cf824b","#087d79"])):
        vals=[d["clients"][n]["endpoint_metrics"][m] for n in names]
        bars=top.bar(x+(i-1)*.23,vals,.23,label=m.title(),color=col);top.bar_label(bars,fmt="%.3f",fontsize=8)
    top.set(xticks=x,xticklabels=names,ylim=(0,1.13),ylabel="Endpoint metric",title="Held-out labelled ECG windows");top.legend(loc="upper right",ncol=3,frameon=False)
    for a,n in zip(axs[1:],names):
        c=d["clients"][n];data=np.load(run/c["directory"]/"scores.npz")
        e=data["end"];v=data["score"];y=data["end_label"];alarm=data["alarm"]
        assert len(v)==c["windows"] and alarm.sum()==c["alarms"]
        # Shade labelled anomaly endpoints as continuous runs.
        transitions=np.flatnonzero(np.diff(np.r_[False,y,False]));first=True
        for start,end in zip(transitions[::2],transitions[1::2]):
            a.axvspan(e[start]-.5,e[end-1]+.5,alpha=.22,color="#db8e50",label="Labelled anomaly" if first else None);first=False
        a.plot(e,v,color="#236c88",lw=.9,label="Anomaly score")
        a.axhline(c["threshold"],color="#a64839",ls="--",lw=1,label="Local threshold")
        a.set(ylabel=n,title=f"{n} · {c['windows']:,} windows · {c['alarms']} alarms",xlabel="Window endpoint")
        if a is axs[1]:a.legend(frameon=False,ncol=3,fontsize=9,loc="upper right")
    for a in axs:a.spines[["top","right"]].set_visible(False);a.grid(axis="y",alpha=.12);a.set_axisbelow(True)
    fig.suptitle("FATRAF 2.0 · three-client ECG quick simulation",fontsize=20,fontweight="bold",color="#142d42")
    fig.get_layout_engine().set(rect=(0,.06,1,.94))
    fig.text(.5,.018,"Two autoencoder and two reconstructor rounds · local calibration · smoke test, not a tuned accuracy benchmark.",ha="center",fontsize=9,color="#566979")
    output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(output,dpi=150,bbox_inches="tight")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("--output",type=Path,default=Path("docs/images/fatraf-quick-run.png"));a=p.parse_args();render(a.run,a.output)
