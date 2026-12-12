"""Analyze throughput, paired time to threshold and held-out control quality."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
out = root/"runs"
winner = json.loads((out/"selection.json").read_text())["width"]
modes = ["official","gym","scan256","scan250","serial","vmap"]
rows = []
curves = {}
for mode in modes:
    curves[mode] = []
    for seed in range(5):
        if mode in ("official","gym"):
            dest = root.parents[1]/f"runs/seed-{seed}"/("official" if mode=="official" else "usrl")
            trial = dest
        else:
            trial = out/mode/f"trial-{0 if mode=='vmap' else seed}"
            dest = trial/f"seed-{seed}"
        rec = json.loads((trial/"trial.json").read_text())
        step, sec = np.loadtxt(trial/"timing.csv",delimiter=",",skiprows=1).T
        assert np.array_equal(step,np.arange(1000,30001,1000))
        sec[-1] = rec["elapsed"]
        assert (np.diff(sec)>0).all()
        end,ret = np.loadtxt(dest/"episodes.csv", delimiter=",",skiprows=1).T
        np.testing.assert_array_equal(np.diff(np.r_[0,end]),ret)
        assert (ret<=1000).all() and 0<=30000-end[-1]<1000
        score = np.array([ret[(end>s-3000)&(end<=s)].mean() for s in step])
        assert np.isfinite(score).all()
        curves[mode].append((sec,score))
        flag = score>=900
        i = np.flatnonzero(flag[2:]&flag[1:-1]&flag[:-2])
        rows.append(dict(mode=mode,seed=seed,seconds=sec[-1],first_1k=sec[0],
                         steady_per_seed=24000/(sec[28]-sec[4]),
                         confirm900=sec[i[0]+2] if len(i) else np.nan,
                         step900=step[i[0]+2] if len(i) else np.nan,
                         final_return=ret[end>25000].mean()))
with (root/"per_seed.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for mode in modes:
    subset=[r for r in rows if r["mode"]==mode]
    print(mode, {k:round(float(np.nanmedian([r[k] for r in subset]) if k=="confirm900" else
                            np.nanmean([r[k] for r in subset])),3) for k in subset[0] if k not in ("mode","seed")})
    print("confirmed seeds",sum(np.isfinite(r["confirm900"]) for r in subset))
for mode in ("vmap","serial"):
    print(mode,(out/mode/"group.json").read_text())
with (root/"evaluation.csv").open() as f:
    evalrows=list(csv.DictReader(f))
assert len(evalrows)==3200
by={}
for row in evalrows:
    key=(row["mode"],int(row["train_seed"]),int(row["step"]))
    by.setdefault(key,{})[int(row["eval_seed"])]=int(row["return"])
assert len(by)==100 and all(sorted(v)==list(range(10000,10032)) for v in by.values())
with (root/"greedy_by_seed.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["mode", "train_seed", "checkpoint", "mean_greedy_return", "heldout_sd", "capped_episodes"])
    for (mode, seed, step), returns in sorted(by.items()):
        vals = np.array(list(returns.values()))
        writer.writerow([mode, seed, step, vals.mean(), vals.std(ddof=1), np.sum(vals == 1000)])
times=[10000,20000,25000,30000]
for mode in ("gym","scan250","scan256","serial","vmap"):
    print("greedy",mode,[round(np.mean([list(by[mode,s,t].values()) for s in range(5)]),2) for t in times])
    print("greedy seed4",mode,[round(np.mean(list(by[mode,4,t].values())),2) for t in times])
for left,right in [("scan256","scan250"),(f"scan{winner}","serial"),("serial","vmap")]:
    def folder(m,s):
        return out/m/f"trial-{0 if m=='vmap' else s}"/f"seed-{s}"
    for file in ("episodes.csv","diagnostics.csv"):
        n=sum((folder(left,s)/file).read_bytes()==(folder(right,s)/file).read_bytes() for s in range(5))
        print(left,right,file,"byte-identical",n)
for s in range(5):
    gym=out/"gym"/f"seed-{s}"/"episodes.csv"
    prior=root.parents[1]/f"runs/seed-{s}/usrl/episodes.csv"
    print("gym reproduction",s,np.array_equal(np.loadtxt(gym,delimiter=",",skiprows=1),np.loadtxt(prior,delimiter=",",skiprows=1)))

styles={"official":("Official PyTorch","#bb6423","--"),"scan256":("Scan 256","#6554a4","-"),
        "scan250":("Scan 250","#087f80","-"),"vmap":("5 seeds via vmap","#b23a66","-"),
        "gym":("Gymnasium backend","#556677","--")}
fig,ax=plt.subplots(figsize=(8.6,5))
for mode in ("official","gym","scan256","scan250","vmap"):
    label,color,style=styles[mode]
    c=curves[mode]
    grid=np.linspace(max(s[0] for s,_ in c),min(s[-1] for s,_ in c),400)
    assert grid[-1]>grid[0]
    y=np.array([np.interp(grid,s,r) for s,r in c])
    m,sd=y.mean(0),y.std(0,ddof=1)
    ax.fill_between(grid,m-sd,m+sd,color=color,alpha=.13,linewidth=0)
    ax.plot(grid,m,style,color=color,label=label,lw=2.1)
ax.set(xlabel="Wall-clock time from process start (s)",ylabel="Online episode return",xlim=(0,None))
ax.set_title("Stream Q(λ) · CartPole-v1",loc="left",weight="bold")
ax.legend(loc="lower right");ax.grid(axis="y",alpha=.22);ax.spines[["right","top"]].set_visible(False)
fig.subplots_adjust(bottom=.20)
fig.text(.125,.045,"Mean ± 1 seed SD · 5 seeds · trailing 3,000 steps · single H100 · cold start included",fontsize=9)
for ext in ("png","pdf"):fig.savefig(root/f"wall_clock.{ext}",dpi=190,bbox_inches="tight")
fig,axes=plt.subplots(1,2,figsize=(10.2,4.5),sharey=True)
same_eval = all(by[f"scan{winner}",s,t] == by["vmap",s,t] for s in range(5) for t in times)
for mode in (("gym", f"scan{winner}") if same_eval else ("gym", f"scan{winner}", "vmap")):
    label,color,style=styles[mode]
    if same_eval and mode != "gym":
        label += " / vmap"
    values=np.array([[np.mean(list(by[mode,s,t].values())) for t in times] for s in range(5)])
    m,sd=values.mean(0),values.std(0,ddof=1)
    axes[0].fill_between(times,m-sd,m+sd,color=color,alpha=.12,linewidth=0)
    axes[0].plot(times,m,style,marker="o",color=color,label=label)
    axes[1].plot(times,values[4],style,marker="o",color=color,label=label)
for ax,title in zip(axes,("All training seeds · mean ± SD","Training seed 4")):
    ax.set_title(title,loc="left");ax.set_xlabel("Training checkpoint (steps)")
    ax.set_xticks(times,["10k","20k","25k","30k"]);ax.grid(axis="y",alpha=.22);ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Greedy episode return");axes[1].legend(fontsize=8)
fig.suptitle("Frozen policies in Gymnasium · 32 held-out resets per checkpoint",weight="bold")
fig.tight_layout()
for ext in ("png","pdf"):fig.savefig(root/f"greedy.{ext}",dpi=190,bbox_inches="tight")
