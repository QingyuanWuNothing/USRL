"""Plot sample mean and training-seed SD on a measured training-time axis."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
tasks = ("MountainCar-v0", "Acrobot-v1")
figures = {name: plt.subplots(1,2,figsize=(10.8,4.2)) for name in ("online","greedy")}
colors = {"official": "#ab541b", "vmap": "#69439d"}
labels = {"official":"Official · PyTorch (one seed)", "vmap":"USRL · JAX (five parallel seeds)"}
per_seed = []
for col,task in enumerate(tasks):
    folder = root/task
    with (folder/"evaluation.csv").open() as file:
        evals = {(r["mode"], int(r["train_seed"]), int(r["step"]), int(r["eval_seed"])): int(r["return"])
                 for r in csv.DictReader(file)}
    assert len(evals) == 60*32
    for mode in ("official","scalar","vmap"):
        curves = []
        frozen = []
        times = []
        for seed in range(5):
            base = folder/"runs"/mode
            if mode != "vmap":
                base /= f"seed-{seed}"
            dest = base if mode=="official" else base/f"seed-{seed}"
            steps, clock = np.loadtxt(base/"timing.csv",delimiter=",",skiprows=1).T
            np.testing.assert_array_equal(steps,np.arange(1000,30001,1000))
            elapsed = json.loads((base/"trial.json").read_text())["elapsed"]
            assert elapsed >= clock[-1] and np.all(np.diff(clock)>0)
            clock[-1] = elapsed
            ends, returns = np.loadtxt(dest/"episodes.csv",delimiter=",",skiprows=1).T
            lengths = np.diff(np.r_[0,ends])
            assert np.all((lengths>=1)&(lengths<=1000)) and 30000-ends[-1]<1000
            assert np.all((-returns==lengths) | ((task=="Acrobot-v1") & (1-returns==lengths)))
            score=[np.mean(returns[(ends>step-3000)&(ends<=step)]) for step in steps]
            curves.append((clock,score))
            ckpts = [10000,20000,25000,30000]
            times.append(clock[[s//1000-1 for s in ckpts]])
            policy_scores=[[evals[mode,seed,s,e] for e in range(10000,10032)] for s in ckpts]
            frozen.append(np.mean(policy_scores,axis=1))
            per_seed.append(dict(task=task,mode=mode,seed=seed,seconds=elapsed,
                                 online=returns[ends>25000].mean(),greedy=frozen[-1][-1]))
        if mode in colors:
            grid=np.linspace(max(c[0][0] for c in curves),min(c[0][-1] for c in curves),400)
            assert len(grid)>0 and grid[-1]>grid[0]
            online=np.array([np.interp(grid,t,y) for t,y in curves])
            for name,x,y in (("online",grid,online),("greedy",np.mean(times,axis=0),np.asarray(frozen))):
                ax=figures[name][1][col]
                mean=y.mean(0)
                sd=y.std(0,ddof=1)
                ax.plot(x,mean,color=colors[mode],label=labels[mode],lw=2.3,marker="o" if name=="greedy" else None)
                ax.fill_between(x,mean-sd,mean+sd,color=colors[mode],alpha=.16,linewidth=0)
                ax.set(title=task,xlabel="Training wall-clock time (s)",xlim=(0,None))
                ax.grid(axis="y",alpha=.22)
                ax.spines[["top","right"]].set_visible(False)
        rows=[r for r in per_seed if r["task"]==task and r["mode"]==mode]
        print(task,mode, {k:(round(np.mean([r[k] for r in rows]),2),round(np.std([r[k] for r in rows],ddof=1),2)) for k in ("seconds","online","greedy")})
with (root/"per_seed.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=per_seed[0])
    writer.writeheader()
    writer.writerows(per_seed)
for name,(fig,axes) in figures.items():
    axes[0].set_ylabel("Online episode return" if name=="online" else "Held-out greedy episode return")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    fig.subplots_adjust(top=.80,bottom=.15,wspace=.28)
    for ext in ("png","pdf"):
        fig.savefig(root/f"{name}.{ext}",bbox_inches="tight",dpi=180)
