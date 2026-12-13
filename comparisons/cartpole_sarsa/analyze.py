"""Compare Stream SARSA implementations using measured wall-clock milestones."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
runs = root / "runs"
methods = {
    "official": ("Official · PyTorch", "#ae511b"),
    "scalar": ("USRL · scan250, one seed", "#127d7d"),
    "vmap": ("USRL · scan250, five seeds", "#7641ae"),
}
rows = []
online = {}
groups = {}
for method in methods:
    online[method] = []
    durations = []
    for seed in range(5):
        trial = runs / method
        if method != "vmap":
            trial = trial / f"seed-{seed}"
        dest = trial if method == "official" else trial / f"seed-{seed}"
        meta = json.loads((trial / "trial.json").read_text())
        expected = hashlib.sha256((root.parent / f"cartpole_streamq/runs/seed-{seed}/initial.npz").read_bytes()).hexdigest()
        assert meta["hashes"][meta["seeds"].index(seed)] == expected
        ends, returns = np.loadtxt(dest / "episodes.csv", delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(np.diff(np.r_[0, ends]), returns)
        assert (returns <= 1000).all() and 0 <= 30000-ends[-1] < 1000
        steps, elapsed = np.loadtxt(trial / "timing.csv", delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(steps,np.arange(1000,30001,1000))
        assert meta["elapsed"] >= elapsed[-1]
        elapsed[-1] = meta["elapsed"]
        assert np.all(np.diff(elapsed) > 0)
        score = np.array([returns[(ends > t-3000) & (ends <= t)].mean() for t in steps])
        assert np.isfinite(score).all()
        hit = score >= 900
        idx = np.flatnonzero(hit[2:] & hit[1:-1] & hit[:-2])
        online[method].append((elapsed, score))
        durations.append(elapsed[-1])
        rows.append(dict(method=method, seed=seed, seconds=elapsed[-1], first_1k=elapsed[0],
                         steady_seed_sps=24000/(elapsed[28]-elapsed[4]),
                         confirm900=elapsed[idx[0]+2] if len(idx) else np.nan,
                         final_online=returns[ends>25000].mean()))
    groups[method] = durations[0] if method=="vmap" else sum(durations)
with (root/"evaluation.csv").open() as f:
    values = {}
    for row in csv.DictReader(f):
        key = (row["mode"],int(row["train_seed"]),int(row["step"]))
        values.setdefault(key,{})[int(row["eval_seed"])]=int(row["return"])
assert len(values)==60 and all(set(x)==set(range(10000,10032)) for x in values.values())
for row in rows:
    for t in (10000,20000,25000,30000):
        row[f"greedy_{t}"]=np.mean(list(values[row["method"],row["seed"],t].values()))
with (root/"per_seed.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for m in methods:
    rr=[r for r in rows if r["method"]==m]
    print(m,"group_seconds",round(groups[m],3))
    for key in ("seconds","first_1k","final_online","confirm900","greedy_30000"):
        v=np.array([r[key] for r in rr])
        v=v[np.isfinite(v)]
        if v.size:
            print(key,"mean/sd/median/n",round(v.mean(),3),round(v.std(ddof=1),3) if len(v)>1 else "-",round(np.median(v),3),len(v))
        else:
            print(key,"0 reached")
    print("final per seed",[(round(r["final_online"]),round(r["greedy_30000"])) for r in rr])

fig,ax=plt.subplots(figsize=(8.9,5))
for m in ("official", "vmap"):
    label, color = methods[m]
    curves=online[m]
    grid=np.linspace(max(t[0] for t,_ in curves),min(t[-1] for t,_ in curves),400)
    assert grid[-1]>grid[0]
    vals=np.array([np.interp(grid,t,y) for t,y in curves])
    avg,sd=vals.mean(axis=0),vals.std(axis=0,ddof=1)
    ax.plot(grid,avg,color=color,lw=2.6,label=label)
    ax.fill_between(grid,avg-sd,avg+sd,color=color,alpha=.17,linewidth=0)
ax.set(xlabel="Wall-clock time from process start (seconds)",ylabel="Mean online episode return",xlim=(0,None))
ax.set_title("Stream SARSA(λ) · CartPole-v1",loc="left",weight="bold",fontsize=16)
ax.legend(loc="lower right");ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.22)
fig.subplots_adjust(bottom=.21)
fig.text(.125,.045,"Mean ± 1 SD across 5 seeds · trailing 3,000 steps · one H100 · cold start included",fontsize=9)
for ext in ("png","pdf"):
    fig.savefig(root/f"wall_clock.{ext}",dpi=200,bbox_inches="tight")
fig,ax=plt.subplots(figsize=(7.6,4.7))
ts=(10000,20000,25000,30000)
for m in ("official","vmap"):
    label,color=methods[m]
    v=np.array([[r[f"greedy_{t}"] for t in ts] for r in rows if r["method"]==m])
    a,sd=v.mean(0),v.std(0,ddof=1)
    times = np.mean([elapsed[[t // 1000 - 1 for t in ts]] for elapsed, _ in online[m]], axis=0)
    ax.plot(times,a,marker="o",label=label,color=color)
    ax.fill_between(times,a-sd,a+sd,color=color,alpha=.17,linewidth=0)
ax.set(xlabel="Mean training wall-clock time (seconds)",ylabel="Mean greedy episode return",xlim=(0,None))
ax.set_title("Frozen Stream SARSA(λ) policies · Gymnasium",loc="left",weight="bold")
ax.legend();ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.2)
fig.subplots_adjust(bottom=.20)
fig.text(.125,.04,"32 paired held-out resets per checkpoint · shading is ± 1 training-seed SD",fontsize=9)
for ext in ("png","pdf"):
    fig.savefig(root/f"greedy.{ext}",dpi=200,bbox_inches="tight")
