"""Reproduce the held-out comparison charts from saved results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT/"results/evaluation.json").read_text())
colors = {"observed":"#182f44", "cvae":"#007f83", "cvae_raw":"#79babd",
          "historical":"#786880", "gaussian":"#b17e50"}
labels = {"observed":"Observed", "cvae":"Calibrated CVAE", "cvae_raw":"Raw CVAE",
          "historical":"Historical blocks", "gaussian":"Gaussian"}
regimes = list(data["groups"])
fig, ax = plt.subplots(figsize=(8.6,3.5))
for i,(method,color) in enumerate(colors.items()):
    p05 = [data["groups"][r]["methods"][method]["portfolios"]["equal_weight"]
           ["summary"]["p05_return"]*100 for r in regimes]
    positions = np.arange(len(regimes))+(i-2)*.15
    ax.bar(positions,p05,.14,label=labels[method],color=color)
ax.set_xticks(range(3),["Normal","High volatility","After selloff"])
ax.set_ylabel("Fifth-percentile return (%)")
ax.axhline(0,color="#182f44",lw=.7)
ax.set_ylim(-20,1)
ax.grid(axis="y",alpha=.18)
ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=5,frameon=False,fontsize=8)
fig.tight_layout()
fig.savefig(ROOT/"results/tail_comparison.png",dpi=170)
plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(8.6,3.1),sharey=True)
for ax,portfolio,title in zip(axes,["equal_weight","technology_tilt"],
                              ["Equal weight","Technology tilt"]):
    fan = np.array(data["groups"]["selloff"]["methods"]["cvae"]["portfolios"][portfolio]["wealth_fan"])
    ax.fill_between(range(64),fan[0],fan[2],color="#92cccd",alpha=.55,label="5th–95th percentiles")
    ax.plot(fan[1],color="#007f83",lw=2,label="Median")
    ax.axhline(1,color="#182f44",lw=.8,ls=":")
    ax.set(title=title,xlabel="Trading session")
    ax.grid(alpha=.18)
axes[0].set_ylabel("Wealth (starts at 1)")
axes[0].legend(loc="upper left",fontsize=8,frameon=False)
fig.tight_layout()
fig.savefig(ROOT/"results/selloff_wealth_fan.png",dpi=170)
