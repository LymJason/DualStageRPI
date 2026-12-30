# -*- coding: utf-8 -*-
"""
论文图 4-3：NPInter5.0 未见分子泛化测试性能对比（AUROC / AUPRC）
"""
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

models = ["NPI-GNN", "IPMiner", "RPITER", "ZHMolGraph", "DualStageRPI"]
auroc = [0.511, 0.664, 0.727, 0.798, 0.7254]
auprc = [0.520, 0.739, 0.774, 0.820, 0.7514]

color_auroc = "#62A9C8"
color_auprc = "#F3CCDB"

rcParams["font.family"] = "Arial"
rcParams["axes.unicode_minus"] = False

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars_auroc = ax.bar(x - width / 2, auroc, width, label="AUROC", color=color_auroc)
bars_auprc = ax.bar(x + width / 2, auprc, width, label="AUPRC", color=color_auprc)

for bar in bars_auroc:
    height = bar.get_height()
    ax.annotate(f"{height:.3f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=12)

for bar in bars_auprc:
    height = bar.get_height()
    ax.annotate(f"{height:.3f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=12)

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=14)
ax.tick_params(axis="y", labelsize=14)
ax.set_ylim(0, 1)
ax.legend(fontsize=12)
ax.yaxis.grid(False)

plt.tight_layout()
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(out_dir, exist_ok=True)
plt.savefig(os.path.join(out_dir, "npinter5_comparison.png"), dpi=300)
plt.show()
