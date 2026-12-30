# -*- coding: utf-8 -*-
"""
论文图 4-2：不同邻居聚合策略在 RPI7317 和 NPInter2.0 上的五折性能对比
"""
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix, matthews_corrcoef

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "NPInter2", "src"))
from modelstudent import RPIStudentModel

agg_cn_map = {
    "weighted": "置信度加权平均",
    "gaosi": "置信度高斯核加权",
    "guiyihua": "置信度归一化加权",
    "zhijie": "直接平均",
    "nonb": "无邻居聚合",
}

datasets = {
    "RPI7317": os.path.join(REPO_ROOT, "RPI7317", "src"),
    "NPInter2.0": os.path.join(REPO_ROOT, "NPInter2", "src"),
}
aggregations = ["nonb", "weighted", "gaosi", "guiyihua", "zhijie"]
metrics = ["Accuracy", "Sensitivity", "Specificity", "Precision", "MCC"]
num_folds = 5
input_dim = 256
hidden_dim = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

chinese_font = None
if os.path.exists("C:\\Windows\\Fonts\\msyh.ttc"):
    chinese_font = fm.FontProperties(fname="C:\\Windows\\Fonts\\msyh.ttc")

data_all = {ds: {agg: np.zeros((num_folds, len(metrics))) for agg in aggregations} for ds in datasets.keys()}

for ds_name, base_dir in datasets.items():
    for agg in aggregations:
        processed_dir = os.path.join(base_dir, f"student_processed_{agg}")
        checkpoint_dir = os.path.join(base_dir, f"student_checkpoints_{agg}")

        for fold_idx in range(1, num_folds + 1):
            data_path = os.path.join(processed_dir, f"fold{fold_idx}_processed.pt")
            if not os.path.exists(data_path):
                print(f"跳过 {ds_name} {agg} Fold {fold_idx}: 找不到数据 {data_path}")
                continue
            data = torch.load(data_path, weights_only=False)
            val_x = data["val_x"].float()
            val_y = data["val_y"].float()

            model = RPIStudentModel(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
            checkpoint_path = os.path.join(checkpoint_dir, f"student_fold{fold_idx}_best.pth")
            if not os.path.exists(checkpoint_path):
                print(f"跳过 {ds_name} {agg} Fold {fold_idx}: 找不到模型 {checkpoint_path}")
                continue
            model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
            model.eval()

            with torch.no_grad():
                logits = model(val_x.to(device))
                y_pred = (torch.sigmoid(logits) > 0.5).cpu().numpy().flatten()
                y_true = val_y.numpy()

            acc = accuracy_score(y_true, y_pred)
            r = recall_score(y_true, y_pred)
            p = precision_score(y_true, y_pred)
            mcc = matthews_corrcoef(y_true, y_pred)
            cm = confusion_matrix(y_true, y_pred)
            s = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm.size == 4 and (cm[0, 0] + cm[0, 1]) > 0) else 0

            data_all[ds_name][agg][fold_idx - 1] = [acc, r, s, p, mcc]

fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharey=False)
colors = ["#D5A3DC", "#F7DB70", "#EABEBF", "#75CCE8", "#A5DFE5"]
subfig_labels = ["a", "b"]
dataset_names = ["RPI7317", "NPInter2.0"]

for idx, ds_name in enumerate(datasets.keys()):
    ax = axes[idx]
    x = np.arange(len(aggregations))
    y_min, y_max = 1.0, 0.0

    for mi, metric in enumerate(metrics):
        means = [np.mean(data_all[ds_name][agg][:, mi]) for agg in aggregations]
        stds = [np.std(data_all[ds_name][agg][:, mi]) for agg in aggregations]

        y_min = min(y_min, min(np.array(means) - np.array(stds)))
        y_max = max(y_max, max(np.array(means) + np.array(stds)))

        ax.plot(x, means, marker="o", color=colors[mi], label=metric if idx == 0 else "")
        ax.fill_between(x, np.array(means) - np.array(stds), np.array(means) + np.array(stds), color=colors[mi], alpha=0.2)

    ax.set_xticks(x)
    label_kwargs = {"fontproperties": chinese_font, "fontsize": 16} if chinese_font else {"fontsize": 16}
    ax.set_xticklabels([agg_cn_map[agg] for agg in aggregations], **label_kwargs)
    ax.set_xlim(-0.5, len(aggregations) - 0.5)
    ax.set_ylim(y_min - 0.01, y_max + 0.01)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    ax.text(0.02, 0.95, subfig_labels[idx], transform=ax.transAxes,
            fontsize=18, fontweight="bold", va="top", ha="left")
    ax.text(0.5, -0.15, dataset_names[idx], transform=ax.transAxes, ha="center", **label_kwargs)
    ax.tick_params(axis="x", labelsize=16)
    ax.tick_params(axis="y", labelsize=16)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=14)

plt.tight_layout(rect=[0, 0, 1, 0.95])
out_dir = os.path.join(REPO_ROOT, "scripts", "figures")
os.makedirs(out_dir, exist_ok=True)
plt.savefig(os.path.join(out_dir, "aggregation_strategies.png"), dpi=300)
plt.show()
