# -*- coding: utf-8 -*-
"""
论文图 4-5：样本特征空间的 UMAP 可视化对比
对比：a) 一阶段编码预训练 + 二阶段  b) 一阶段模型  c) 语言模型编码 + 二阶段
"""
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import umap
from modelstudent import RPIStudentModel

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
    "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def run_umap(features):
    features = StandardScaler().fit_transform(features)
    reducer = umap.UMAP(
        n_neighbors=35,
        min_dist=0.18,
        n_components=2,
        metric="euclidean",
        random_state=42
    )
    return reducer.fit_transform(features)


def extract_feature(model, feat):
    with torch.no_grad():
        h = model.classifier[0](feat)
        h = model.classifier[1](h)
    return h


def extract_processed_features(data_path, model_path, input_dim=256, hidden_dim=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RPIStudentModel(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    model.eval()

    data = torch.load(data_path, map_location=device, weights_only=False)
    val_x = data["val_x"].to(device)
    labels = data["val_y"].cpu().numpy()

    feat = extract_feature(model, val_x)
    return feat.cpu().numpy(), labels


def plot_panel(ax, x2d, labels, title, panel, xlim, ylim):
    neg_color = "#9DC7DD"
    pos_color = "#9ED17B"

    rng = np.random.default_rng(42)
    order = rng.permutation(len(labels))
    x_plot = x2d[order]
    y_plot = labels[order]

    ax.scatter(
        x_plot[y_plot == 0, 0], x_plot[y_plot == 0, 1],
        s=7, c=neg_color, alpha=0.18, linewidths=0, edgecolors="none", rasterized=True, label="负样本"
    )
    ax.scatter(
        x_plot[y_plot == 1, 0], x_plot[y_plot == 1, 1],
        s=7, c=pos_color, alpha=0.18, linewidths=0, edgecolors="none", rasterized=True, label="正样本"
    )
    ax.scatter(
        x_plot[y_plot == 0, 0], x_plot[y_plot == 0, 1],
        s=3.8, c=neg_color, alpha=0.42, linewidths=0, edgecolors="none", rasterized=True
    )
    ax.scatter(
        x_plot[y_plot == 1, 0], x_plot[y_plot == 1, 1],
        s=3.8, c=pos_color, alpha=0.42, linewidths=0, edgecolors="none", rasterized=True
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.text(-0.12, 1.08, panel, transform=ax.transAxes, fontsize=24, fontweight="bold")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=8)
    ax.set_xlabel("UMAP维度1", fontsize=14)
    ax.set_ylabel("UMAP维度2", fontsize=14)
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=12, width=0.9, length=3.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)


def main():
    os.makedirs("./img", exist_ok=True)

    configs = [
        {
            "name": "一阶段编码预训练 + 二阶段",
            "panel": "a",
            "data_path": "./student_processed_zhijie/fold1_processed.pt",
            "model_path": "./student_checkpoints_zhijie/student_fold1_best.pth",
            "input_dim": 256,
            "hidden_dim": 128,
        },
        {
            "name": "一阶段模型",
            "panel": "b",
            "data_path": "./student_processed_nonb/fold1_processed.pt",
            "model_path": "./student_checkpoints_nonb/student_fold1_best.pth",
            "input_dim": 256,
            "hidden_dim": 128,
        },
        {
            "name": "语言模型编码 + 二阶段",
            "panel": "c",
            "data_path": "./student_processed_llm/fold1_processed.pt",
            "model_path": "./student_checkpoints_llm/student_fold1_best.pth",
            "input_dim": 256,
            "hidden_dim": 128,
        },
    ]

    results = []
    for cfg in configs:
        print(f"处理：{cfg['name']}")
        feat, labels = extract_processed_features(
            cfg["data_path"], cfg["model_path"], cfg["input_dim"], cfg["hidden_dim"]
        )
        print(f"特征形状: {feat.shape}, 标签数量: {len(labels)}")
        x2d = run_umap(feat)
        results.append((cfg, x2d, labels))

    all_x = np.concatenate([r[1][:, 0] for r in results])
    all_y = np.concatenate([r[1][:, 1] for r in results])
    x_margin = (all_x.max() - all_x.min()) * 0.08
    y_margin = (all_y.max() - all_y.min()) * 0.08
    xlim = (all_x.min() - x_margin, all_x.max() + x_margin)
    ylim = (all_y.min() - y_margin, all_y.max() + y_margin)

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    for ax, (cfg, x2d, labels) in zip(axes, results):
        plot_panel(ax, x2d, labels, cfg["name"], cfg["panel"], xlim, ylim)

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#9DC7DD",
                   markeredgecolor="none", markersize=11, label="负样本"),
        plt.Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#9ED17B",
                   markeredgecolor="none", markersize=11, label="正样本"),
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=2, fontsize=20, frameon=False,
        handletextpad=0.8, columnspacing=3.2, bbox_to_anchor=(0.5, 0.965)
    )

    plt.tight_layout(w_pad=1.8, rect=[0, 0, 1, 0.88])
    plt.savefig("./img/umap_sand_style.png", dpi=300, bbox_inches="tight")
    plt.savefig("./img/umap_sand_style.pdf", bbox_inches="tight")
    print("已保存：./img/umap_sand_style.png 和 ./img/umap_sand_style.pdf")
    plt.show()


if __name__ == "__main__":
    main()
