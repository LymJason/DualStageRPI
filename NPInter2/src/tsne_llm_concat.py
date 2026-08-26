# import os
# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.manifold import TSNE
# from sklearn.preprocessing import StandardScaler
# from scipy.stats import gaussian_kde
# from modelstudent import RPIStudentModel


# # =========================
# # 字体设置
# # =========================
# plt.rcParams["font.sans-serif"] = [
#     "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
#     "Arial Unicode MS", "DejaVu Sans"
# ]
# plt.rcParams["axes.unicode_minus"] = False
# plt.rcParams["pdf.fonttype"] = 42
# plt.rcParams["ps.fonttype"] = 42


# def run_tsne(features):
#     features = StandardScaler().fit_transform(features)

#     tsne = TSNE(
#         n_components=2,
#         perplexity=50,
#         early_exaggeration=12,
#         learning_rate="auto",
#         init="pca",
#         random_state=42,
#         max_iter=1000
#     )

#     return tsne.fit_transform(features)


# def extract_hidden_feature(model, feat):
#     """
#     新版 student model:
#     classifier = Linear(256,128) -> ReLU -> Dropout -> Linear(128,1)

#     这里提取 Linear + ReLU 后的 128 维隐藏特征用于 t-SNE。
#     """
#     hidden = model.classifier[0](feat)
#     hidden = model.classifier[1](hidden)
#     return hidden


# def extract_processed_features(data_path, model_path, input_dim=256, hidden_dim=128):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     model = RPIStudentModel(
#         input_dim=input_dim,
#         hidden_dim=hidden_dim
#     ).to(device)

#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.eval()

#     data = torch.load(data_path, map_location=device)
#     val_x = data["val_x"].to(device)
#     labels = data["val_y"].cpu().numpy()

#     with torch.no_grad():
#         feat = extract_hidden_feature(model, val_x)

#     return feat.cpu().numpy(), labels


# def get_density(points):
#     """
#     计算二维点的 KDE 密度。
#     如果点数过少或 KDE 失败，则返回全 0，避免程序中断。
#     """
#     if len(points) < 3:
#         return np.zeros(len(points))

#     try:
#         kde = gaussian_kde(points.T)
#         density = kde(points.T)
#     except Exception:
#         density = np.zeros(len(points))

#     return density


# def plot_panel(ax, x2d, labels, title, panel, global_xlim, global_ylim):
#     neg_color = "#9DC7DD"   # 负样本：浅蓝
#     pos_color = "#9ED17B"   # 正样本：浅绿

#     x_neg = x2d[labels == 0]
#     x_pos = x2d[labels == 1]

#     density_neg = get_density(x_neg)
#     density_pos = get_density(x_pos)

#     # 低密度先画，高密度后画
#     idx_neg = np.argsort(density_neg)
#     idx_pos = np.argsort(density_pos)

#     x_neg_sorted = x_neg[idx_neg]
#     x_pos_sorted = x_pos[idx_pos]
#     density_neg_sorted = density_neg[idx_neg]
#     density_pos_sorted = density_pos[idx_pos]

#     # 基础散点层
#     ax.scatter(
#         x_neg_sorted[:, 0],
#         x_neg_sorted[:, 1],
#         s=5,
#         c=neg_color,
#         alpha=0.35,
#         linewidths=0,
#         edgecolors="none",
#         rasterized=True,
#         label="负样本"
#     )

#     ax.scatter(
#         x_pos_sorted[:, 0],
#         x_pos_sorted[:, 1],
#         s=5,
#         c=pos_color,
#         alpha=0.35,
#         linewidths=0,
#         edgecolors="none",
#         rasterized=True,
#         label="正样本"
#     )

#     # =========================
#     # 高密度区域覆盖增强
#     # 绿色富集区：蓝色覆盖更明显
#     # 蓝色富集区：绿色覆盖更明显
#     # =========================
#     neg_threshold = np.percentile(density_neg_sorted, 70) if len(density_neg_sorted) > 0 else 0
#     pos_threshold = np.percentile(density_pos_sorted, 70) if len(density_pos_sorted) > 0 else 0

#     high_neg = x_neg_sorted[density_neg_sorted >= neg_threshold]
#     high_pos = x_pos_sorted[density_pos_sorted >= pos_threshold]

#     # 先画蓝色高密度，再画绿色高密度
#     ax.scatter(
#         high_neg[:, 0],
#         high_neg[:, 1],
#         s=6,
#         c=neg_color,
#         alpha=0.75,
#         linewidths=0,
#         edgecolors="none",
#         rasterized=True
#     )

#     ax.scatter(
#         high_pos[:, 0],
#         high_pos[:, 1],
#         s=6,
#         c=pos_color,
#         alpha=0.75,
#         linewidths=0,
#         edgecolors="none",
#         rasterized=True
#     )

#     # 再补一层反向覆盖，用于突出混叠区域
#     ax.scatter(
#         high_neg[:, 0],
#         high_neg[:, 1],
#         s=4,
#         c=neg_color,
#         alpha=0.55,
#         linewidths=0,
#         edgecolors="none",
#         rasterized=True
#     )

#     ax.scatter(
#         high_pos[:, 0],
#         high_pos[:, 1],
#         s=4,
#         c=pos_color,
#         alpha=0.55,
#         linewidths=0,
#         edgecolors="none",
#         rasterized=True
#     )

#     ax.set_xlim(global_xlim)
#     ax.set_ylim(global_ylim)

#     ax.text(
#         -0.12,
#         1.08,
#         panel,
#         transform=ax.transAxes,
#         fontsize=22,
#         fontweight="bold"
#     )

#     ax.set_title(title, fontsize=14, fontweight="bold", pad=8)
#     ax.set_xlabel("t-SNE维度1", fontsize=12)
#     ax.set_ylabel("t-SNE维度2", fontsize=12)

#     ax.grid(False)
#     ax.tick_params(axis="both", labelsize=10, width=0.8, length=3)

#     ax.spines["top"].set_visible(False)
#     ax.spines["right"].set_visible(False)
#     ax.spines["left"].set_linewidth(0.9)
#     ax.spines["bottom"].set_linewidth(0.9)


# def main():
#     os.makedirs("./img", exist_ok=True)

#     configs = [
#         {
#             "name": "一阶段编码预训练 + 二阶段",
#             "panel": "a",
#             "data_path": "./student_processed_zhijie/fold1_processed.pt",
#             "model_path": "./student_checkpoints_zhijie/student_fold1_best.pth",
#             "input_dim": 256,
#             "hidden_dim": 128
#         },
#         {
#             "name": "一阶段模型",
#             "panel": "b",
#             "data_path": "./student_processed_nonb/fold1_processed.pt",
#             "model_path": "./student_checkpoints_nonb/student_fold1_best.pth",
#             "input_dim": 256,
#             "hidden_dim": 128
#         },
#         {
#             "name": "语言模型编码 + 二阶段",
#             "panel": "c",
#             "data_path": "./student_processed_llm/fold1_processed.pt",
#             "model_path": "./student_checkpoints_llm/student_fold1_best.pth",
#             "input_dim": 256,
#             "hidden_dim": 128
#         }
#     ]

#     results = []

#     for cfg in configs:
#         print(f"处理：{cfg['name']}")

#         feat, labels = extract_processed_features(
#             data_path=cfg["data_path"],
#             model_path=cfg["model_path"],
#             input_dim=cfg["input_dim"],
#             hidden_dim=cfg["hidden_dim"]
#         )

#         print(f"特征形状: {feat.shape}, 标签数量: {len(labels)}")

#         x2d = run_tsne(feat)
#         results.append((cfg, x2d, labels))

#     # =========================
#     # 统一三张图的坐标范围
#     # =========================
#     all_x = np.concatenate([item[1][:, 0] for item in results])
#     all_y = np.concatenate([item[1][:, 1] for item in results])

#     x_margin = (all_x.max() - all_x.min()) * 0.05
#     y_margin = (all_y.max() - all_y.min()) * 0.05

#     global_xlim = (all_x.min() - x_margin, all_x.max() + x_margin)
#     global_ylim = (all_y.min() - y_margin, all_y.max() + y_margin)

#     fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))

#     for ax, (cfg, x2d, labels) in zip(axes, results):
#         plot_panel(
#             ax=ax,
#             x2d=x2d,
#             labels=labels,
#             title=cfg["name"],
#             panel=cfg["panel"],
#             global_xlim=global_xlim,
#             global_ylim=global_ylim
#         )

#     handles, legend_labels = axes[0].get_legend_handles_labels()

#     fig.legend(
#         handles,
#         legend_labels,
#         loc="upper center",
#         ncol=2,
#         fontsize=14,
#         frameon=False,
#         markerscale=3.0,
#         handletextpad=0.6,
#         columnspacing=2.0,
#         bbox_to_anchor=(0.5, 1.03)
#     )

#     plt.tight_layout(w_pad=1.2, rect=[0, 0, 1, 0.93])

#     plt.savefig("./img/tsne_sand_style.png", dpi=300, bbox_inches="tight")
#     plt.savefig("./img/tsne_sand_style.pdf", bbox_inches="tight")

#     print("已保存：./img/tsne_sand_style.png")
#     print("已保存：./img/tsne_sand_style.pdf")

#     plt.show()


# if __name__ == "__main__":
#     main()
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
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    data = torch.load(data_path, map_location=device)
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

    # 先画一层极淡底色，形成沙画感
    ax.scatter(
        x_plot[y_plot == 0, 0],
        x_plot[y_plot == 0, 1],
        s=7,
        c=neg_color,
        alpha=0.18,
        linewidths=0,
        edgecolors="none",
        rasterized=True,
        label="负样本"
    )

    ax.scatter(
        x_plot[y_plot == 1, 0],
        x_plot[y_plot == 1, 1],
        s=7,
        c=pos_color,
        alpha=0.18,
        linewidths=0,
        edgecolors="none",
        rasterized=True,
        label="正样本"
    )

    # 再画一层主体点，轻微增强，但不额外高亮
    ax.scatter(
        x_plot[y_plot == 0, 0],
        x_plot[y_plot == 0, 1],
        s=3.8,
        c=neg_color,
        alpha=0.42,
        linewidths=0,
        edgecolors="none",
        rasterized=True
    )

    ax.scatter(
        x_plot[y_plot == 1, 0],
        x_plot[y_plot == 1, 1],
        s=3.8,
        c=pos_color,
        alpha=0.42,
        linewidths=0,
        edgecolors="none",
        rasterized=True
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.text(
        -0.12, 1.08,
        panel,
        transform=ax.transAxes,
        fontsize=24,
        fontweight="bold"
    )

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
            "hidden_dim": 128
        },
        {
            "name": "一阶段模型",
            "panel": "b",
            "data_path": "./student_processed_nonb/fold1_processed.pt",
            "model_path": "./student_checkpoints_nonb/student_fold1_best.pth",
            "input_dim": 256,
            "hidden_dim": 128
        },
        {
            "name": "语言模型编码 + 二阶段",
            "panel": "c",
            "data_path": "./student_processed_llm/fold1_processed.pt",
            "model_path": "./student_checkpoints_llm/student_fold1_best.pth",
            "input_dim": 256,
            "hidden_dim": 128
        }
    ]

    results = []

    for cfg in configs:
        print(f"处理：{cfg['name']}")

        feat, labels = extract_processed_features(
            cfg["data_path"],
            cfg["model_path"],
            cfg["input_dim"],
            cfg["hidden_dim"]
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
        plt.Line2D(
            [0], [0],
            marker="o",
            linestyle="",
            markerfacecolor="#9DC7DD",
            markeredgecolor="none",
            markersize=11,
            label="负样本"
        ),
        plt.Line2D(
            [0], [0],
            marker="o",
            linestyle="",
            markerfacecolor="#9ED17B",
            markeredgecolor="none",
            markersize=11,
            label="正样本"
        )
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        fontsize=20,
        frameon=False,
        handletextpad=0.8,
        columnspacing=3.2,
        bbox_to_anchor=(0.5, 0.965)
    )

    plt.tight_layout(w_pad=1.8, rect=[0, 0, 1, 0.88])

    plt.savefig("./img/umap_sand_style.png", dpi=300, bbox_inches="tight")
    plt.savefig("./img/umap_sand_style.pdf", bbox_inches="tight")

    print("已保存：./img/umap_sand_style.png")
    print("已保存：./img/umap_sand_style.pdf")

    plt.show()


if __name__ == "__main__":
    main()