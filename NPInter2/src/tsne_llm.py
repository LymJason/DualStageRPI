# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
def visualize_student_global_4colors():
    config = {
        "data_path": "./student_processed_global_proj/fold1_processed.pt",
        "fold": 1
    }

    if not os.path.exists(config["data_path"]):
        print(f"找不到数据文件: {config['data_path']}")
        return

    print(f"正在加载 Fold {config['fold']} 数据并拆分维度...")
    data = torch.load(config["data_path"], map_location='cpu')

    # val_x 形状为 [N, 256]
    val_x = data['val_x']
    val_y = data['val_y'].numpy()

    # 1. 拆分特征 (前 128 是 RNA, 后 128 是 Prot)
    rna_feats = val_x[:, :128].numpy()
    prot_feats = val_x[:, 128:].numpy()

    # 2. 准备全量数据和标签信息
    # 每一个 pair 拆成两个点，所以总点数是 2 * N
    all_feats = np.vstack([rna_feats, prot_feats])

    # 构建 4 种颜色的标签信息
    plot_info = []
    for label in val_y:
        prefix = "Pos" if label == 1 else "Neg"
        plot_info.append(f"{prefix}_RNA")
    for label in val_y:
        prefix = "Pos" if label == 1 else "Neg"
        plot_info.append(f"{prefix}_Prot")

    print(f"执行 t-SNE... 总点数: {len(all_feats)}")
    tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca', max_iter=1000)
    X_2d = tsne.fit_transform(all_feats)

    # 3. 绘图
    plt.figure(figsize=(12, 10))

    # 颜色与形状配置 (参考你上传的 Teacher 效果图)
    color_cfg = {
        'Pos_RNA': '#FF9900', 'Pos_Prot': '#FF0000',  # 橙色圆点 / 红色三角
        'Neg_RNA': '#66CCFF', 'Neg_Prot': '#000080'  # 天蓝圆点 / 深蓝倒三角
    }
    marker_cfg = {
        'Pos_RNA': 'o', 'Pos_Prot': '^',
        'Neg_RNA': 'o', 'Neg_Prot': 'v'
    }

    for label in color_cfg:
        idx = [i for i, l in enumerate(plot_info) if l == label]
        if not idx: continue

        plt.scatter(
            X_2d[idx, 0], X_2d[idx, 1],
            c=color_cfg[label],
            label=label,
            marker=marker_cfg[label],
            alpha=0.6,
            s=25 if "RNA" in label else 45,
            edgecolors='white' if "Prot" in label else 'none',
            linewidths=0.5
        )

    plt.title(f"语言模型 - RNA蛋白质各自表征 - Fold {config['fold']}")
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.3)

    print("可视化完成。")
    plt.show()


if __name__ == "__main__":
    visualize_student_global_4colors()