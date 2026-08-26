# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def visualize_student_zhijie_4colors():
    config = {
        # 对应 preprocess_student_features_zhijie.py 生成的聚合特征文件
        "data_path": "./student_processed_zhijie/fold1_processed.pt",
        "fold": 1
    }

    if not os.path.exists(config["data_path"]):
        print(f"找不到数据文件: {config['data_path']}，请先运行预处理脚本。")
        return

    print(f"正在读取 Fold {config['fold']} 验证集并拆分模态...")
    # 加载包含 val_x [N, 256] 和 val_y [N] 的字典
    data = torch.load(config["data_path"], map_location='cpu')

    val_x = data['val_x']  # 形状为 [N, 256]
    val_y = data['val_y'].numpy()

    # 1. 拆分特征：前 128 维是 RNA, 后 128 维是 Protein
    rna_feats = val_x[:, :128].numpy()
    prot_feats = val_x[:, 128:].numpy()

    # 2. 准备 t-SNE 输入数据：将所有分子表征堆叠在一起
    # 总点数为 2 * N
    all_feats = np.vstack([rna_feats, prot_feats])

    # 构建 4 种类型的标签信息
    plot_info = []
    # 前 N 个点是 RNA
    for label in val_y:
        plot_info.append(f"{'Pos' if label == 1 else 'Neg'}_RNA")
    # 后 N 个点是 Protein
    for label in val_y:
        plot_info.append(f"{'Pos' if label == 1 else 'Neg'}_Prot")

    print(f"开始执行 t-SNE 降维 (总点数: {len(all_feats)})...")
    tsne = TSNE(n_components=2, perplexity=40, random_state=42, init='pca', max_iter=1000)
    X_2d = tsne.fit_transform(all_feats)

    # 3. 绘图配置
    plt.figure(figsize=(12, 10))

    # 颜色与形状参考 Teacher 可视化风格
    color_cfg = {
        'Pos_RNA': '#FF9900', 'Pos_Prot': '#FF0000',  # 暖色：正样本 RNA (橙) / Prot (红)
        'Neg_RNA': '#66CCFF', 'Neg_Prot': '#000080'  # 冷色：负样本 RNA (浅蓝) / Prot (深蓝)
    }
    marker_cfg = {
        'Pos_RNA': 'o', 'Pos_Prot': '^',
        'Neg_RNA': 'o', 'Neg_Prot': 'v'
    }

    # 绘制 4 种类型的点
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

    plt.title(f"子图聚合 - RNA 蛋白质各自特征 - Fold {config['fold']}")
    plt.legend(loc='best')
    plt.grid(True, linestyle=':', alpha=0.3)

    print("4 颜色可视化完成。")
    plt.show()


if __name__ == "__main__":
    visualize_student_zhijie_4colors()