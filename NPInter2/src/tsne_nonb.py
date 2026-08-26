# -*- coding: utf-8 -*-
import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def visualize_pos_neg_comparison():
    config = {
        "split_path": "./split_indices.pt",
        "cache_path": "../NPInter/teacher_cache_strict/fold1_data.pt",
        "fold": 1
    }

    print(f"正在加载教师缓存以对比正负样本: {config['cache_path']}...")
    cache = torch.load(config['cache_path'], map_location='cpu')
    sd = torch.load(config["split_path"], map_location='cpu')

    fold_data = sd['folds'][config['fold']]
    rna_names = sd['rna_ids']
    prot_names = sd['prot_ids']

    # 分别收集正负样本特征
    all_feats = []
    plot_info = []  # 存储类型标签

    for pairs, label_name in [(fold_data['val_pos'], 'Pos'), (fold_data['val_neg'], 'Neg')]:
        for r_idx, p_idx in pairs:
            cache_key = f"{rna_names[r_idx]}:{prot_names[p_idx]}"

            if cache_key in cache['rna_embs'] and cache_key in cache['prot_embs']:
                rf = cache['rna_embs'][cache_key].numpy().squeeze()
                pf = cache['prot_embs'][cache_key].numpy().squeeze()

                all_feats.extend([rf, pf])
                plot_info.extend([f"{label_name}_RNA", f"{label_name}_Prot"])

    if not all_feats:
        print("未匹配到特征，请检查键名格式。")
        return

    # t-SNE 降维
    print(f"执行 t-SNE... 处理点数: {len(all_feats)}")
    X_2d = TSNE(n_components=2, perplexity=40, random_state=42, init='pca').fit_transform(np.array(all_feats))

    # 绘图
    plt.figure(figsize=(12, 10))

    # 颜色配置
    color_cfg = {
        'Pos_RNA': '#FF9900', 'Pos_Prot': '#FF0000',  # 暖色（正）
        'Neg_RNA': '#66CCFF', 'Neg_Prot': '#000080'  # 冷色（负）
    }

    # 绘制点
    for label in color_cfg:
        idx = [i for i, l in enumerate(plot_info) if l == label]
        if not idx: continue
        plt.scatter(X_2d[idx, 0], X_2d[idx, 1], c=color_cfg[label],
                    label=label, alpha=0.6, s=20 if "RNA" in label else 40,
                    marker='o' if "RNA" in label else '^')

    # 绘制连线 (仅展示前 50 对，否则画面太乱)
    for i in range(0, min(100, len(X_2d)), 2):
        color = 'red' if "Pos" in plot_info[i] else 'blue'
        plt.plot([X_2d[i, 0], X_2d[i + 1, 0]], [X_2d[i, 1], X_2d[i + 1, 1]],
                 c=color, alpha=0.05, linewidth=0.5)

    plt.title(f"阶段1编码器 - RNA蛋白质各自表征 - Fold {config['fold']})")
    plt.legend(loc='best')
    plt.grid(True, alpha=0.1)
    plt.show()


if __name__ == "__main__":
    visualize_pos_neg_comparison()