# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import umap
from modelstudent import RPIStudentModel  # 引入模型结构

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def print_cluster_metrics(features, labels, space_name="高维空间"):
    print(f"\n{'-' * 10} {space_name} 指标评估 {'-' * 10}")
    s_score = silhouette_score(features, labels)
    ch_index = calinski_harabasz_score(features, labels)
    db_index = davies_bouldin_score(features, labels)
    print(f"轮廓系数: {s_score:.4f} | CHI: {ch_index:.4f} | DBI: {db_index:.4f}")

def visualize_teacher_projected_umap():
    config = {
        "split_path": "./split_indices.pt",
        "cache_path": "../NPInter/teacher_cache_strict/fold1_data.pt",
        "model_path": "./student_checkpoints/student_fold1_best.pth", # 使用训练好的学生模型权重
        "hidden_dim": 128,
        "fold": 1
    }

    # 1. 加载模型与权重
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RPIStudentModel(hidden_dim=config["hidden_dim"]).to(device)
    if not os.path.exists(config["model_path"]):
        print(f"错误：找不到权重文件 {config['model_path']}")
        return
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()

    print(f"正在加载教师缓存数据: {config['cache_path']}...")
    cache = torch.load(config['cache_path'], map_location=device)
    sd = torch.load(config["split_path"], map_location=device)

    fold_data = sd['folds'][config['fold']]
    rna_names = sd['rna_ids']
    prot_names = sd['prot_ids']

    projected_features = []
    labels = []

    # 2. 提取特征并通过线性层
    print("正在通过模型投影层处理教师特征...")
    with torch.no_grad():
        for pairs, label_val in [(fold_data['val_pos'], 1), (fold_data['val_neg'], 0)]:
            for r_idx, p_idx in pairs:
                cache_key = f"{rna_names[r_idx]}:{prot_names[p_idx]}"
                if cache_key in cache['rna_embs'] and cache_key in cache['prot_embs']:
                    # 这里的 rf 和 pf 是教师模型的原始输出
                    rf = cache['rna_embs'][cache_key].view(1, -1)
                    pf = cache['prot_embs'][cache_key].view(1, -1)

                    # 核心改动：使用模型中的投影层进行映射
                    r_proj = model.rna_proj(rf)
                    p_proj = model.prot_proj(pf)

                    # 拼接投影后的表征
                    concat_feat = torch.cat([r_proj, p_proj], dim=1).cpu().numpy().flatten()
                    projected_features.append(concat_feat)
                    labels.append(label_val)

    if not projected_features:
        print("未匹配到任何特征。")
        return

    projected_features = np.array(projected_features)
    labels = np.array(labels)

    # 3. 标准化与指标
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(projected_features)
    print_cluster_metrics(feat_scaled, labels, "教师特征-投影后(256D)")

    # 4. UMAP 降维
    print(f"执行 UMAP... 样本数: {len(feat_scaled)}")
    reducer = umap.UMAP(
        n_neighbors=100,
        min_dist=0.1,
        metric='cosine',
        random_state=42
    )
    X_embedded = reducer.fit_transform(feat_scaled)
    print_cluster_metrics(X_embedded, labels, "教师特征-UMAP 2D空间")

    # 5. 绘图
    plt.figure(figsize=(10, 8))
    plt.scatter(X_embedded[labels == 0, 0], X_embedded[labels == 0, 1],
                c='#3498db', label='Negative', alpha=0.3, s=25)
    plt.scatter(X_embedded[labels == 1, 0], X_embedded[labels == 1, 1],
                c='#e74c3c', label='Positive', alpha=0.7, s=30, edgecolors='white', linewidths=0.3)

    plt.title(f"教师特征 (经过学生模型投影层) - Fold {config['fold']}\n"
              f"CHI: {calinski_harabasz_score(X_embedded, labels):.1f}")
    plt.xlabel("UMAP dim 1")
    plt.ylabel("UMAP dim 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()

if __name__ == "__main__":
    visualize_teacher_projected_umap()