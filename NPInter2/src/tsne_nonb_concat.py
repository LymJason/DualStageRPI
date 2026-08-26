# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from modelstudent import RPIStudentModel  # 必须确保 modelstudent.py 在同级目录

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def print_cluster_metrics(features, labels, space_name="空间"):
    print(f"\n{'-' * 10} {space_name} 指标评估 {'-' * 10}")
    s_score = silhouette_score(features, labels)
    ch_index = calinski_harabasz_score(features, labels)
    db_index = davies_bouldin_score(features, labels)
    print(f"轮廓系数: {s_score:.4f} | CHI: {ch_index:.4f} | DBI: {db_index:.4f}")

def visualize_teacher_last_layer_tsne():
    config = {
        "split_path": "./split_indices.pt",
        "cache_path": "../NPInter/teacher_cache_strict/fold1_data.pt",
        "model_path": "./student_checkpoints_nonb/student_fold1_best.pth",
        "hidden_dim": 128,
        "fold": 1
    }

    # 1. 加载模型与权重
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RPIStudentModel(hidden_dim=config["hidden_dim"]).to(device)
    if not os.path.exists(config["model_path"]):
        print(f"错误：找不到学生模型权重 {config['model_path']}，请先确保模型已训练。")
        return
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()

    # 2. 加载教师原始缓存数据
    print(f"正在加载教师缓存数据: {config['cache_path']}...")
    cache = torch.load(config['cache_path'], map_location=device)
    sd = torch.load(config["split_path"], map_location=device)

    fold_data = sd['folds'][config['fold']]
    rna_names = sd['rna_ids']
    prot_names = sd['prot_ids']

    last_hidden_features = []
    labels = []

    # 3. 模拟分类头的前向传播
    print("正在通过模型最后一层隐藏层处理教师特征...")
    with torch.no_grad():
        for pairs, label_val in [(fold_data['val_pos'], 1), (fold_data['val_neg'], 0)]:
            for r_idx, p_idx in pairs:
                cache_key = f"{rna_names[r_idx]}:{prot_names[p_idx]}"
                if cache_key in cache['rna_embs'] and cache_key in cache['prot_embs']:
                    rf = cache['rna_embs'][cache_key].view(1, -1)
                    pf = cache['prot_embs'][cache_key].view(1, -1)

                    # 投影层处理
                    r_proj = model.rna_proj(rf)
                    p_proj = model.prot_proj(pf)
                    combined = torch.cat([r_proj, p_proj], dim=1)

                    # 提取 Classifier 的中间层 (Linear + ReLU)
                    mid_feat = model.classifier[0](combined)
                    mid_feat = model.classifier[1](mid_feat)

                    last_hidden_features.append(mid_feat.cpu().numpy().flatten())
                    labels.append(label_val)

    if not last_hidden_features:
        print("未匹配到特征样本。")
        return

    last_hidden_features = np.array(last_hidden_features)
    labels = np.array(labels)

    # 4. 标准化与高维指标
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(last_hidden_features)
    print_cluster_metrics(feat_scaled, labels, "教师特征-最后一层隐藏层 (256D)")

    # 5. 执行 t-SNE 降维
    print(f"执行 t-SNE... 样本数: {len(feat_scaled)}")
    tsne = TSNE(
        n_components=2,
        perplexity=50,  # 提高困惑度增加全局稳定性
        early_exaggeration=12,
        init='pca',
        random_state=42,
        n_iter=1000
    )
    X_2d = tsne.fit_transform(feat_scaled)
    print_cluster_metrics(X_2d, labels, "教师特征-t-SNE 2D空间")

    # 6. 绘图
    plt.figure(figsize=(10, 8))
    plt.scatter(X_2d[labels == 0, 0], X_2d[labels == 0, 1],
                c='#3498db', label='Negative', alpha=0.4, s=20)
    plt.scatter(X_2d[labels == 1, 0], X_2d[labels == 1, 1],
                c='#e74c3c', label='Positive', alpha=0.6, s=25,
                edgecolors='white', linewidths=0.2)

    plt.title(f"教师特征 (分类头隐藏层 t-SNE) - Fold {config['fold']}\n"
              f"CHI: {calinski_harabasz_score(X_2d, labels):.1f}")
    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()

if __name__ == "__main__":
    visualize_teacher_last_layer_tsne()