# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from modelstudent import RPIStudentModel

# 中文显示设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def print_cluster_metrics(features, labels, space_name="空间"):
    print(f"\n{'-' * 10} {space_name} 指标评估 {'-' * 10}")
    s_score = silhouette_score(features, labels)
    ch_index = calinski_harabasz_score(features, labels)
    db_index = davies_bouldin_score(features, labels)
    print(f"轮廓系数: {s_score:.4f} | CHI: {ch_index:.4f} | DBI: {db_index:.4f}")


def visualize_last_layer_tsne():
    config = {
        "data_path": "./student_processed_zhijie/fold1_processed.pt",
        "model_path": "./student_checkpoints/student_fold1_best.pth",
        "hidden_dim": 128,
        "fold": 1
    }

    # 1. 环境准备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RPIStudentModel(hidden_dim=config["hidden_dim"]).to(device)
    if not os.path.exists(config["model_path"]):
        print("错误：未找到模型权重文件。")
        return
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()

    # 2. 加载数据
    data = torch.load(config["data_path"], map_location=device)
    val_x = data['val_x']
    val_y = data['val_y'].cpu().numpy()

    # 3. 提取最后一层隐藏特征 (Classifier ReLU 之后)
    print("正在提取 Classifier 隐藏层特征...")
    with torch.no_grad():
        r_x = model.rna_proj(val_x[:, :128])
        p_x = model.prot_proj(val_x[:, 128:])
        combined = torch.cat([r_x, p_x], dim=1)

        # 经过 classifier 的第一层 Linear 和 ReLU
        mid_feat = model.classifier[0](combined)
        mid_feat = model.classifier[1](mid_feat)

        last_hidden_feat = mid_feat.cpu().numpy()

    # 4. 标准化
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(last_hidden_feat)
    print_cluster_metrics(feat_scaled, val_y, "256D 隐藏层空间")

    # 5. 执行 t-SNE
    print("执行 t-SNE 降维 (Perplexity=50)...")
    tsne = TSNE(
        n_components=2,
        perplexity=50,  # 增大困惑度，让局部结构更稳定
        early_exaggeration=12,
        learning_rate='auto',
        init='pca',  # 使用 PCA 初始化提高稳定性
        random_state=42,
        n_iter=1000
    )
    X_2d = tsne.fit_transform(feat_scaled)
    print_cluster_metrics(X_2d, val_y, "t-SNE 2D 空间")

    # 6. 绘图
    plt.figure(figsize=(10, 8))

    # 蓝色-负样本，红色-正样本
    plt.scatter(X_2d[val_y == 0, 0], X_2d[val_y == 0, 1],
                c='#3498db', label='Negative', alpha=0.4, s=20)
    plt.scatter(X_2d[val_y == 1, 0], X_2d[val_y == 1, 1],
                c='#e74c3c', label='Positive', alpha=0.6, s=25,
                edgecolors='white', linewidths=0.2)

    plt.title(f"学生模型最后一层特征 (t-SNE) - Fold {config['fold']}\n"
              f"CHI: {calinski_harabasz_score(X_2d, val_y):.1f}")
    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    visualize_last_layer_tsne()