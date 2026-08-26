# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import umap
from modelstudent import RPIStudentModel

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def visualize_last_hidden_layer():
    config = {
        "data_path": "./student_processed_zhijie/fold1_processed.pt",
        "model_path": "./student_checkpoints/student_fold1_best.pth",
        "hidden_dim": 128,
        "fold": 1
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RPIStudentModel(hidden_dim=config["hidden_dim"]).to(device)
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()

    # 加载数据
    data = torch.load(config["data_path"], map_location=device)
    val_x = data['val_x']
    val_y = data['val_y'].cpu().numpy()

    print("正在提取分类头深层表征 (Last Hidden Layer)...")
    with torch.no_grad():
        # 1. 投影层
        r_x = model.rna_proj(val_x[:, :128])
        p_x = model.prot_proj(val_x[:, 128:])
        combined = torch.cat([r_x, p_x], dim=1)

        # 2. 提取 classifier 的前两层 (Linear + ReLU)
        # 根据 modelstudent.py, classifier[0] 是 Linear, classifier[1] 是 ReLU
        mid_feat = model.classifier[0](combined)
        mid_feat = model.classifier[1](mid_feat)

        last_hidden_feat = mid_feat.cpu().numpy()

    # 标准化
    scaler = StandardScaler()
    feat_scaled = scaler.fit_transform(last_hidden_feat)

    # 打印指标
    print(f"\n--- 倒数第二层 (256D) 指标 ---")
    print(f"CHI: {calinski_harabasz_score(feat_scaled, val_y):.2f}")
    print(f"轮廓系数: {silhouette_score(feat_scaled, val_y):.4f}")

    # UMAP
    reducer = umap.UMAP(n_neighbors=100, min_dist=0.1, metric='cosine', random_state=42)
    X_2d = reducer.fit_transform(feat_scaled)

    # 绘图
    plt.figure(figsize=(10, 8))
    plt.scatter(X_2d[val_y == 0, 0], X_2d[val_y == 0, 1], c='#3498db', label='Neg', alpha=0.4, s=20)
    plt.scatter(X_2d[val_y == 1, 0], X_2d[val_y == 1, 1], c='#e74c3c', label='Pos', alpha=0.6, s=25)
    plt.title(f"学生模型最后一层隐藏特征 (Fold {config['fold']})")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    visualize_last_hidden_layer()