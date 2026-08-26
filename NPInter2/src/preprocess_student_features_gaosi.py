import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm


class GaussianBasisWeighting(nn.Module):
    """
    将标量置信度通过高斯基函数映射为 N 维权重向量
    """

    def __init__(self, num_bases=128, min_val=0.0, max_val=1.0):
        super().__init__()
        self.num_bases = num_bases
        # 在 [min_val, max_val] 区间均匀分布中心点
        self.mu = nn.Parameter(torch.linspace(min_val, max_val, num_bases), requires_grad=False)
        # 设置固定的宽度，覆盖相邻中心点的距离
        self.sigma = nn.Parameter(torch.ones(num_bases) * (max_val - min_val) / num_bases, requires_grad=False)

    def forward(self, conf_scalar):
        """
        Args:
            conf_scalar: 标量或形状为 (1,) 的张量
        Returns:
            weights: 形状为 (num_bases,) 的权重向量
        """
        # 计算高斯核: exp(-(x - mu)^2 / (2 * sigma^2))
        # conf_scalar shape: (1,) -> (1, 1)
        # mu shape: (128,) -> (1, 128)
        diff = (conf_scalar.view(1, 1) - self.mu.view(1, -1)) ** 2
        weights = torch.exp(-diff / (2 * self.sigma.view(1, -1) ** 2 + 1e-9))
        return weights.squeeze(0)  # Shape: (128,)


def preprocess():
    config = {
        "split_path": "./split_indices.pt",
        "cache_dir": "./teacher_cache_strict",
        "save_dir": "./student_processed_gaosi",
        "hidden_dim": 128
    }
    os.makedirs(config["save_dir"], exist_ok=True)

    # 初始化高斯基函数转换器
    # 假设置信度经过 sigmoid 后在 [0, 1] 之间
    gb_weighting = GaussianBasisWeighting(num_bases=config["hidden_dim"], min_val=0.0, max_val=1.0)
    gb_weighting.eval()  # 设置为评估模式

    # 加载数据划分信息
    print(f"加载划分信息: {config['split_path']}")
    sd = torch.load(config["split_path"])
    rna_ids = sd['rna_ids']
    prot_ids = sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n>>> 正在聚合 Fold {fold} 的特征 (高斯基函数加权)")

        fold_cache_path = os.path.join(config["cache_dir"], f"fold{fold}_data.pt")
        if not os.path.exists(fold_cache_path):
            print(f"跳过 Fold {fold}: 找不到缓存文件 {fold_cache_path}");
            continue

        fold_cache = torch.load(fold_cache_path)
        er = fold_cache['rna_embs']
        ep = fold_cache['prot_embs']
        confs = fold_cache['confidences']

        fold_info = sd['folds'][fold]

        # 【防泄露核心】：只用当前折的 train_pos 建立邻居索引
        r_to_p, p_to_r = {}, {}
        for r_idx, p_idx in fold_info['train_pos']:
            r_id, p_id = rna_ids[r_idx], prot_ids[p_idx]
            r_to_p.setdefault(r_id, []).append(p_id)
            p_to_r.setdefault(p_id, []).append(r_id)

        # 定义内部聚合函数
        def get_aggregated_feat(r_idx, p_idx):
            r_id, p_id = rna_ids[r_idx], prot_ids[p_idx]
            target_key = f"{r_id}:{p_id}"

            # RNA 聚合
            r_weighted_feats = []
            r_weight_sums = []  # 用于归一化

            # 处理自身
            if target_key in confs:
                conf_val = torch.sigmoid(torch.tensor(confs[target_key]))
                w_vec = gb_weighting(conf_val)  # Shape: (128,)
                feat = er[target_key]  # Shape: (128,)
                r_weighted_feats.append(feat * w_vec)
                r_weight_sums.append(w_vec)

            # 处理邻居
            for n_p in r_to_p.get(r_id, []):
                if n_p == p_id: continue
                k = f"{r_id}:{n_p}"
                if k in confs:
                    conf_val = torch.sigmoid(torch.tensor(confs[k]))
                    w_vec = gb_weighting(conf_val)
                    feat = ep[k]
                    r_weighted_feats.append(feat * w_vec)
                    r_weight_sums.append(w_vec)

            if r_weighted_feats:
                # 堆叠并求和
                stacked_feats = torch.stack(r_weighted_feats)  # (N, 128)
                stacked_weights = torch.stack(r_weight_sums)  # (N, 128)
                # 加权平均：逐元素除以权重和
                rna_final = stacked_feats.sum(0) / (stacked_weights.sum(0) + 1e-9)
            else:
                rna_final = torch.zeros(config["hidden_dim"])

            # 蛋白质聚合 (逻辑同上)
            p_weighted_feats = []
            p_weight_sums = []

            if target_key in confs:
                conf_val = torch.sigmoid(torch.tensor(confs[target_key]))
                w_vec = gb_weighting(conf_val)
                feat = ep[target_key]
                p_weighted_feats.append(feat * w_vec)
                p_weight_sums.append(w_vec)

            for n_r in p_to_r.get(p_id, []):
                if n_r == r_id: continue
                k = f"{n_r}:{p_id}"
                if k in confs:
                    conf_val = torch.sigmoid(torch.tensor(confs[k]))
                    w_vec = gb_weighting(conf_val)
                    feat = er[k]
                    p_weighted_feats.append(feat * w_vec)
                    p_weight_sums.append(w_vec)

            if p_weighted_feats:
                stacked_feats = torch.stack(p_weighted_feats)
                stacked_weights = torch.stack(p_weight_sums)
                prot_final = stacked_feats.sum(0) / (stacked_weights.sum(0) + 1e-9)
            else:
                prot_final = torch.zeros(config["hidden_dim"])

            return torch.cat([rna_final, prot_final])

        # 分别处理 Train 和 Val 样本
        train_x, train_y = [], []
        val_x, val_y = [], []

        train_pairs = [(r, p, 1) for r, p in fold_info['train_pos']] + [(r, p, 0) for r, p in fold_info['train_neg']]
        val_pairs = [(r, p, 1) for r, p in fold_info['val_pos']] + [(r, p, 0) for r, p in fold_info['val_neg']]

        for r_idx, p_idx, label in tqdm(train_pairs, desc="Processing Train"):
            train_x.append(get_aggregated_feat(r_idx, p_idx));
            train_y.append(label)

        for r_idx, p_idx, label in tqdm(val_pairs, desc="Processing Val"):
            val_x.append(get_aggregated_feat(r_idx, p_idx));
            val_y.append(label)

        # 核心：将该折的 Train 和 Val 分开保存
        save_path = os.path.join(config["save_dir"], f"fold{fold}_processed.pt")
        torch.save({
            'train_x': torch.stack(train_x), 'train_y': torch.tensor(train_y, dtype=torch.float),
            'val_x': torch.stack(val_x), 'val_y': torch.tensor(val_y, dtype=torch.float)
        }, save_path)
        print(f"Fold {fold} 保存成功。")


if __name__ == "__main__":
    preprocess()