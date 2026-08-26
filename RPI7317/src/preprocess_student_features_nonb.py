import os
import torch
import numpy as np
from tqdm import tqdm


def preprocess():
    config = {
        "split_path": "./split_indices.pt",
        "cache_dir": "./teacher_cache_strict",
        "save_dir": "./student_processed_nonb"  # 建议更改保存目录，避免覆盖旧数据
    }
    os.makedirs(config["save_dir"], exist_ok=True)

    # 加载数据划分信息
    print(f"加载划分信息: {config['split_path']}")
    sd = torch.load(config["split_path"])
    rna_ids = sd['rna_ids']
    prot_ids = sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n>>> 正在提取 Fold {fold} 的自身特征 (无邻居聚合)")

        fold_cache_path = os.path.join(config["cache_dir"], f"fold{fold}_data.pt")
        if not os.path.exists(fold_cache_path):
            print(f"跳过 Fold {fold}: 找不到缓存文件 {fold_cache_path}");
            continue

        fold_cache = torch.load(fold_cache_path)
        er = fold_cache['rna_embs']
        ep = fold_cache['prot_embs']
        # 不再需要 confs，因为不进行加权聚合

        fold_info = sd['folds'][fold]

        # 【核心改动】：不再建立邻居索引 r_to_p / p_to_r

        # 定义内部提取函数
        def get_self_feat(r_idx, p_idx):
            r_id = rna_ids[r_idx]
            p_id = prot_ids[p_idx]
            target_key = f"{r_id}:{p_id}"

            # 直接获取自身特征
            # 注意：这里假设 er 和 ep 中一定包含 target_key
            # 如果 key 不存在，返回零向量以防报错
            rna_final = er.get(target_key, torch.zeros(128))
            prot_final = ep.get(target_key, torch.zeros(128))

            return torch.cat([rna_final, prot_final])

        # 分别处理 Train 和 Val 样本
        train_x, train_y = [], []
        val_x, val_y = [], []

        train_pairs = [(r, p, 1) for r, p in fold_info['train_pos']] + [(r, p, 0) for r, p in fold_info['train_neg']]
        val_pairs = [(r, p, 1) for r, p in fold_info['val_pos']] + [(r, p, 0) for r, p in fold_info['val_neg']]

        for r_idx, p_idx, label in tqdm(train_pairs, desc="Processing Train"):
            train_x.append(get_self_feat(r_idx, p_idx));
            train_y.append(label)

        for r_idx, p_idx, label in tqdm(val_pairs, desc="Processing Val"):
            val_x.append(get_self_feat(r_idx, p_idx));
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