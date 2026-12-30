# preprocess_student_features.py
import os
import torch
import numpy as np
from tqdm import tqdm

def preprocess():
    config = {
        "split_path": "./split_indices.pt",
        "cache_dir": "./teacher_cache_strict",
        "save_dir": "./student_processed_weighted"  # 建议更改保存目录，避免覆盖旧数据
    }
    os.makedirs(config["save_dir"], exist_ok=True)
    
    # 加载数据划分信息
    print(f"加载划分信息: {config['split_path']}")
    sd = torch.load(config["split_path"])
    rna_ids = sd['rna_ids']
    prot_ids = sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n>>> 正在聚合 Fold {fold} 的特征 (严格隔离训练/验证)")
        
        fold_cache_path = os.path.join(config["cache_dir"], f"fold{fold}_data.pt")
        if not os.path.exists(fold_cache_path):
            print(f"跳过 Fold {fold}: 找不到缓存文件 {fold_cache_path}"); continue
            
        fold_cache = torch.load(fold_cache_path)
        er = fold_cache['rna_embs']
        ep = fold_cache['prot_embs']
        confs = fold_cache['confidences'] # 对应 extract_teacher_all.py 中的命名
        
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
            r_f, r_w = [], []
            if target_key in confs:
                r_f.append(er[target_key])
                r_w.append(torch.sigmoid(torch.tensor(confs[target_key])).item())
            for n_p in r_to_p.get(r_id, []):
                if n_p == p_id: continue
                k = f"{r_id}:{n_p}"
                if k in confs:
                    r_f.append(ep[k]); r_w.append(torch.sigmoid(torch.tensor(confs[k])).item())
            
            rna_final = (torch.stack(r_f) * torch.tensor(r_w).view(-1,1)).sum(0)/(sum(r_w)+1e-9) if r_f else torch.zeros(128)

            # 蛋白质聚合
            p_f, p_w = [], []
            if target_key in confs:
                p_f.append(ep[target_key])
                p_w.append(torch.sigmoid(torch.tensor(confs[target_key])).item())
            for n_r in p_to_r.get(p_id, []):
                if n_r == r_id: continue
                k = f"{n_r}:{p_id}"
                if k in confs:
                    p_f.append(er[k]); p_w.append(torch.sigmoid(torch.tensor(confs[k])).item())
            
            prot_final = (torch.stack(p_f) * torch.tensor(p_w).view(-1,1)).sum(0)/(sum(p_w)+1e-9) if p_f else torch.zeros(128)
            
            return torch.cat([rna_final, prot_final])

        # 分别处理 Train 和 Val 样本
        train_x, train_y = [], []
        val_x, val_y = [], []

        train_pairs = [(r, p, 1) for r, p in fold_info['train_pos']] + [(r, p, 0) for r, p in fold_info['train_neg']]
        val_pairs = [(r, p, 1) for r, p in fold_info['val_pos']] + [(r, p, 0) for r, p in fold_info['val_neg']]

        for r_idx, p_idx, label in tqdm(train_pairs, desc="Processing Train"):
            train_x.append(get_aggregated_feat(r_idx, p_idx)); train_y.append(label)
        
        for r_idx, p_idx, label in tqdm(val_pairs, desc="Processing Val"):
            val_x.append(get_aggregated_feat(r_idx, p_idx)); val_y.append(label)

        # 核心：将该折的 Train 和 Val 分开保存
        save_path = os.path.join(config["save_dir"], f"fold{fold}_processed.pt")
        torch.save({
            'train_x': torch.stack(train_x), 'train_y': torch.tensor(train_y, dtype=torch.float),
            'val_x': torch.stack(val_x), 'val_y': torch.tensor(val_y, dtype=torch.float)
        }, save_path)
        print(f"Fold {fold} 保存成功。")

if __name__ == "__main__":
    preprocess()