import os
import torch
from tqdm import tqdm

def preprocess():
    config = {
        "split_path": "./split_indices.pt",
        "cache_dir": "./teacher_cache_strict",
        "save_dir": "./student_processed_zhijie"
    }
    os.makedirs(config["save_dir"], exist_ok=True)
    
    print(f"加载划分信息: {config['split_path']}")
    sd = torch.load(config["split_path"])
    rna_ids = sd['rna_ids']
    prot_ids = sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n>>> 正在聚合 Fold {fold} 的特征 (无置信度/直接平均)")
        
        fold_cache_path = os.path.join(config["cache_dir"], f"fold{fold}_data.pt")
        if not os.path.exists(fold_cache_path):
            print(f"跳过 Fold {fold}: 找不到缓存文件 {fold_cache_path}"); continue
            
        fold_cache = torch.load(fold_cache_path)
        er = fold_cache['rna_embs']
        ep = fold_cache['prot_embs']
        # 不再加载/使用 confidences
        
        fold_info = sd['folds'][fold]
        
        # 【防泄露核心】：只用当前折的 train_pos 建立邻居索引
        r_to_p, p_to_r = {}, {}
        for r_idx, p_idx in fold_info['train_pos']: 
            r_id, p_id = rna_ids[r_idx], prot_ids[p_idx]
            r_to_p.setdefault(r_id, []).append(p_id)
            p_to_r.setdefault(p_id, []).append(r_id)

        # 自动获取特征所在设备，避免后续拼接时设备不一致
        device = next(iter(er.values())).device if er else 'cpu'

        def get_aggregated_feat(r_idx, p_idx):
            r_id, p_id = rna_ids[r_idx], prot_ids[p_idx]
            target_key = f"{r_id}:{p_id}"
            
            # RNA 聚合：直接收集所有相关特征后求平均
            r_feats = []
            if target_key in er:
                r_feats.append(er[target_key])
            for n_p in r_to_p.get(r_id, []):
                if n_p == p_id: continue
                k = f"{r_id}:{n_p}"
                if k in ep:
                    r_feats.append(ep[k])
            
            rna_final = torch.stack(r_feats).mean(0) if r_feats else torch.zeros(128, device=device)

            # 蛋白质聚合
            p_feats = []
            if target_key in ep:
                p_feats.append(ep[target_key])
            for n_r in p_to_r.get(p_id, []):
                if n_r == r_id: continue
                k = f"{n_r}:{p_id}"
                if k in er:
                    p_feats.append(er[k])
            
            prot_final = torch.stack(p_feats).mean(0) if p_feats else torch.zeros(128, device=device)
            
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

        # 保存该折数据
        save_path = os.path.join(config["save_dir"], f"fold{fold}_processed.pt")
        torch.save({
            'train_x': torch.stack(train_x), 'train_y': torch.tensor(train_y, dtype=torch.float),
            'val_x': torch.stack(val_x), 'val_y': torch.tensor(val_y, dtype=torch.float)
        }, save_path)
        print(f"Fold {fold} 保存成功。")

if __name__ == "__main__":
    preprocess()