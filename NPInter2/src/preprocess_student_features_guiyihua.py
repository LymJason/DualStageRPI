import os
import torch
from tqdm import tqdm

def preprocess():
    config = {
        "split_path": "./split_indices.pt",
        "cache_dir": "./teacher_cache_strict",
        "save_dir": "./student_processed_guiyihua"
    }
    os.makedirs(config["save_dir"], exist_ok=True)
    
    print(f"加载划分信息: {config['split_path']}")
    sd = torch.load(config["split_path"])
    rna_ids = sd['rna_ids']
    prot_ids = sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n>>> 正在聚合 Fold {fold} 的特征")
        fold_cache_path = os.path.join(config["cache_dir"], f"fold{fold}_data.pt")
        if not os.path.exists(fold_cache_path):
            print(f"跳过 Fold {fold}: 找不到缓存文件"); continue
            
        fold_cache = torch.load(fold_cache_path)
        er, ep, confs = fold_cache['rna_embs'], fold_cache['prot_embs'], fold_cache['confidences']
        fold_info = sd['folds'][fold]
        
        # 建立邻居索引（严格隔离）
        r_to_p, p_to_r = {}, {}
        for r_idx, p_idx in fold_info['train_pos']: 
            r_id, p_id = rna_ids[r_idx], prot_ids[p_idx]
            r_to_p.setdefault(r_id, []).append(p_id)
            p_to_r.setdefault(p_id, []).append(r_id)

        def get_aggregated_feat(r_idx, p_idx):
            r_id, p_id = rna_ids[r_idx], prot_ids[p_idx]
            target_key = f"{r_id}:{p_id}"
            
            # 1. 收集 RNA 侧特征与置信度
            r_feats, r_confs = [], []
            if target_key in confs:
                r_feats.append(er[target_key]); r_confs.append(confs[target_key])
            for n_p in r_to_p.get(r_id, []):
                if n_p == p_id: continue
                k = f"{r_id}:{n_p}"
                if k in confs: r_feats.append(ep[k]); r_confs.append(confs[k])
                
            # 2. 归一化 → 相乘 → 聚合
            if r_feats:
                r_f_stack = torch.stack(r_feats)
                r_c = torch.tensor(r_confs, dtype=torch.float)
                r_w = r_c / (r_c.sum() + 1e-9)  # 置信度归一化
                rna_final = (r_f_stack * r_w.view(-1, 1)).sum(0)
            else:
                rna_final = torch.zeros(128)

            # 3. 收集 Protein 侧特征与置信度
            p_feats, p_confs = [], []
            if target_key in confs:
                p_feats.append(ep[target_key]); p_confs.append(confs[target_key])
            for n_r in p_to_r.get(p_id, []):
                if n_r == r_id: continue
                k = f"{n_r}:{p_id}"
                if k in confs: p_feats.append(er[k]); p_confs.append(confs[k])
                
            if p_feats:
                p_f_stack = torch.stack(p_feats)
                p_c = torch.tensor(p_confs, dtype=torch.float)
                p_w = p_c / (p_c.sum() + 1e-9)  # 置信度归一化
                prot_final = (p_f_stack * p_w.view(-1, 1)).sum(0)
            else:
                prot_final = torch.zeros(128)
                
            return torch.cat([rna_final, prot_final])

        # 处理 Train & Val
        train_x, train_y, val_x, val_y = [], [], [], []
        for r, p, lab in [(r,p,1) for r,p in fold_info['train_pos']] + [(r,p,0) for r,p in fold_info['train_neg']]:
            train_x.append(get_aggregated_feat(r, p)); train_y.append(lab)
        for r, p, lab in [(r,p,1) for r,p in fold_info['val_pos']] + [(r,p,0) for r,p in fold_info['val_neg']]:
            val_x.append(get_aggregated_feat(r, p)); val_y.append(lab)

        torch.save({
            'train_x': torch.stack(train_x), 'train_y': torch.tensor(train_y, dtype=torch.float),
            'val_x': torch.stack(val_x), 'val_y': torch.tensor(val_y, dtype=torch.float)
        }, os.path.join(config["save_dir"], f"fold{fold}_processed.pt"))
        print(f"Fold {fold} 保存成功。")

if __name__ == "__main__":
    preprocess()