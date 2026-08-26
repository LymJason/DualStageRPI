import os
import torch
import torch.nn as nn
from tqdm import tqdm


# ==============================================================================
# 🔧 核心兼容性补丁 (必须在导入 RnaTokenizer 之前执行)
# ==============================================================================
def _patch_multimolecule_tokenizer():
    """绕过 unk_token_id 递归调用的猴子补丁"""
    try:
        from multimolecule import RnaTokenizer
        def _safe_convert(self, token):
            if token in self._token_to_id:
                return self._token_to_id[token]
            if token == self.unk_token:
                if not hasattr(self, '_cached_unk_id'):
                    self._cached_unk_id = self._token_to_id.get(self.unk_token, 0)
                return self._cached_unk_id
            return self._token_to_id.get(self.unk_token, 0)

        RnaTokenizer._convert_token_to_id = _safe_convert
    except ImportError:
        pass


_patch_multimolecule_tokenizer()
from multimolecule import RnaTokenizer


def preprocess_global_agg_with_proj():
    config = {
        "split_path": "./split_indices.pt",
        "rna_feat_path": "../Data/RNA_Graph_7317_global_fm/rna_fm_features.pt",
        "prot_feat_path": "../Data/Protein_Graph_7317_global_ESM/protein_esm_features.pt",
        "save_dir": "./student_processed_llm",
        "hidden_dim": 128,  # 目标维度，必须与 trainstudent.py 中的 StudentDataset 拆分逻辑一致
    }
    os.makedirs(config["save_dir"], exist_ok=True)

    print(f"加载划分信息: {config['split_path']}")
    sd = torch.load(config["split_path"], weights_only=False)
    rna_ids = sd['rna_ids']
    prot_ids = sd['prot_ids']

    print(f"加载 RNA 全局特征: {config['rna_feat_path']}")
    rna_feats_dict = torch.load(config["rna_feat_path"], weights_only=False, map_location='cpu')

    print(f"加载 Protein 全局特征: {config['prot_feat_path']}")
    prot_feats_dict = torch.load(config["prot_feat_path"], weights_only=False, map_location='cpu')

    # 获取原始维度
    sample_r_key = next(iter(rna_feats_dict))
    sample_p_key = next(iter(prot_feats_dict))
    RNA_DIM = rna_feats_dict[sample_r_key].shape[0]  # 640
    PROT_DIM = prot_feats_dict[sample_p_key].shape[0]  # 1280

    HIDDEN_DIM = config["hidden_dim"]

    # 【核心改动】定义两个独立的投影层，用于在聚合前将高维特征降维到 128
    rna_proj = nn.Linear(RNA_DIM, HIDDEN_DIM)
    prot_proj = nn.Linear(PROT_DIM, HIDDEN_DIM)

    rna_proj.eval()
    prot_proj.eval()

    for fold in range(1, 6):
        print(f"\n>>> 正在聚合 Fold {fold} 的特征 (自身+邻居共同平均)")

        fold_info = sd['folds'][fold]

        # 【防泄露核心】：只用当前折的 train_pos 建立邻居索引
        r_to_p, p_to_r = {}, {}
        for r_idx, p_idx in fold_info['train_pos']:
            r_id = rna_ids[r_idx]
            p_id = prot_ids[p_idx]
            r_to_p.setdefault(r_id, []).append(p_id)
            p_to_r.setdefault(p_id, []).append(r_id)

        def get_aggregated_feat(r_idx, p_idx):
            r_id = rna_ids[r_idx]
            p_id = prot_ids[p_idx]

            # ================= RNA 侧聚合 =================
            # 1. 获取自身 RNA 特征并投影
            r_self_raw = rna_feats_dict.get(r_id, torch.zeros(RNA_DIM))
            with torch.no_grad():
                r_self_proj = rna_proj(r_self_raw.unsqueeze(0)).squeeze(0)

            # 2. 收集所有邻居 Protein 特征并投影
            neighbor_p_ids = r_to_p.get(r_id, [])
            r_neigh_projs = [r_self_proj]  # 【关键】先把自身放进去

            for n_pid in neighbor_p_ids:
                p_neigh_raw = prot_feats_dict.get(n_pid, torch.zeros(PROT_DIM))
                with torch.no_grad():
                    p_neigh_proj = prot_proj(p_neigh_raw.unsqueeze(0)).squeeze(0)
                r_neigh_projs.append(p_neigh_proj)

            # 3. 自身 + 所有邻居 共同平均
            rna_final = torch.stack(r_neigh_projs).mean(0)

            # ================= Protein 侧聚合 =================
            # 1. 获取自身 Protein 特征并投影
            p_self_raw = prot_feats_dict.get(p_id, torch.zeros(PROT_DIM))
            with torch.no_grad():
                p_self_proj = prot_proj(p_self_raw.unsqueeze(0)).squeeze(0)

            # 2. 收集所有邻居 RNA 特征并投影
            neighbor_r_ids = p_to_r.get(p_id, [])
            p_neigh_projs = [p_self_proj]  # 【关键】先把自身放进去

            for n_rid in neighbor_r_ids:
                r_neigh_raw = rna_feats_dict.get(n_rid, torch.zeros(RNA_DIM))
                with torch.no_grad():
                    r_neigh_proj = rna_proj(r_neigh_raw.unsqueeze(0)).squeeze(0)
                p_neigh_projs.append(r_neigh_proj)

            # 3. 自身 + 所有邻居 共同平均
            prot_final = torch.stack(p_neigh_projs).mean(0)

            # ================= 最终拼接 =================
            # 输出维度: 128 (RNA) + 128 (Prot) = 256
            return torch.cat([rna_final, prot_final])

        # 分别处理 Train 和 Val 样本
        train_x, train_y = [], []
        val_x, val_y = [], []

        train_pairs = [(r, p, 1) for r, p in fold_info['train_pos']] + [(r, p, 0) for r, p in fold_info['train_neg']]
        val_pairs = [(r, p, 1) for r, p in fold_info['val_pos']] + [(r, p, 0) for r, p in fold_info['val_neg']]

        for r_idx, p_idx, label in tqdm(train_pairs, desc="Processing Train"):
            train_x.append(get_aggregated_feat(r_idx, p_idx))
            train_y.append(label)

        for r_idx, p_idx, label in tqdm(val_pairs, desc="Processing Val"):
            val_x.append(get_aggregated_feat(r_idx, p_idx))
            val_y.append(label)

        # 保存该折数据
        save_path = os.path.join(config["save_dir"], f"fold{fold}_processed.pt")
        torch.save({
            'train_x': torch.stack(train_x), 'train_y': torch.tensor(train_y, dtype=torch.float),
            'val_x': torch.stack(val_x), 'val_y': torch.tensor(val_y, dtype=torch.float)
        }, save_path)
        print(f"Fold {fold} 保存成功。最终特征维度: {train_x[0].shape[0]} (应为 256)")


if __name__ == "__main__":
    preprocess_global_agg_with_proj()