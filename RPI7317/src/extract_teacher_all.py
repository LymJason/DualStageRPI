# extract_teacher_all.py
import os
import torch
from tqdm import tqdm
from modelbase import RPIModel as TeacherModel
from dataset2 import RPIDataset, collate_fn
from torch_geometric.data import Batch

def extract_features_with_confidence():
    config = {
        "split_path": "./split_indices.pt",
        "graph_path": "../Data/graph_7317.pt",
        "rna_dir": "../Data/RNA_Graph_7317_fm/",
        "protein_dir": "../Data/Protein_Graph_7317_EMS/",
        "teacher_dir": "./checkpoints",
        "save_dir": "./teacher_cache_strict",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "batch_size": 32
    }
    os.makedirs(config["save_dir"], exist_ok=True)
    
    # 加载划分信息
    sd = torch.load(config["split_path"])
    main_graph = torch.load(config["graph_path"], weights_only=False)
    rna_ids, prot_ids = sd['rna_ids'], sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n========== 教师模型推理 Fold {fold} ==========")
        fold_info = sd['folds'][fold]
        
        # 收集该折涉及的所有 pair (正样本 + 负样本)
        fold_pos = fold_info['train_pos'] + fold_info['val_pos']
        fold_neg = fold_info['train_neg'] + fold_info['val_neg']
        
        dataset = RPIDataset.from_pair_lists(
            main_graph, config["rna_dir"], config["protein_dir"], fold_pos, fold_neg
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=config["batch_size"], collate_fn=collate_fn, shuffle=False
        )

        # 加载模型
        model = TeacherModel(hidden_dim=128).to(config["device"])
        model_path = os.path.join(config["teacher_dir"], f"rpi_model_fold{fold}_best.pth")
        
        if not os.path.exists(model_path):
            print(f"警告: 找不到权重文件 {model_path}，跳过该折。")
            continue

        checkpoint = torch.load(model_path, map_location=config["device"])
        # 如果保存的是整个 checkpoint 字典，则取 model_state_dict
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        
        # 【修改点 1】：直接加载，不再进行字符串替换，因为 modelbase 已经是 MV_RPI_Block
        msg = model.load_state_dict(state_dict, strict=True) 
        print(f"  权重加载状态: {msg}")
        model.eval()

        rna_pair_embs, prot_pair_embs, pair_confidences = {}, {}, {}

        with torch.no_grad():
            for batch in tqdm(loader, desc="Inference"):
                rna_g = Batch.from_data_list(batch['rna_secondary']).to(config["device"])
                prot_g = Batch.from_data_list(batch['prot_secondary']).to(config["device"])
                
                # 提取节点特征
                rna_nodes = model.rna_graph_encoder(rna_g)
                prot_nodes = model.prot_graph_encoder(prot_g)
                
                # 【修改点 2】：调用正确的模块名称 mv_rpi_block
                r_glob, p_glob = model.mv_rpi_block(rna_nodes, prot_nodes)
                
                # 计算 Logits
                logits = model.classifier(torch.cat([r_glob, p_glob], dim=1)).squeeze(-1)
                
                # 转存到 CPU
                r_glob_c, p_glob_c, l_c = r_glob.cpu(), p_glob.cpu(), logits.cpu().numpy()

                for i in range(len(batch['rna_idx'])):
                    r_id = rna_ids[batch['rna_idx'][i]]
                    p_id = prot_ids[batch['prot_idx'][i]]
                    key = f"{r_id}:{p_id}"
                    rna_pair_embs[key] = r_glob_c[i]
                    prot_pair_embs[key] = p_glob_c[i]
                    pair_confidences[key] = float(l_c[i])

        # 保存推理结果
        torch.save({
            'rna_embs': rna_pair_embs,
            'prot_embs': prot_pair_embs,
            'confidences': pair_confidences
        }, os.path.join(config["save_dir"], f"fold{fold}_data.pt"))

if __name__ == "__main__":
    extract_features_with_confidence()