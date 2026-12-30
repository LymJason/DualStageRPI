import os
import torch
from tqdm import tqdm
# 【修改 1】：从 model_no_attention 导入 RPIModel
from model_no_attention import RPIModel as TeacherModel
from dataset import RPIDataset, collate_fn
from torch_geometric.data import Batch
# 【新增】：导入全局池化函数，用于提取特征
from torch_geometric.nn import global_mean_pool


def extract_features_with_confidence():
    config = {
        "split_path": "./split_indices.pt",
        "graph_path": "../Data/graph.pt",
        "rna_dir": "../Data/RNA_Graph_fm/",
        "protein_dir": "../Data/Protein_Graph_EMS/",
        # 【修改 2】：更新为无注意力机制模型的保存路径
        "teacher_dir": "./checkpoints_no_attention",
        "save_dir": "./teacher_cache_no_attention",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "batch_size": 32
    }
    os.makedirs(config["save_dir"], exist_ok=True)

    # 加载划分信息
    sd = torch.load(config["split_path"])
    main_graph = torch.load(config["graph_path"], weights_only=False)
    rna_ids, prot_ids = sd['rna_ids'], sd['prot_ids']

    for fold in range(1, 6):
        print(f"\n========== 教师模型(无注意力)推理 Fold {fold} ==========")
        fold_info = sd['folds'][fold]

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

        checkpoint = torch.load(model_path, map_location=config["device"],weights_only=False)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

        msg = model.load_state_dict(state_dict, strict=True)
        print(f"  权重加载状态: {msg}")
        model.eval()

        rna_pair_embs, prot_pair_embs, pair_confidences = {}, {}, {}

        with torch.no_grad():
            for batch in tqdm(loader, desc="Inference"):
                # 将数据列表转换为 Batch 对象
                rna_secondary_list = [data.to(config["device"]) for data in batch['rna_secondary']]
                prot_secondary_list = [data.to(config["device"]) for data in batch['prot_secondary']]
                rna_batch = Batch.from_data_list(rna_secondary_list)
                prot_batch = Batch.from_data_list(prot_secondary_list)

                # 【修改 3】：提取节点特征
                # model_no_attention 的编码器返回的是包含 .x 和 .batch 的 Batch 对象
                rna_node_obj = model.rna_graph_encoder(rna_batch)
                prot_node_obj = model.prot_graph_encoder(prot_batch)

                # 【修改 4】：模拟 forward 逻辑，使用全局池化代替 mv_rpi_block
                r_glob = global_mean_pool(rna_node_obj.x, rna_node_obj.batch)
                p_glob = global_mean_pool(prot_node_obj.x, prot_node_obj.batch)

                # 计算 Logits (拼接特征并传入分类头)[cite: 2]
                combined = torch.cat([r_glob, p_glob], dim=1)
                logits = model.classifier(combined).squeeze(-1)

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