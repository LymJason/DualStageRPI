# -*- coding: utf-8 -*-
"""
论文 4.4.3 节：疾病相关蛋白案例分析（以 FOXO3 / UniProt: O00425 为例）
评估二阶段模型在验证集中涉及目标蛋白的正负样本预测置信度分布。
"""
import argparse
import os
import torch
import numpy as np
import pandas as pd
from modelstudent import RPIStudentModel


def analyze_protein(protein_id="O00425", strategy="zhijie"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_path = "./split_indices.pt"
    processed_dir = f"./student_processed_{strategy}"
    checkpoint_dir = f"./student_checkpoints_{strategy}"

    sd = torch.load(split_path, map_location="cpu", weights_only=False)
    rna_ids = sd["rna_ids"]
    prot_ids = sd["prot_ids"]

    records = []
    for fold_idx in range(1, 6):
        data_path = os.path.join(processed_dir, f"fold{fold_idx}_processed.pt")
        model_path = os.path.join(checkpoint_dir, f"student_fold{fold_idx}_best.pth")
        if not os.path.exists(data_path) or not os.path.exists(model_path):
            print(f"跳过 Fold {fold_idx}: 缺少数据或权重文件")
            continue

        data = torch.load(data_path, map_location="cpu", weights_only=False)
        val_x = data["val_x"].float().to(device)
        val_y = data["val_y"].numpy()
        fold_info = sd["folds"][fold_idx]
        val_pairs = fold_info["val_pos"] + fold_info["val_neg"]

        model = RPIStudentModel(input_dim=256, hidden_dim=128).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        model.eval()

        with torch.no_grad():
            probs = torch.sigmoid(model(val_x)).cpu().numpy().flatten()

        for idx, (r_idx, p_idx) in enumerate(val_pairs):
            if prot_ids[p_idx] == protein_id:
                t_label = int(val_y[idx])
                p_prob = float(probs[idx])
                p_label = int(p_prob > 0.5)
                records.append({
                    "fold": fold_idx,
                    "rna_id": rna_ids[r_idx],
                    "prot_id": prot_ids[p_idx],
                    "true_label": t_label,
                    "predict_label": p_label,
                    "predicted_prob": p_prob,
                    "correct": int(t_label == p_label),
                })

    if not records:
        print(f"未找到蛋白 {protein_id} 的验证样本。")
        return

    df = pd.DataFrame(records).sort_values(by=["true_label", "predicted_prob"], ascending=[False, False])
    pos_df = df[df["true_label"] == 1]
    neg_df = df[df["true_label"] == 0]

    print(f"\n========== 疾病相关蛋白案例分析: {protein_id} ({strategy}) ==========")
    print(f"总测试样本数: {len(df)} | 正样本: {len(pos_df)} | 负样本: {len(neg_df)}")
    print(f"整体准确率: {df['correct'].mean():.4f}")
    if len(pos_df) > 0:
        print(f"正样本平均置信度: {pos_df['predicted_prob'].mean():.4f} (召回率: {pos_df['correct'].mean():.4f})")
    if len(neg_df) > 0:
        print(f"负样本平均置信度: {neg_df['predicted_prob'].mean():.4f} (特异性: {neg_df['correct'].mean():.4f})")

    out_path = f"./case_study_{protein_id}_results.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"详细结果已保存至: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Disease-related protein case study (Thesis Section 4.4.3)")
    parser.add_argument("--protein", type=str, default="O00425", help="Target UniProt ID (default: O00425 / FOXO3)")
    parser.add_argument("--strategy", type=str, default="zhijie",
                        choices=["zhijie", "guiyihua", "weighted", "gaosi", "nonb", "llm"])
    args = parser.parse_args()
    analyze_protein(protein_id=args.protein, strategy=args.strategy)
