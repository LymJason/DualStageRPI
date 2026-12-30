import os
import pandas as pd
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
)
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch_geometric.data import Batch

# 导入自定义模块
from modelbase import RPIModel

# 配置参数
config = {
    "rna_dir": "../Data/RNA_Graph_fm_NPInter5",
    "protein_dir": "../Data/Protein_Graph_EMS_NPInter5",
    "batch_size": 1,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "model_path": "../../NPInter2/src/checkpoints/rpi_model_fold5_best.pth",  # 训练好的模型路径
}


# 自定义NPInter5数据集类
class NPInter5Dataset(Dataset):
    def __init__(self, rna_dir, protein_dir, samples):
        """
        :param rna_dir: RNA图文件目录
        :param protein_dir: 蛋白质图文件目录
        :param samples: 样本列表，格式为(rna_name, protein_name, label)
        """
        self.rna_dir = rna_dir
        self.protein_dir = protein_dir
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rna_name, protein_name, label = self.samples[idx]

        # 从protein_name中提取ID（例如，P20263-Oct1 -> P20263）
        protein_id = protein_name.split('-')[0]

        # 加载RNA图
        rna_path = os.path.join(self.rna_dir, f"{rna_name}.pt")
        if os.path.exists(rna_path):
            rna_secondary = torch.load(rna_path, weights_only=False)
        else:
            raise ValueError(f"Missing graph file for RNA {rna_name}")

        # 加载蛋白质图
        prot_path = os.path.join(self.protein_dir, f"{protein_id}.pt")
        if os.path.exists(prot_path):
            protein_secondary = torch.load(prot_path, weights_only=False)
        else:
            raise ValueError(f"Missing graph file for Protein {protein_id}")

        return {
            'rna_secondary': rna_secondary,
            'prot_secondary': protein_secondary,
            'label': label,
            'rna_name': rna_name,
            'protein_id': protein_id,
        }


# 自定义collate函数
def npinter5_collate_fn(batch):
    rna_secondary_list = [item['rna_secondary'] for item in batch]
    protein_secondary_list = [item['prot_secondary'] for item in batch]
    labels = [item['label'] for item in batch]

    return {
        'rna_secondary': rna_secondary_list,
        'prot_secondary': protein_secondary_list,
        'label': torch.tensor(labels, dtype=torch.float),
    }


# 加载 NPInter5.xlsx 数据
def load_npinter_data(file_path):
    df = pd.read_excel(file_path)
    rna_names = df["RNA names"].tolist()
    protein_names = df["Protein names"].tolist()
    labels = df["Labels"].tolist()
    return list(zip(rna_names, protein_names, labels))


# 构建数据集
def build_dataset(rna_dir, protein_dir, pairs):
    samples = []
    for rna_name, protein_name, label in pairs:
        samples.append((rna_name, protein_name, label))
    return NPInter5Dataset(rna_dir, protein_dir, samples)


# 修复后的load_model函数
def load_model(model_path, hidden_dim=128):
    """加载训练好的模型"""
    # 首先加载整个检查点
    checkpoint = torch.load(model_path, map_location=config["device"])

    # 检查检查点是否包含'model_state_dict'键
    if 'model_state_dict' in checkpoint:
        model_state_dict = checkpoint['model_state_dict']
    else:
        model_state_dict = checkpoint  # 可能是直接保存的模型状态字典

    # 创建模型实例
    model = RPIModel(hidden_dim=hidden_dim).to(config["device"])

    # 加载模型状态字典
    model.load_state_dict(model_state_dict)
    model.eval()
    return model


# 评估函数
def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            labels = batch["label"].float().to(config["device"])
            rna_secondary_list = [data.to(config["device"]) for data in batch["rna_secondary"]]
            protein_secondary_list = [data.to(config["device"]) for data in batch["prot_secondary"]]
            rna_graph = Batch.from_data_list(rna_secondary_list)
            protein_graph = Batch.from_data_list(protein_secondary_list)
            logits = model(rna_graph, protein_graph)
            preds = torch.sigmoid(logits).cpu().numpy()  # 转换为概率
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    return all_preds, all_labels


# 主函数
def main():
    # 加载 NPInter5 数据
    npinter_file = "../Data/NPInter5_cleaned.xlsx"
    print("🔍 加载 NPInter5 数据...")
    pairs = load_npinter_data(npinter_file)

    # 构建数据集和数据加载器
    print("📦 构建数据集...")
    dataset = build_dataset(config["rna_dir"], config["protein_dir"], pairs)
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=npinter5_collate_fn,
    )

    # 加载模型
    print("🤖 加载训练好的模型...")
    model = load_model(config["model_path"])

    # 评估模型
    print("📊 开始评估...")
    all_preds, all_labels = evaluate(model, loader)

    # 将预测值二值化
    threshold = 0.5
    pred_binary = (np.array(all_preds) > threshold).astype(int)

    # 计算指标
    acc = accuracy_score(all_labels, pred_binary)
    recall = recall_score(all_labels, pred_binary)
    tn, fp, fn, tp = confusion_matrix(all_labels, pred_binary).ravel()
    specificity = tn / (tn + fp)
    precision = precision_score(all_labels, pred_binary)
    mcc = matthews_corrcoef(all_labels, pred_binary)
    auroc = roc_auc_score(all_labels, all_preds)
    auprc = average_precision_score(all_labels, all_preds)

    # 打印结果
    print("\n🎉 评估结果：")
    print(f"Accuracy: {acc:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"AUROC: {auroc:.4f}")
    print(f"AUPRC: {auprc:.4f}")


if __name__ == "__main__":
    main()