# trainbase.py (使用BCEWithLogitsLoss)
import os
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, matthews_corrcoef
import torch

from dataset import RPIDataset, collate_fn
from model_no_attention import *
from torch_geometric.data import Batch

# 配置参数
config = {
    "graph_path": "../Data/graph_7317.pt",
    "rna_dir": "../Data/RNA_Graph_7317_fm/",
    "protein_dir": "../Data/Protein_Graph_7317_EMS/",
    "split_indices_path": "./split_indices.pt",  # 预生成的划分索引文件
    "batch_size": 16,
    "lr": 3e-4,
    "epochs": 55,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "k_folds": 5,
    "hidden_dim": 128,
    "save_dir": "./checkpoints_no_attention",
    "model_name": "rpi_model",
    "seed": 42,
}

os.makedirs(config["save_dir"], exist_ok=True)
torch.manual_seed(config["seed"])
np.random.seed(config["seed"])

# 1. 加载主图和预生成的划分索引
print("Loading main graph...")
main_graph = torch.load(config['graph_path'], weights_only=False)

print("Loading pre-generated split indices...")
if not os.path.exists(config["split_indices_path"]):
    raise FileNotFoundError(f"Split indices file not found: {config['split_indices_path']}\n"
                            f"Please run generate_split_indices.py first.")

split_data = torch.load(config["split_indices_path"], map_location='cpu')

# 获取预生成的样本对
pos_pairs = split_data['pos_pairs']  # 所有正样本
neg_pairs = split_data['neg_pairs']  # 所有负样本

print(f"Total positive samples: {len(pos_pairs)}")
print(f"Total negative samples: {len(neg_pairs)}")

# 2. 获取五折划分信息
folds_info = split_data['folds']

fold_results = {
    'acc': [],
    'recall': [],
    'specificity': [],
    'precision': [],
    'mcc': []
}


def evaluate(loader, model):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            labels = batch['label'].float().to(config["device"])
            rna_secondary_list = [data.to(config["device"]) for data in batch['rna_secondary']]
            protein_secondary_list = [data.to(config["device"]) for data in batch['prot_secondary']]
            rna_graph = Batch.from_data_list(rna_secondary_list)
            protein_graph = Batch.from_data_list(protein_secondary_list)
            logits = model(rna_graph, protein_graph)  # 模型输出logits
            preds = torch.sigmoid(logits)  # 评估时需要转换为概率
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    pred_binary = (all_preds > 0.5).astype(int)

    acc = accuracy_score(all_labels, pred_binary)
    precision = precision_score(all_labels, pred_binary, zero_division=0)
    recall = recall_score(all_labels, pred_binary, zero_division=0)
    mcc = matthews_corrcoef(all_labels, pred_binary)

    try:
        tn, fp, fn, tp = confusion_matrix(all_labels, pred_binary).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    except:
        specificity = 0.0

    return acc, recall, specificity, precision, mcc


print(f"\nStarting {config['k_folds']}-Fold Cross Validation using pre-generated splits...")

# 3. 使用预生成的划分进行训练
for fold_num in range(1, config["k_folds"] + 1):
    print(f"\n--- Fold {fold_num}/{config['k_folds']} ---")

    fold_info = folds_info[fold_num]

    # 从预生成的划分中直接获取训练/验证样本
    train_pos = fold_info['train_pos']
    val_pos = fold_info['val_pos']
    train_neg = fold_info['train_neg']
    val_neg = fold_info['val_neg']

    # 验证样本数量
    print(f"  Train: {len(train_pos)} positive, {len(train_neg)} negative")
    print(f"  Val: {len(val_pos)} positive, {len(val_neg)} negative")

    # 构建dataset
    train_dataset = RPIDataset.from_pair_lists(
        main_graph, config['rna_dir'], config['protein_dir'], train_pos, train_neg)
    val_dataset = RPIDataset.from_pair_lists(
        main_graph, config['rna_dir'], config['protein_dir'], val_pos, val_neg)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"],
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"],
                            shuffle=False, collate_fn=collate_fn)

    model = RPIModel(hidden_dim=config["hidden_dim"]).to(config["device"])
    # 使用 BCEWithLogitsLoss
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    best_val_acc = 0.0
    best_metrics = (0, 0, 0, 0, 0)  # acc, recall, specificity, precision, mcc

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Fold {fold_num} Epoch {epoch}")

        for batch in progress_bar:
            labels = batch['label'].float().to(config["device"])
            rna_secondary_list = [data.to(config["device"]) for data in batch['rna_secondary']]
            protein_secondary_list = [data.to(config["device"]) for data in batch['prot_secondary']]

            rna_graph = Batch.from_data_list(rna_secondary_list)
            protein_graph = Batch.from_data_list(protein_secondary_list)

            optimizer.zero_grad()
            logits = model(rna_graph, protein_graph)  # 模型输出logits
            loss = criterion(logits, labels)  # BCEWithLogitsLoss 直接接收logits
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        print(f"Fold {fold_num} Epoch {epoch} Train Loss: {total_loss / len(train_loader):.4f}")

        acc, recall, specificity, precision, mcc = evaluate(val_loader, model)
        print(f"Fold {fold_num} Epoch {epoch} Val - ACC: {acc:.4f}, Sensitivity: {recall:.4f}, "
              f"Specificity: {specificity:.4f}, Precision: {precision:.4f}, MCC: {mcc:.4f}")

        # 保存最佳ACC模型
        if acc > best_val_acc:
            best_val_acc = acc
            best_metrics = (acc, recall, specificity, precision, mcc)
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_val_acc,
                'fold': fold_num
            }
            torch.save(checkpoint, os.path.join(config["save_dir"],
                                                f"{config['model_name']}_fold{fold_num}_best.pth"))
            print("=> Best model saved.")
    # 记录本折最佳
    fold_results['acc'].append(best_metrics[0])
    fold_results['recall'].append(best_metrics[1])
    fold_results['specificity'].append(best_metrics[2])
    fold_results['precision'].append(best_metrics[3])
    fold_results['mcc'].append(best_metrics[4])

    print(f"Fold {fold_num} BEST Val: ACC={best_metrics[0]:.4f}, Sensitivity={best_metrics[1]:.4f}, "
          f"Specificity={best_metrics[2]:.4f}, Precision={best_metrics[3]:.4f}, MCC={best_metrics[4]:.4f}")

# 4. 输出最终结果
print("\n" + "=" * 50)
print("Cross-validation complete.")
print("=" * 50)
print(f"Avg ACC: {np.mean(fold_results['acc']):.4f} ± {np.std(fold_results['acc']):.4f}")
print(f"Avg Sensitivity: {np.mean(fold_results['recall']):.4f} ± {np.std(fold_results['recall']):.4f}")
print(f"Avg Specificity: {np.mean(fold_results['specificity']):.4f} ± {np.std(fold_results['specificity']):.4f}")
print(f"Avg Precision: {np.mean(fold_results['precision']):.4f} ± {np.std(fold_results['precision']):.4f}")
print(f"Avg MCC: {np.mean(fold_results['mcc']):.4f} ± {np.std(fold_results['mcc']):.4f}")