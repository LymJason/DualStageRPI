# # trainstudent.py
# import os
# import torch
# import numpy as np
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, matthews_corrcoef
# from modelstudent import RPIStudentModel
# from tqdm import tqdm

# # 修改 Dataset，将拼接的特征拆回 RNA 和 Protein 两部分
# class StudentDataset(Dataset):
#     def __init__(self, x, y):
#         self.x = x  # 形状为 [N, 256]
#         self.y = y
#     def __len__(self): 
#         return len(self.y)
#     def __getitem__(self, idx): 
#         feat = self.x[idx]
#         # 前 128 位是 RNA，后 128 位是 Protein
#         rna_feat = feat[:128]
#         prot_feat = feat[128:]
#         return rna_feat, prot_feat, self.y[idx]

# def train():
#     config = {
#         "processed_dir": "./student_processed_zhijie",
#         "save_dir": "./student_checkpoints_zhijie",
#         "lr": 1e-3,
#         "epochs": 150,
#         "batch_size": 128,
#         "hidden_dim": 128, # 对应模型中的 hidden_dim
#         "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     }
#     os.makedirs(config["save_dir"], exist_ok=True)
#     all_fold_metrics = []

#     for fold_idx in range(1, 6):
#         print(f"\n========== 学生模型 Fold {fold_idx} 训练 ==========")
#         data_path = os.path.join(config["processed_dir"], f"fold{fold_idx}_processed.pt")
#         if not os.path.exists(data_path):
#             print(f"跳过 Fold {fold_idx}: 找不到文件 {data_path}")
#             continue
            
#         data = torch.load(data_path)
        
#         # 直接加载预处理好的 Train/Val，不再使用 train_test_split
#         train_loader = DataLoader(StudentDataset(data['train_x'], data['train_y']), 
#                                   batch_size=config["batch_size"], shuffle=True)
#         val_loader = DataLoader(StudentDataset(data['val_x'], data['val_y']), 
#                                 batch_size=config["batch_size"], shuffle=False)

#         # 【修正点 1】：适配 RPIStudentModel 的初始化参数
#         model = RPIStudentModel(hidden_dim=config["hidden_dim"]).to(config["device"])
        
#         optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
#         criterion = nn.BCEWithLogitsLoss()

#         best_acc = 0
#         best_fold_m = [0, 0, 0, 0, 0]

#         for epoch in range(config["epochs"]):
#             model.train()
#             total_loss = 0
#             for br, bp, by in train_loader:
#                 br, bp, by = br.to(config["device"]), bp.to(config["device"]), by.to(config["device"]).unsqueeze(-1)
                
#                 optimizer.zero_grad()
#                 # 【修正点 2】：适配 forward(rna_feat, prot_feat)
#                 logits = model(br, bp)
#                 loss = criterion(logits, by)
#                 loss.backward()
#                 optimizer.step()
#                 total_loss += loss.item()

#             # 验证阶段
#             model.eval()
#             y_true, y_pred = [], []
#             with torch.no_grad():
#                 for vr, vp, vy in val_loader:
#                     v_logits = model(vr.to(config["device"]), vp.to(config["device"]))
#                     y_pred.extend((torch.sigmoid(v_logits) > 0.5).cpu().numpy().flatten())
#                     y_true.extend(vy.numpy())

#             acc = accuracy_score(y_true, y_pred)
#             if acc > best_acc:
#                 best_acc = acc
#                 r = recall_score(y_true, y_pred, zero_division=0)
#                 p = precision_score(y_true, y_pred, zero_division=0)
#                 mcc = matthews_corrcoef(y_true, y_pred)
#                 cm = confusion_matrix(y_true, y_pred)
#                 # 计算特异性 Specificity
#                 s = cm[0,0]/(cm[0,0]+cm[0,1]) if (cm.size==4 and (cm[0,0]+cm[0,1])>0) else 0
#                 best_fold_m = [acc, r, s, p, mcc]
#                 torch.save(model.state_dict(), os.path.join(config["save_dir"], f"student_fold{fold_idx}_best.pth"))

#             if (epoch + 1) % 50 == 0:
#                 print(f"Epoch {epoch+1:03d} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {acc:.4f}")

#         all_fold_metrics.append(best_fold_m)
#         print(f"Fold {fold_idx} 训练完成 | 最佳准确率: {best_acc:.4f}")

#     # 计算 5 折平均指标
#     if all_fold_metrics:
#         avg_m = np.mean(all_fold_metrics, axis=0)
#         print("\n" + "="*40)
#         print("5-Fold 最终平均实验结果:")
#         print(f"Accuracy:    {avg_m[0]:.4f}")
#         print(f"Sensitivity: {avg_m[1]:.4f} (Recall)")
#         print(f"Specificity: {avg_m[2]:.4f}")
#         print(f"Precision:   {avg_m[3]:.4f}")
#         print(f"MCC:         {avg_m[4]:.4f}")
#         print("="*40)

# if __name__ == "__main__":
#     train()
import os
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, matthews_corrcoef
from modelstudent import RPIStudentModel


class StudentDataset(Dataset):
    def __init__(self, x, y):
        self.x = x.float()  # 形状为 [N, 256]，即 [RNA || Protein]
        self.y = y.float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # 不再拆分 RNA 和 Protein 特征，直接返回拼接后的完整特征
        return self.x[idx], self.y[idx]


def train():
    config = {
        "processed_dir": "./student_processed_nonb",
        "save_dir": "./student_checkpoints_nonb",
        "lr": 1e-3,
        "epochs": 150,
        "batch_size": 128,
        "input_dim": 256,
        "hidden_dim": 128,
        "device": torch.device("cuda" if torch.cuda.is_available() else "cpu")
    }
    os.makedirs(config["save_dir"], exist_ok=True)
    all_fold_metrics = []

    for fold_idx in range(1, 6):
        print(f"\n========== 学生模型 Fold {fold_idx} 训练 ==========")
        data_path = os.path.join(config["processed_dir"], f"fold{fold_idx}_processed.pt")
        if not os.path.exists(data_path):
            print(f"跳过 Fold {fold_idx}: 找不到文件 {data_path}")
            continue

        data = torch.load(data_path)

        train_loader = DataLoader(
            StudentDataset(data["train_x"], data["train_y"]),
            batch_size=config["batch_size"],
            shuffle=True
        )
        val_loader = DataLoader(
            StudentDataset(data["val_x"], data["val_y"]),
            batch_size=config["batch_size"],
            shuffle=False
        )

        # 直接将 256 维拼接特征输入预测头
        model = RPIStudentModel(
            input_dim=config["input_dim"],
            hidden_dim=config["hidden_dim"]
        ).to(config["device"])

        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        criterion = nn.BCEWithLogitsLoss()

        best_acc = 0.0
        best_fold_m = [0, 0, 0, 0, 0]

        for epoch in range(config["epochs"]):
            model.train()
            total_loss = 0.0

            for bx, by in train_loader:
                bx = bx.to(config["device"])
                by = by.to(config["device"]).unsqueeze(-1)

                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for vx, vy in val_loader:
                    vx = vx.to(config["device"])
                    v_logits = model(vx)
                    y_pred.extend((torch.sigmoid(v_logits) > 0.5).cpu().numpy().flatten())
                    y_true.extend(vy.numpy())

            acc = accuracy_score(y_true, y_pred)
            if acc > best_acc:
                best_acc = acc
                r = recall_score(y_true, y_pred, zero_division=0)
                p = precision_score(y_true, y_pred, zero_division=0)
                mcc = matthews_corrcoef(y_true, y_pred)
                cm = confusion_matrix(y_true, y_pred)
                s = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm.size == 4 and (cm[0, 0] + cm[0, 1]) > 0) else 0
                best_fold_m = [acc, r, s, p, mcc]
                torch.save(
                    model.state_dict(),
                    os.path.join(config["save_dir"], f"student_fold{fold_idx}_best.pth")
                )

            if (epoch + 1) % 50 == 0:
                print(f"Epoch {epoch + 1:03d} | Loss: {total_loss / len(train_loader):.4f} | Val Acc: {acc:.4f}")

        all_fold_metrics.append(best_fold_m)
        print(f"Fold {fold_idx} 训练完成 | 最佳准确率: {best_acc:.4f}")

    if all_fold_metrics:
        avg_m = np.mean(all_fold_metrics, axis=0)
        print("\n" + "=" * 40)
        print("5-Fold 最终平均实验结果:")
        print(f"Accuracy:    {avg_m[0]:.4f}")
        print(f"Sensitivity: {avg_m[1]:.4f} (Recall)")
        print(f"Specificity: {avg_m[2]:.4f}")
        print(f"Precision:   {avg_m[3]:.4f}")
        print(f"MCC:         {avg_m[4]:.4f}")
        print("=" * 40)


if __name__ == "__main__":
    train()
