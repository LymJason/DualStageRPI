# import torch
# import torch.nn as nn


# class RPIStudentModel(nn.Module):
#     def __init__(self, hidden_dim=128):
#         super(RPIStudentModel, self).__init__()

#         # 节点级特征投影
#         self.rna_proj = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.ReLU()
#         )
#         self.prot_proj = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.ReLU()
#         )

#         # 对齐教师模型的分类头
#         self.classifier = nn.Sequential(
#             nn.Linear(2 * hidden_dim, hidden_dim ),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim , 1)
#         )

#     def forward(self, rna_feat, prot_feat):
#         r_x = self.rna_proj(rna_feat)
#         p_x = self.prot_proj(prot_feat)
#         combined = torch.cat([r_x, p_x], dim=1)
#         return self.classifier(combined)
import torch
import torch.nn as nn


class RPIStudentModel(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=128, dropout=0.3):
        super(RPIStudentModel, self).__init__()

        # 直接使用预处理阶段得到的拼接特征 [RNA || Protein]，不再拆分 RNA/Protein，
        # 也不再分别经过 rna_proj / prot_proj 映射层。
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, feat):
        return self.classifier(feat)
