# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_geometric.nn import GCNConv
# from torch_geometric.data import Batch
#
#
# # ==== 辅助函数：获取批次信息====
# def get_batch_from_data(data, node_type):
#     if hasattr(data, 'ptr'):
#         x = data[node_type].x
#         batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
#         for i in range(len(data.ptr) - 1):
#             start, end = data.ptr[i], data.ptr[i + 1]
#             batch[start:end] = i
#     elif hasattr(data[node_type], 'batch'):
#         batch = data[node_type].batch
#     else:
#         batch = torch.zeros(data[node_type].x.size(0), dtype=torch.long, device=data[node_type].x.device)
#     return batch
#
#
# # ==== RNA 图编码器 ====
# class RNASecondaryGraphEncoder(nn.Module):
#     def __init__(self, hidden_dim=128):
#         super(RNASecondaryGraphEncoder, self).__init__()
#         node_feat_dim = 640
#         self.conv1 = GCNConv(node_feat_dim, hidden_dim)
#         self.conv2 = GCNConv(hidden_dim, hidden_dim)
#         self.conv3 = GCNConv(hidden_dim, hidden_dim)
#
#     def forward(self, data: Batch):
#         x = data['nt'].x
#         batch = get_batch_from_data(data, 'nt')
#
#         # 收集所有nt-nt类型的边索引和边权重
#         edge_indices = []
#         edge_weights = []
#         for edge_type in data.edge_types:
#             if edge_type[0] == 'nt' and edge_type[2] == 'nt':
#                 ei = data[edge_type].edge_index
#                 ew = data[edge_type].edge_attr  # 直接取边权重 [E,]
#                 edge_indices.append(ei)
#                 edge_weights.append(ew)
#
#         # 拼接所有边索引和边权重
#         edge_index = torch.cat(edge_indices, dim=1)
#         edge_weight = torch.cat(edge_weights, dim=0) if edge_weights else None
#
#         # 原生GCNConv直接传入edge_weight（核心改动）
#         x = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
#         x = F.relu(self.conv2(x, edge_index, edge_weight=edge_weight))
#         x = F.relu(self.conv3(x, edge_index, edge_weight=edge_weight))
#
#         # 返回节点特征和批次信息
#         batch_obj = Batch()
#         batch_obj.x = x
#         batch_obj.batch = batch
#         return batch_obj
#
#
# # ==== 蛋白质图编码器====
# class ProteinSecondaryGraphEncoder(nn.Module):
#     def __init__(self, hidden_dim=128):
#         super(ProteinSecondaryGraphEncoder, self).__init__()
#         node_feat_dim = 1280
#
#         self.conv1 = GCNConv(node_feat_dim, hidden_dim)
#         self.conv2 = GCNConv(hidden_dim, hidden_dim)
#         self.conv3 = GCNConv(hidden_dim, hidden_dim)
#
#     def forward(self, data: Batch):
#         x = data['aa'].ems
#         batch = get_batch_from_data(data, 'aa')
#
#         edge_indices = []
#         for edge_type in data.edge_types:
#             if edge_type[0] == 'aa' and edge_type[2] == 'aa':
#                 ei = data[edge_type].edge_index
#                 edge_indices.append(ei)
#
#         edge_index = torch.cat(edge_indices, dim=1)
#
#         # 蛋白质编码器不传边权重
#         x = F.relu(self.conv1(x, edge_index))
#         x = F.relu(self.conv2(x, edge_index))
#         x = F.relu(self.conv3(x, edge_index))
#
#         batch_obj = Batch()
#         batch_obj.x = x
#         batch_obj.batch = batch
#         return batch_obj
#
#
# class MV_RPI_Block(nn.Module):
#     def __init__(self, n_heads, in_features, head_out_feats):
#         super().__init__()
#         self.dim = head_out_feats * n_heads
#         self.W1_attention = nn.Linear(self.dim, self.dim)
#         self.W2_attention = nn.Linear(self.dim, self.dim)
#         w = nn.Parameter(torch.Tensor(self.dim, 1))
#         self.w = nn.init.xavier_uniform_(w, gain=nn.init.calculate_gain('relu'))
#
#     def mutual_attention_func(self, h1, h2, batch_h1, batch_h2):
#         batch_size = int(max(batch_h1.max(), batch_h2.max())) + 1
#         h1_global_list = []
#         h2_global_list = []
#
#         for i in range(batch_size):
#             mask_h1 = batch_h1 == i
#             mask_h2 = batch_h2 == i
#
#             if not mask_h1.any() or not mask_h2.any():
#                 h1_global_list.append(torch.zeros(1, self.dim, device=h1.device))
#                 h2_global_list.append(torch.zeros(1, self.dim, device=h2.device))
#                 continue
#
#             h1_i = h1[mask_h1]
#             h2_i = h2[mask_h2]
#
#             c1 = h1_i.unsqueeze(1)
#             c2 = h2_i.unsqueeze(0)
#             d = torch.tanh(c1 + c2)
#             alpha = torch.matmul(d, self.w).squeeze(-1)
#
#             b1 = torch.mean(alpha, dim=1)
#             p1 = torch.softmax(b1, dim=0)
#             b2 = torch.mean(alpha, dim=0)
#             p2 = torch.softmax(b2, dim=0)
#
#             s1 = torch.matmul(p1.unsqueeze(0), h1_i).view(1, -1)
#             s2 = torch.matmul(p2.unsqueeze(0), h2_i).view(1, -1)
#
#             h1_global_list.append(s1)
#             h2_global_list.append(s2)
#
#         h1_global = torch.cat(h1_global_list, dim=0)
#         h2_global = torch.cat(h2_global_list, dim=0)
#
#         return h1_global, h2_global
#
#     def forward(self, p1, p2):
#         x1 = self.W1_attention(p1.x)
#         x2 = self.W2_attention(p2.x)
#         batch_h1 = p1.batch
#         batch_h2 = p2.batch
#         h1_global, h2_global = self.mutual_attention_func(x1, x2, batch_h1, batch_h2)
#         return h1_global, h2_global
#
#
# # ==== 最终融合模型====
# class RPIModel(nn.Module):
#     def __init__(self, hidden_dim=128):
#         super(RPIModel, self).__init__()
#         self.rna_graph_encoder = RNASecondaryGraphEncoder(hidden_dim)
#         self.prot_graph_encoder = ProteinSecondaryGraphEncoder(hidden_dim)
#
#         self.mv_rpi_block = MV_RPI_Block(
#             n_heads=2,
#             in_features=hidden_dim,
#             head_out_feats=hidden_dim // 2
#         )
#
#         total_dim = 2 * hidden_dim
#         self.classifier = nn.Sequential(
#             nn.Linear(total_dim, hidden_dim * 2),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim * 2, 1),
#         )
#
#     def forward(self, rna_graph, protein_graph):
#         rna_node_feat = self.rna_graph_encoder(rna_graph)
#         prot_node_feat = self.prot_graph_encoder(protein_graph)
#         rna_global, prot_global = self.mv_rpi_block(rna_node_feat, prot_node_feat)
#         combined = torch.cat([rna_global, prot_global], dim=1)
#         logits = self.classifier(combined).squeeze(-1)
#         return logits
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Batch


# ==== 辅助函数：获取批次信息 ====
def get_batch_from_data(data, node_type):
    if hasattr(data, 'ptr'):
        x = data[node_type].x
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        for i in range(len(data.ptr) - 1):
            start, end = data.ptr[i], data.ptr[i + 1]
            batch[start:end] = i
    elif hasattr(data[node_type], 'batch'):
        batch = data[node_type].batch
    else:
        batch = torch.zeros(data[node_type].x.size(0), dtype=torch.long, device=data[node_type].x.device)
    return batch

class EdgeAwareGCNConv(GCNConv):
    def __init__(self, in_channels, out_channels, edge_dim=1, **kwargs):
        super().__init__(in_channels, out_channels, **kwargs)

        # Post-LN: 归一化层
        self.ln = nn.LayerNorm(out_channels)

        # 边权重网络
        self.edge_weight_net = nn.Sequential(
            nn.Linear(edge_dim, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x, edge_index, edge_attr=None):
        # 1. 计算边权重
        edge_weight = None
        if edge_attr is not None:
            edge_weight = self.edge_weight_net(edge_attr).squeeze()

        # 2. GCN 卷积
        out = super().forward(x, edge_index, edge_weight)

        # 3. 条件残差连接：仅当输入输出维度相同时执行 Add
        if x.size(-1) == out.size(-1):
            out = out + x

        # 4. Post-LN & 返回
        return self.ln(out)


class PostLNResidualConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = GCNConv(in_channels, out_channels)
        self.ln = nn.LayerNorm(out_channels)

    def forward(self, x, edge_index):
        out = self.conv(x, edge_index)

        # 只有在维度一致时（即第二层和第三层）才进行残差连接
        if x.size(-1) == out.size(-1):
            out = out + x

        # 先 ADD 再 LN，最后 ReLU
        return F.relu(self.ln(out))

class MV_RPI_Block(nn.Module):
    def __init__(self, n_heads, in_features, head_out_feats):
        super().__init__()
        self.dim = head_out_feats * n_heads
        self.W1_attention = nn.Linear(self.dim, self.dim)
        self.W2_attention = nn.Linear(self.dim, self.dim)
        w = nn.Parameter(torch.Tensor(self.dim, 1))
        self.w = nn.init.xavier_uniform_(w, gain=nn.init.calculate_gain('relu'))

    def mutual_attention_func(self, h1, h2, batch_h1, batch_h2):
        batch_size = int(max(batch_h1.max(), batch_h2.max())) + 1
        h1_global_list = []
        h2_global_list = []

        for i in range(batch_size):
            # 提取当前批次的节点特征
            mask_h1 = batch_h1 == i
            mask_h2 = batch_h2 == i

            if not mask_h1.any() or not mask_h2.any():
                # 处理空批次
                h1_global_list.append(torch.zeros(1, self.dim, device=h1.device))
                h2_global_list.append(torch.zeros(1, self.dim, device=h2.device))
                continue

            h1_i = h1[mask_h1]  # [n1, dim]
            h2_i = h2[mask_h2]  # [n2, dim]

            # 计算交互矩阵
            c1 = h1_i.unsqueeze(1)  # [n1, 1, dim]
            c2 = h2_i.unsqueeze(0)  # [1, n2, dim]

            d = torch.tanh(c1 + c2)  # [n1, n2, dim]
            alpha = torch.matmul(d, self.w).squeeze(-1)  # [n1, n2]

            # 计算注意力分布
            b1 = torch.mean(alpha, dim=1)  # [n1]
            p1 = torch.softmax(b1, dim=0)  # [n1]

            b2 = torch.mean(alpha, dim=0)  # [n2]
            p2 = torch.softmax(b2, dim=0)  # [n2]

            # 加权聚合为全局特征
            s1 = torch.matmul(p1.unsqueeze(0), h1_i).view(1, -1)  # [1, dim]
            s2 = torch.matmul(p2.unsqueeze(0), h2_i).view(1, -1)  # [1, dim]

            h1_global_list.append(s1)
            h2_global_list.append(s2)

        # 拼接所有样本的增强特征
        h1_global = torch.cat(h1_global_list, dim=0)  # [batch_size, dim]
        h2_global = torch.cat(h2_global_list, dim=0)  # [batch_size, dim]

        return h1_global, h2_global

    def forward(self, p1, p2):
        # 获取残基/核苷酸级特征（未池化）
        x1 = self.W1_attention(p1.x)  # [num_nodes1, dim]
        x2 = self.W2_attention(p2.x)  # [num_nodes2, dim]

        # 获取批次信息
        batch_h1 = p1.batch
        batch_h2 = p2.batch

        # 计算残基/核苷酸级的互注意力
        h1_global, h2_global = self.mutual_attention_func(x1, x2, batch_h1, batch_h2)

        return h1_global, h2_global


# ==== RNA 图编码器 ====
class RNASecondaryGraphEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super(RNASecondaryGraphEncoder, self).__init__()
        node_feat_dim = 640

        # 使用EdgeAwareGCNConv
        self.conv1 = EdgeAwareGCNConv(node_feat_dim, hidden_dim, edge_dim=1)
        self.conv2 = EdgeAwareGCNConv(hidden_dim, hidden_dim, edge_dim=1)
        self.conv3 = EdgeAwareGCNConv(hidden_dim, hidden_dim, edge_dim=1)

    def forward(self, data: Batch):
        x = data['nt'].x
        batch = get_batch_from_data(data, 'nt')

        edge_indices = []
        edge_attrs = []
        for edge_type in data.edge_types:
            if edge_type[0] == 'nt' and edge_type[2] == 'nt':
                ei = data[edge_type].edge_index
                ea = data[edge_type].edge_attr.unsqueeze(-1)
                edge_indices.append(ei)
                edge_attrs.append(ea)
        edge_index = torch.cat(edge_indices, dim=1)
        edge_attr = torch.cat(edge_attrs, dim=0)

        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))

        # 返回节点特征和批次信息（不进行全局池化）
        batch_obj = Batch()
        setattr(batch_obj, 'x', x)
        setattr(batch_obj, 'batch', batch)
        return batch_obj


# ==== 蛋白质图编码器 ====
class ProteinSecondaryGraphEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super(ProteinSecondaryGraphEncoder, self).__init__()
        node_feat_dim = 1280

        self.conv1 = PostLNResidualConv(node_feat_dim, hidden_dim)
        self.conv2 = PostLNResidualConv(hidden_dim, hidden_dim)
        self.conv3 = PostLNResidualConv(hidden_dim, hidden_dim)

    def forward(self, data: Batch):
        x = data['aa'].ems
        batch = get_batch_from_data(data, 'aa')

        edge_indices = []

        for edge_type in data.edge_types:
            if edge_type[0] == 'aa' and edge_type[2] == 'aa':
                ei = data[edge_type].edge_index
                edge_indices.append(ei)


        edge_index = torch.cat(edge_indices, dim=1)

        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        x = self.conv3(x, edge_index)

        # 返回节点特征和批次信息
        batch_obj = Batch()
        setattr(batch_obj, 'x', x)
        setattr(batch_obj, 'batch', batch)
        return batch_obj


# ==== 最终融合模型 ====
class RPIModel(nn.Module):
    def __init__(self, hidden_dim=128):
        super(RPIModel, self).__init__()
        self.rna_graph_encoder = RNASecondaryGraphEncoder(hidden_dim)
        self.prot_graph_encoder = ProteinSecondaryGraphEncoder(hidden_dim)

        # 互注意力模块
        self.mv_rpi_block = MV_RPI_Block(
            n_heads=2,
            in_features=hidden_dim,
            head_out_feats=hidden_dim // 2
        )

        # 分类头
        total_dim = 2 * hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, rna_graph, protein_graph):
        # RNA和蛋白质图编码（返回节点特征）
        rna_node_feat = self.rna_graph_encoder(rna_graph)
        prot_node_feat = self.prot_graph_encoder(protein_graph)

        # 使用互注意力模块
        rna_global, prot_global = self.mv_rpi_block(rna_node_feat, prot_node_feat)
        # 拼接最终特征
        combined = torch.cat([rna_global, prot_global], dim=1)

        # 分类输出
        logits = self.classifier(combined).squeeze(-1)
        return logits
