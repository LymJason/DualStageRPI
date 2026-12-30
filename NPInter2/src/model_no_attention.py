import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Batch


# ==========================================
# 1. 基础组件 (保持与原模型一致以保证对比公平)
# ==========================================

def get_batch_from_data(data, node_type):
    """获取异构图批次信息的辅助函数"""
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
    """带边权重感知的 RNA 图卷积层"""

    def __init__(self, in_channels, out_channels, edge_dim=1, **kwargs):
        super().__init__(in_channels, out_channels, **kwargs)
        self.ln = nn.LayerNorm(out_channels)
        self.edge_weight_net = nn.Sequential(
            nn.Linear(edge_dim, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x, edge_index, edge_attr=None):
        edge_weight = None
        if edge_attr is not None:
            edge_weight = self.edge_weight_net(edge_attr).squeeze()
        out = super().forward(x, edge_index, edge_weight)
        if x.size(-1) == out.size(-1):
            out = out + x
        return self.ln(out)


class PostLNResidualConv(nn.Module):
    """带残差连接和 LayerNorm 的蛋白质图卷积层"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = GCNConv(in_channels, out_channels)
        self.ln = nn.LayerNorm(out_channels)

    def forward(self, x, edge_index):
        out = self.conv(x, edge_index)
        if x.size(-1) == out.size(-1):
            out = out + x
        return F.relu(self.ln(out))


# ==========================================
# 2. 编码器定义
# ==========================================

class RNASecondaryGraphEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super(RNASecondaryGraphEncoder, self).__init__()
        node_feat_dim = 640
        self.conv1 = EdgeAwareGCNConv(node_feat_dim, hidden_dim, edge_dim=1)
        self.conv2 = EdgeAwareGCNConv(hidden_dim, hidden_dim, edge_dim=1)
        self.conv3 = EdgeAwareGCNConv(hidden_dim, hidden_dim, edge_dim=1)

    def forward(self, data):
        x = data['nt'].x
        batch = get_batch_from_data(data, 'nt')
        edge_indices, edge_attrs = [], []
        for edge_type in data.edge_types:
            if edge_type[0] == 'nt' and edge_type[2] == 'nt':
                edge_indices.append(data[edge_type].edge_index)
                edge_attrs.append(data[edge_type].edge_attr.unsqueeze(-1))
        edge_index = torch.cat(edge_indices, dim=1)
        edge_attr = torch.cat(edge_attrs, dim=0)

        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))

        # 封装为 Batch 对象返回，保持接口兼容
        batch_obj = Batch()
        setattr(batch_obj, 'x', x)
        setattr(batch_obj, 'batch', batch)
        return batch_obj


class ProteinSecondaryGraphEncoder(nn.Module):
    def __init__(self, hidden_dim=128):
        super(ProteinSecondaryGraphEncoder, self).__init__()
        node_feat_dim = 1280
        self.conv1 = PostLNResidualConv(node_feat_dim, hidden_dim)
        self.conv2 = PostLNResidualConv(hidden_dim, hidden_dim)
        self.conv3 = PostLNResidualConv(hidden_dim, hidden_dim)

    def forward(self, data):
        x = data['aa'].ems
        batch = get_batch_from_data(data, 'aa')
        edge_indices = [data[et].edge_index for et in data.edge_types if et[0] == 'aa' and et[2] == 'aa']
        edge_index = torch.cat(edge_indices, dim=1)

        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        x = self.conv3(x, edge_index)

        batch_obj = Batch()
        setattr(batch_obj, 'x', x)
        setattr(batch_obj, 'batch', batch)
        return batch_obj


# ==========================================
# 3. 消融实验模型 (Global Pooling 版本)
# ==========================================

class RPIModel(nn.Module):
    """
    消融实验模型：去掉 MV_RPI_Block（交互注意力模块），
    改用全局平均池化（Global Mean Pooling）聚合分子特征。
    """

    def __init__(self, hidden_dim=128):
        super(RPIModel, self).__init__()
        self.rna_graph_encoder = RNASecondaryGraphEncoder(hidden_dim)
        self.prot_graph_encoder = ProteinSecondaryGraphEncoder(hidden_dim)

        # 分类头：维度保持为 2 * hidden_dim
        total_dim = 2 * hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, 1),
        )

    def forward(self, rna_graph, protein_graph):
        # 1. 提取残基级特征
        rna_node_obj = self.rna_graph_encoder(rna_graph)
        prot_node_obj = self.prot_graph_encoder(protein_graph)

        # 2. 全局平均池化 (代替交互注意力)
        # 将节点级特征 [N, hidden_dim] 降维为分子级特征 [Batch, hidden_dim]
        rna_global = global_mean_pool(rna_node_obj.x, rna_node_obj.batch)
        prot_global = global_mean_pool(prot_node_obj.x, prot_node_obj.batch)

        # 3. 拼接特征
        combined = torch.cat([rna_global, prot_global], dim=1)

        # 4. 分类预测
        logits = self.classifier(combined).squeeze(-1)
        return logits