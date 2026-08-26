import torch
import pandas as pd
from torch_geometric.data import HeteroData


def build_graph(
        rna_protein_file,
        save_path='graph_7317.pt'
):
    """构建完整的异构图"""
    data = HeteroData()

    # ==================== 1. 构建RNA-Protein部分 ====================
    print("构建RNA-Protein网络...")

    # 读取Excel文件
    edge_df = pd.read_excel(rna_protein_file)

    # 确保列名正确
    if 'RNA names' not in edge_df.columns or 'Protein names' not in edge_df.columns:
        raise ValueError("输入文件必须包含 'RNA names' 和 'Protein names' 列！")

    # 提取唯一的RNA和Protein节点
    rna_nodes = edge_df['RNA names'].unique()
    protein_nodes = edge_df['Protein names'].unique()

    # 创建RNA和Protein的映射表
    rna_mapping = {node: i for i, node in enumerate(rna_nodes)}
    protein_mapping = {node: i for i, node in enumerate(protein_nodes)}

    # 构建边索引
    src = [rna_mapping[node] for node in edge_df['RNA names']]
    dst = [protein_mapping[node] for node in edge_df['Protein names']]
    rna_protein_edge_index = torch.tensor([src, dst], dtype=torch.long)

    # 将节点和边信息添加到HeteroData对象中
    data['rna'].num_nodes = len(rna_mapping)
    data['protein'].num_nodes = len(protein_mapping)
    data['rna', 'interacts_with', 'protein'].edge_index = rna_protein_edge_index
    data['rna'].id = rna_nodes
    data['protein'].id = protein_nodes

    # ==================== 2. 保存和输出信息 ====================
    torch.save(data, save_path)
    print("\n完整异构图形信息:")
    print(data)

    print("\n节点类型和数量:")
    for node_type in data.node_types:
        print(f"{node_type}: {data[node_type].num_nodes}")

    print("\n边类型和数量:")
    for edge_type in data.edge_types:
        print(f"{edge_type}: {data[edge_type].edge_index.shape[1]}")

    return data


# 调用函数构建图
complete_graph = build_graph(
    rna_protein_file='../Data/RPI7317.xlsx',
    save_path='../Data/graph_7317.pt'
)