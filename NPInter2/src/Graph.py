import torch
import pandas as pd
from torch_geometric.data import HeteroData

def build_graph(
        rna_protein_file,
        save_path='graph.pt'
):
    """构建完整的异构图"""
    data = HeteroData()

    # ==================== 1. 构建RNA-Protein部分 ====================
    print("构建RNA-Protein网络...")
    edge_df = pd.read_csv(rna_protein_file, sep='\t')
    rna_protein_df = edge_df[(edge_df['Source Node Attribute'] == 'lncRNA') &
                             (edge_df['Target Node Attribute'] == 'protein')]

    rna_nodes = rna_protein_df['source_node'].unique()
    protein_nodes = rna_protein_df['target_node'].unique()

    rna_mapping = {node: i for i, node in enumerate(rna_nodes)}
    protein_mapping = {node: i for i, node in enumerate(protein_nodes)}

    src = [rna_mapping[node] for node in rna_protein_df['source_node']]
    dst = [protein_mapping[node] for node in rna_protein_df['target_node']]
    rna_protein_edge_index = torch.tensor([src, dst], dtype=torch.long)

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

complete_graph = build_graph(
    rna_protein_file='../Data/NPInter2.csv',
    save_path='../Data/graph.pt'
)