import os
import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from torch_geometric.data import HeteroData
from concurrent.futures import ThreadPoolExecutor, as_completed

# 设置路径
pdb_dir = "../Data/AlphaFold_PDB"
output_dir = "../Data/Protein_Graph_7317"
os.makedirs(output_dir, exist_ok=True)

# 参数设置
SIGMA_DISTANCE = 8.0
MAX_DISTANCE = 8.0  # 只保留距离小于该值的边

# 氨基酸按化学性质分组（4类）
AA_GROUPS = {
    # 非极性、疏水性氨基酸 - Group 0
    'G': 0, 'A': 0, 'V': 0, 'L': 0, 'I': 0, 'P': 0, 'F': 0,
    # 极性、中性氨基酸 - Group 1
    'W': 1, 'S': 1, 'Y': 1, 'C': 1, 'M': 1, 'N': 1, 'Q': 1, 'T': 1,
    # 酸性氨基酸 - Group 2
    'D': 2, 'E': 2,
    # 碱性氨基酸 - Group 3
    'K': 3, 'R': 3, 'H': 3
}

def get_protein_hetero_graph_data(pdb_file, sigma=SIGMA_DISTANCE, max_dist=MAX_DISTANCE):
    """
    输入一个 PDB 文件，返回一个 PyG 的 HeteroData 对象
    包含：
        - 'aa' 类型的节点特征：one-hot 编码
        - ('aa', 'interact', 'aa') 类型的边（仅保留距离 < max_dist 的边）
        - 边属性：exp(-distance/sigma)
    """
    parser = PDBParser()
    structure = parser.get_structure("protein", pdb_file)
    model = structure[0]
    chain = model["A"]
    residues = list(chain.get_residues())

    L = len(residues)

    # Step 1: 提取坐标
    coords = []

    for res in residues:
        try:
            atom = res['CA']
        except KeyError:
            coords.append(None)
            continue

        coords.append(atom.get_coord())

    # Step 2: 构建距离矩阵
    distance_map = np.zeros((L, L), dtype=np.float32)
    for i in range(L):
        if coords[i] is None:
            continue
        for j in range(i + 1, L):
            if coords[j] is None:
                continue
            dist = np.linalg.norm(coords[i] - coords[j])
            distance_map[i, j] = distance_map[j, i] = dist

    # Step 3: 构建边和边属性（只保留距离小于 MAX_DISTANCE 的边）
    edge_index = []
    edge_attr = []

    for i in range(L):
        for j in range(L):
            if i == j:
                continue
            dist = distance_map[i, j]
            if dist == 0 or dist > max_dist:
                continue

            weight = np.exp(-dist / sigma)
            edge_index.append([i, j])
            edge_attr.append(weight)

    edge_index = torch.tensor(edge_index, dtype=torch.long).T
    edge_attr = torch.tensor(edge_attr, dtype=torch.float).unsqueeze(-1)

    # Step 4: 构造节点特征（One-Hot 编码）
    sequence = "".join([seq1(res.get_resname()) for res in residues])

    # 构建 group ID 列表
    group_ids = [AA_GROUPS.get(aa, 0) for aa in sequence]
    group_ids_tensor = torch.tensor(group_ids, dtype=torch.long)

    # 构建 one-hot 编码 (L, 4)
    x = torch.nn.functional.one_hot(group_ids_tensor, num_classes=4).float()  # shape: [L, 4]

    # Step 5: 构建 HeteroData 图
    data = HeteroData()

    # 添加氨基酸节点
    data['aa'].x = x
    data['aa'].sequence = sequence

    # 添加边
    data[('aa', 'interact', 'aa')].edge_index = edge_index
    data[('aa', 'interact', 'aa')].edge_attr = edge_attr

    return data


def process_pdb(pdb_file):
    full_path = os.path.join(pdb_dir, pdb_file)
    base_name = os.path.splitext(pdb_file)[0]
    output_file = os.path.join(output_dir, f"{base_name}.pt")

    try:
        data = get_protein_hetero_graph_data(full_path)
        torch.save(data, output_file)
        return f"✅ 已保存: {base_name}.pt"
    except Exception as e:
        return f"❌ 处理失败: {base_name} - {e}"


def main():
    pdbs = [f for f in os.listdir(pdb_dir) if f.endswith(".pdb")]
    print(f"🔍 共找到 {len(pdbs)} 个 PDB 文件，开始构建 PyG 异构图数据...")

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(process_pdb, pdb_file) for pdb_file in pdbs]

        for future in as_completed(futures):
            print(future.result())

    print(f"\n✅ 所有蛋白质异构图已成功保存至: {output_dir}")


if __name__ == "__main__":
    main()