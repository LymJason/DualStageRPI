import os
import numpy as np
import torch
from Bio.PDB import PDBParser
from torch_geometric.data import HeteroData
from concurrent.futures import ThreadPoolExecutor, as_completed

# 设置路径 (Adjust these paths if necessary)
pdb_dir = "../Data/AlphaFold_PDB_NPInter5"  # Source PDB directory
output_dir = "../Data/Protein_Graph_NPInter5"  # Output directory for processed graphs
os.makedirs(output_dir, exist_ok=True)

# 参数设置 from Contact_map_2241.py and Contact_map_8.py
SIGMA_DISTANCE = 1.0  # From Contact_map_2241.py, as it's tied to the new edge_attr formula
MAX_DISTANCE = 8.0  # Consistent in both

# Amino acid definitions from Contact_map_2241.py
AMINO_ACIDS_3 = [  # Using 3-letter codes as PDBParser gives 3-letter codes
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'
]
AA_3TO1 = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
    'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
    'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
    'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    'MSE': 'M'  # Selenomethionine, treat as Methionine
}
AA_1TOIDX = {v: i for i, v in enumerate(sorted(list(set(AA_3TO1.values()))))}  # Ensure unique 1-letter codes
NUM_AMINO_ACIDS = len(AA_1TOIDX)


def get_res_onehot(resname_3letter):
    onehot = np.zeros(NUM_AMINO_ACIDS, dtype=np.float32)
    aa1 = AA_3TO1.get(resname_3letter, None)
    if aa1 is not None and aa1 in AA_1TOIDX:
        onehot[AA_1TOIDX[aa1]] = 1
    return onehot


def compute_angle(a, b, c):
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return 0.
    cos_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Clip for numerical stability
    return np.arccos(cos_angle)


def get_protein_hetero_graph_data(pdb_file, sigma=SIGMA_DISTANCE, max_dist=MAX_DISTANCE):
    """
    Input a PDB file, return a PyG HeteroData object for chain "A".
    Features inspired by Contact_map_2241.py.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)

    if not structure or len(structure) == 0:
        raise ValueError(f"Could not parse structure from {pdb_file}")
    model = structure[0]

    if "A" not in model:
        raise ValueError(f"Chain A not found in {pdb_file}")
    chain = model["A"]

    valid_residues = []
    for res in chain.get_residues():
        resname = res.get_resname()
        if resname == "MSE":  # Treat Selenomethionine as Methionine
            resname = "MET"

        # Skip non-amino acid HETATMs, ensure it's a standard AA, and has CA atom
        if res.id[0] == ' ' and resname in AMINO_ACIDS_3 and 'CA' in res:
            valid_residues.append(res)

    if not valid_residues:
        raise ValueError(f"No standard amino acids with CA atoms found in chain A of {pdb_file}")

    L = len(valid_residues)

    ca_coords_list = []
    aa_onehots_list = []
    res_seq_numbers = []  # Original PDB residue numbers
    res_names_1letter = []

    for i, res in enumerate(valid_residues):
        ca_atom = res['CA']
        ca_coords_list.append(ca_atom.get_coord().astype(np.float32))

        resname_3letter = res.get_resname()
        if resname_3letter == "MSE": resname_3letter = "MET"
        aa_onehots_list.append(get_res_onehot(resname_3letter))
        res_seq_numbers.append(res.id[1])  # (hetfield, resseq, icode)
        res_names_1letter.append(AA_3TO1[resname_3letter])

    ca_coords = np.stack(ca_coords_list, axis=0)
    aa_onehots = np.stack(aa_onehots_list, axis=0)

    # Distances and angles (as in Contact_map_2241.py)
    dist2prev = np.zeros((L, 1), dtype=np.float32)
    dist2next = np.zeros((L, 1), dtype=np.float32)
    angle = np.zeros((L, 1), dtype=np.float32)

    for i in range(L):
        if i > 0:
            dist2prev[i, 0] = np.linalg.norm(ca_coords[i] - ca_coords[i - 1])
        if i < L - 1:
            dist2next[i, 0] = np.linalg.norm(ca_coords[i] - ca_coords[i + 1])
        if 0 < i < L - 1:
            angle[i, 0] = compute_angle(ca_coords[i - 1], ca_coords[i], ca_coords[i + 1])
        # else angle remains 0.0 (ends of chain)

    # Node features
    # [CA_coords (3), onehot (NUM_AMINO_ACIDS), residue_index (1), dist2prev (1), dist2next (1), angle (1)]
    residue_indices = np.arange(L).reshape(-1, 1).astype(np.float32)
    node_features = np.concatenate([
        ca_coords,
        aa_onehots,
        residue_indices,
        dist2prev,
        dist2next,
        angle
    ], axis=1)

    # Pairwise distances for edges
    dists_matrix = np.linalg.norm(ca_coords[:, None, :] - ca_coords[None, :, :], axis=-1)

    edge_index_list = []
    edge_attr_list = []

    for i in range(L):
        for j in range(L):
            if i == j:
                continue

            dist_ij = dists_matrix[i, j]
            if dist_ij < max_dist:
                edge_index_list.append([i, j])
                exp_weight = np.exp(-((dist_ij - max_dist) ** 2) / (2 * sigma ** 2)) if sigma > 0 else 0.0
                edge_attr_list.append([dist_ij, exp_weight])

    if not edge_index_list:  # Handle cases with no edges
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).T
        edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

    # Construct HeteroData
    data = HeteroData()
    data['aa'].x = torch.from_numpy(node_features).float()
    data['aa'].sequence = "".join(res_names_1letter)
    data['aa'].resseq = torch.tensor(res_seq_numbers, dtype=torch.long)
    data['aa'].ca_xyz = torch.from_numpy(ca_coords).float()
    data['aa'].aa_onehot = torch.from_numpy(aa_onehots).float()

    edge_type = ('aa', 'contact', 'aa')
    data[edge_type].edge_index = edge_index
    data[edge_type].edge_attr = edge_attr

    data.id = os.path.splitext(os.path.basename(pdb_file))[0]
    data.chain = "A"

    return data


def process_pdb(pdb_file_name):  # Renamed argument for clarity
    full_path = os.path.join(pdb_dir, pdb_file_name)
    base_name = os.path.splitext(pdb_file_name)[0]
    output_file = os.path.join(output_dir, f"{base_name}.pt")

    try:
        data = get_protein_hetero_graph_data(full_path)
        if data is None:  # Should be handled by exceptions in get_protein_hetero_graph_data
            return f"处理返回None: {base_name}"
        torch.save(data, output_file)
        return f"已保存: {base_name}.pt"
    except Exception as e:
        return f"处理失败: {base_name} - {type(e).__name__}: {e}"


def main():
    pdb_files = [f for f in os.listdir(pdb_dir) if f.endswith(".pdb")]
    print(f"🔍 共找到 {len(pdb_files)} 个 PDB 文件，开始构建 PyG 异构图数据...")
    print(f"Output directory: {output_dir}")
    print(f"Using SIGMA_DISTANCE: {SIGMA_DISTANCE}, MAX_DISTANCE: {MAX_DISTANCE}")
    print(f"Number of amino acid types for one-hot encoding: {NUM_AMINO_ACIDS}")
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as executor:
        futures = [executor.submit(process_pdb, pdb_file) for pdb_file in pdb_files]

        for i, future in enumerate(as_completed(futures)):
            print(f"({i + 1}/{len(pdb_files)}) {future.result()}")

    print(f"\n✅ 所有蛋白质异构图已成功保存至: {output_dir}")


if __name__ == "__main__":

    main()