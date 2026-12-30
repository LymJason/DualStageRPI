import os
import subprocess
import numpy as np
import torch
from torch_geometric.data import HeteroData

# 设置图保存路径
GRAPH_OUTPUT_DIR = "../Data/RNA_Graph_7317"
os.makedirs(GRAPH_OUTPUT_DIR, exist_ok=True)


class RNA:
    def __init__(self, sequence=None, id=None, mode="load_or_build"):
        """
        :param sequence: RNA 序列（如 "AGUC"）
        :param id: RNA ID
        :param mode: 'build' 总是重新构建；'load_or_build' 优先加载已有 .pt
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.id = id
        self.sequence = self.clean_rna_sequence(sequence)

        if mode == "load_or_build":
            graph_path = os.path.join(GRAPH_OUTPUT_DIR, f"{id}.pt")
            if os.path.exists(graph_path):
                print(f"🔄 正在从 {graph_path} 加载图...")
                self.graph = torch.load(graph_path, weights_only=False)
                self.graph.to(self.device)
                return

        print(f"🔨 图文件不存在，正在从序列构建图: {id}")
        self.base_pair_probability_matrix = self.rna_fold_base_pair_probability_adjacent()
        self.graph = self.create_graph()

    def clean_rna_sequence(self, sequence):
        sequence = sequence.upper()
        valid_nucleotides = {"A", "U", "C", "G"}
        cleaned = []

        for i, nt in enumerate(sequence):
            if nt == "T":
                cleaned.append("U")
            elif nt in valid_nucleotides:
                cleaned.append(nt)
            else:
                print(f"⚠️ 注意：位置 {i} 的字符 '{nt}' 不是合法 RNA 核苷酸，已跳过")
                continue

        if not cleaned:
            raise ValueError("序列清洗后为空，请检查输入序列是否有效")

        return "".join(cleaned)

    def save_graph(self):
        output_path = os.path.join(GRAPH_OUTPUT_DIR, f"{self.id}.pt")
        torch.save(self.graph, output_path)
        print(f"💾 图已保存至: {output_path}")

    def rna_fold_base_pair_probability_adjacent(self):
        """使用 RNAplfold 计算局部碱基对概率矩阵"""
        try:
            window_size = min(80, len(self.sequence))
            subprocess.run(
                ["RNAplfold", "-W", str(window_size), "-L", "40", "-u", "1"],
                input=self.sequence,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as e:
            print(f"RNAplfold执行失败: {e}")
            return None

        prob_matrix_file = "plfold_dp.ps"
        base_pair_prob_matrix = np.zeros((len(self.sequence), len(self.sequence)))

        try:
            with open(prob_matrix_file, "r") as f:
                data_started = False
                for line in f:
                    if line.strip() == "%start of base pair probability data":
                        data_started = True
                        continue
                    if not data_started:
                        continue

                    parts = line.split()
                    if len(parts) == 4 and parts[-1] == "ubox":
                        i, j, prob = int(parts[0]) - 1, int(parts[1]) - 1, float(parts[2])
                        base_pair_prob_matrix[i, j] = prob
                        base_pair_prob_matrix[j, i] = prob
                    else:
                        break
        except FileNotFoundError:
            print("未找到RNAplfold输出文件")
            return None

        return base_pair_prob_matrix

    def create_graph(self):
        """构建 RNA 分子内图（共价键边 + 氢键配对概率边）"""
        nucleotide_to_idx = {"A": 0, "U": 1, "C": 2, "G": 3}
        x = torch.zeros((len(self.sequence), 4))
        for i, nt in enumerate(self.sequence):
            if nt in nucleotide_to_idx:
                x[i, nucleotide_to_idx[nt]] = 1

        cov_edge_index, cov_edge_attr = [], []
        h_edge_index, h_edge_attr = [], []
        n = len(self.sequence)

        for i in range(n - 1):
            cov_edge_index.extend([[i, i + 1], [i + 1, i]])
            cov_edge_attr.extend([1.0, 1.0])

        if self.base_pair_probability_matrix is not None:
            for i in range(n):
                for j in range(i + 1, n):
                    prob = self.base_pair_probability_matrix[i, j]
                    if prob > 0:
                        h_edge_index.extend([[i, j], [j, i]])
                        h_edge_attr.extend([prob, prob])

        cov_edge_index = (
            torch.tensor(cov_edge_index, dtype=torch.long).t().contiguous()
            if cov_edge_index
            else torch.empty((2, 0), dtype=torch.long)
        )
        cov_edge_attr = (
            torch.tensor(cov_edge_attr, dtype=torch.float)
            if cov_edge_attr
            else torch.empty((0,), dtype=torch.float)
        )
        h_edge_index = (
            torch.tensor(h_edge_index, dtype=torch.long).t().contiguous()
            if h_edge_index
            else torch.empty((2, 0), dtype=torch.long)
        )
        h_edge_attr = (
            torch.tensor(h_edge_attr, dtype=torch.float)
            if h_edge_attr
            else torch.empty((0,), dtype=torch.float)
        )

        data = HeteroData()
        data["nt"].x = x
        data["nt"].sequence = self.sequence
        data["nt"].id = self.id
        data[("nt", "covalent", "nt")].edge_index = cov_edge_index
        data[("nt", "covalent", "nt")].edge_attr = cov_edge_attr
        data[("nt", "hydrogen", "nt")].edge_index = h_edge_index
        data[("nt", "hydrogen", "nt")].edge_attr = h_edge_attr
        return data
