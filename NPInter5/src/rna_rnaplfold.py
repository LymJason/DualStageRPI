import os
import subprocess
import numpy as np
import torch
from torch_geometric.data import HeteroData
from multiprocessing import Pool, Lock

# 设置全局变量
GRAPH_OUTPUT_DIR = "../Data/RNA_Graph_NPInter5"
os.makedirs(GRAPH_OUTPUT_DIR, exist_ok=True)
lock = Lock()  # 用于多线程写入时的同步

class RNA:
    def __init__(self, sequence=None, id=None, mode="load_or_build"):
        """
        :param sequence: RNA 序列（如 "AGUC"）
        :param id: 原始 ID（如 Q8NEI3）
        :param mode: 模式，可选：
                     - 'build': 总是重新构建图
                     - 'load_or_build': 先尝试从 .pt 加载，失败则构建并保存
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.id = id
        self.sequence = self.clean_rna_sequence(sequence)

        # 根据模式选择加载方式
        if mode == "load_or_build":
            graph_path = os.path.join(GRAPH_OUTPUT_DIR, f"{id}.pt")
            if os.path.exists(graph_path):
                print(f"🔄 正在从 {graph_path} 加载图...")
                self.graph = torch.load(graph_path, weights_only=False)
                self.graph.to(self.device)  # 确保图在正确设备上
                return

        # 如果没有加载成功，则从头构建图
        print(f"🔨 图文件不存在，正在从序列构建图: {id}")
        self.base_pair_probability_matrix = self.rna_fold_base_pair_probability_adjacent()
        self.graph = self.create_graph()
        self.save_graph()

    def clean_rna_sequence(self, sequence):
        sequence = sequence.upper()
        valid_nucleotides = {'A', 'U', 'C', 'G'}
        cleaned = []

        for i, nt in enumerate(sequence):
            if nt == 'T':
                cleaned.append('U')
            elif nt in valid_nucleotides:
                cleaned.append(nt)
            else:
                print(f"⚠️ 注意：位置 {i} 的字符 '{nt}' 不是合法 RNA 核苷酸，已跳过")
                continue

        if not cleaned:
            raise ValueError("序列清洗后为空，请检查输入序列是否有效")

        return ''.join(cleaned)

    def save_graph(self):
        """将当前构建的图保存为 .pt 文件"""
        output_path = os.path.join(GRAPH_OUTPUT_DIR, f"{self.id}.pt")
        with lock:  # 确保多线程写入时的安全性
            torch.save(self.graph, output_path)
        print(f"💾 图已保存至: {output_path}")

    def rna_fold_base_pair_probability_adjacent(self):
        """使用 RNAplfold 构建碱基对概率矩阵"""
        try:
            window_size = min(80, len(self.sequence))
            subprocess.run(
                ["RNAplfold", "-W", str(window_size), "-L", "40", "-u", "1"],
                input=self.sequence,
                text=True,
                check=True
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
        """创建图结构"""
        nucleotide_to_idx = {'A': 0, 'U': 1, 'C': 2, 'G': 3}
        x = torch.zeros((len(self.sequence), 4))
        for i, nt in enumerate(self.sequence):
            if nt in nucleotide_to_idx:
                x[i, nucleotide_to_idx[nt]] = 1

        # 共价键边和属性
        cov_edge_index = []
        cov_edge_attr = []

        # 氢键边和属性
        h_edge_index = []
        h_edge_attr = []

        n = len(self.sequence)

        # 添加共价键
        for i in range(n - 1):
            cov_edge_index.extend([[i, i + 1], [i + 1, i]])
            cov_edge_attr.extend([1.0, 1.0])

        # 添加氢键
        if self.base_pair_probability_matrix is not None:
            for i in range(n):
                for j in range(i + 1, n):
                    prob = self.base_pair_probability_matrix[i, j]
                    if prob > 0:
                        h_edge_index.extend([[i, j], [j, i]])
                        h_edge_attr.extend([prob, prob])

        # 转换为 tensor
        cov_edge_index = torch.tensor(cov_edge_index, dtype=torch.long).t().contiguous() if cov_edge_index else torch.empty((2, 0), dtype=torch.long)
        cov_edge_attr = torch.tensor(cov_edge_attr, dtype=torch.float) if cov_edge_attr else torch.empty((0,), dtype=torch.float)

        h_edge_index = torch.tensor(h_edge_index, dtype=torch.long).t().contiguous() if h_edge_index else torch.empty((2, 0), dtype=torch.long)
        h_edge_attr = torch.tensor(h_edge_attr, dtype=torch.float) if h_edge_attr else torch.empty((0,), dtype=torch.float)

        # 构建 HeteroData 对象
        data = HeteroData()

        # 设置节点类型 'nt' 及其特征
        data['nt'].x = x
        data['nt'].sequence = self.sequence
        data['nt'].id = self.id

        # 添加共价键边：('nt', 'covalent', 'nt')
        data[('nt', 'covalent', 'nt')].edge_index = cov_edge_index
        data[('nt', 'covalent', 'nt')].edge_attr = cov_edge_attr

        # 添加氢键边：('nt', 'hydrogen', 'nt')
        data[('nt', 'hydrogen', 'nt')].edge_index = h_edge_index
        data[('nt', 'hydrogen', 'nt')].edge_attr = h_edge_attr

        return data


def parse_fasta(fasta_file):
    """
    解析 FASTA 文件，返回 [(id, sequence)] 列表
    支持多行序列拼接
    """
    entries = []
    with open(fasta_file, 'r') as f:
        name = None
        seq_acc = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    entries.append((name, ''.join(seq_acc)))
                name = line[1:]
                seq_acc = []
            else:
                seq_acc.append(line)
        if name is not None:
            entries.append((name, ''.join(seq_acc)))
    return entries


def process_rna(entry):
    """处理单个 RNA 条目"""
    id, sequence = entry
    try:
        RNA(sequence=sequence, id=id, mode="load_or_build")
    except Exception as e:
        print(f"❌ 处理失败: {id} - {e}")


def main():
    # 设置路径
    input_file = "../Data/rna_sequences_NPInter5.fasta"
    output_dir = "../Data/RNA_Graph_NPInter5"
    os.makedirs(output_dir, exist_ok=True)

    # 解析 FASTA 文件
    entries = parse_fasta(input_file)
    print(f"🔍 共找到 {len(entries)} 个 RNA 条目")

    # 使用多核 CPU 并行处理
    num_workers = os.cpu_count() or 1  # 自动检测可用核心数
    print(f"🚀 使用 {num_workers} 个核心进行并行处理...")

    with Pool(processes=num_workers) as pool:
        pool.map(process_rna, entries)

    print("\n🎉 所有RNA图结构已成功生成并保存！")


if __name__ == "__main__":
    main()