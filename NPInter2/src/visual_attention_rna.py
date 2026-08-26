# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from torch_geometric.data import Batch
from modelbase import RPIModel, MV_RPI_Block

# 字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)


class MV_RPI_Block_RNAAttention(MV_RPI_Block):
    def forward(self, rna_node_x, prot_node_x, T=0.1):
        x1 = self.W1_attention(rna_node_x)
        x2 = self.W2_attention(prot_node_x)
        return self.rna_attention_with_weights(x1, x2, T)

    def rna_attention_with_weights(self, h1, h2, T):
        # 以蛋白质全局上下文为 Query，计算每个 RNA 节点的注意力得分
        prot_global = h2.mean(dim=0, keepdim=True)
        scores = torch.matmul(h1, prot_global.t())
        rna_attn = torch.softmax(scores / T, dim=0)
        return rna_attn.detach().cpu().numpy()


class RPIModel_RNAAttention(RPIModel):
    def __init__(self, hidden_dim=128):
        super().__init__(hidden_dim)
        self.mv_rpi_block = MV_RPI_Block_RNAAttention(
            n_heads=2, in_features=hidden_dim, head_out_feats=hidden_dim // 2
        )

    def forward(self, rna_data, prot_data, T=0.1):
        rna_out = self.rna_graph_encoder(rna_data)
        prot_out = self.prot_graph_encoder(prot_data)
        r_node_x = rna_out['nt'].x if hasattr(rna_out, 'nt') and isinstance(rna_out, dict) else rna_out.x
        p_node_x = prot_out['aa'].x if hasattr(prot_out, 'aa') and isinstance(prot_out, dict) else prot_out.x
        return self.mv_rpi_block(r_node_x, p_node_x, T=T)


def get_nucleotide_info(rna_data):
    """提取位置序号、碱基单字母、完整序列字符串（无坐标）"""
    nt_node = rna_data['nt']
    seq_len = nt_node.x.shape[0]
    positions = np.arange(seq_len)
    nt_letters = ['N'] * seq_len
    full_sequence = None

    # 尝试从不同属性获取完整序列
    if hasattr(nt_node, 'sequence'):
        full_sequence = nt_node.sequence
    elif hasattr(rna_data, 'sequence'):
        full_sequence = rna_data.sequence

    if full_sequence is not None:
        if isinstance(full_sequence, str):
            nt_letters = [c.upper() if c.isalpha() else 'N' for c in full_sequence[:seq_len]]
        elif isinstance(full_sequence, (list, tuple)):
            nt_letters = [str(c).upper()[:1] if c else 'N' for c in full_sequence[:seq_len]]
        elif hasattr(full_sequence, 'cpu'):  # Tensor
            seq_arr = full_sequence.cpu().numpy()
            if seq_arr.dtype.kind in ['U', 'S', 'O']:
                nt_letters = [str(c).upper()[:1] if c else 'N' for c in seq_arr[:seq_len]]

    # 统一转为 1-based
    positions = positions + 1
    # 返回完整序列字符串用于窗口提取
    full_seq_str = ''.join(nt_letters) if full_sequence is None else (
        full_sequence.upper() if isinstance(full_sequence, str) else
        ''.join([str(c).upper()[:1] if c else 'N' for c in full_sequence[:seq_len]])
    )
    return positions, nt_letters, full_seq_str


def extract_window_sequence(full_seq, center_pos_1based, window_size=5):
    """
    提取中心位置前后 window_size 的窗口序列
    :param full_seq: 完整序列字符串 (0-based 索引)
    :param center_pos_1based: 中心位置的 1-based 序号
    :param window_size: 前后各取多少个碱基
    :return: 格式化的窗口字符串，如 "...ACG*UUG..."，*标记中心位置
    """
    center_idx = center_pos_1based - 1  # 转为 0-based
    start = max(0, center_idx - window_size)
    end = min(len(full_seq), center_idx + window_size + 1)

    window = list(full_seq[start:end])
    # 标记中心位置
    if 0 <= center_idx - start < len(window):
        window[center_idx - start] = f"*{window[center_idx - start]}*"

    # 添加省略号表示边界
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(full_seq) else ""
    return f"{prefix}{''.join(window)}{suffix}"


def print_topk_nucleotides(rna_name, prot_name, positions, attn, nt_letters,
                           full_seq_str, top_k_pct=5, window_size=5):
    """✅ 新增 window_size 参数，输出带窗口序列的表格"""
    attn_flat = attn.flatten()
    threshold = np.percentile(attn_flat, 100 - top_k_pct)
    top_mask = attn_flat >= threshold
    top_indices = np.where(top_mask)[0]
    if len(top_indices) == 0:
        print("⚠️ 未找到高注意力核苷酸");
        return

    sorted_indices = top_indices[np.argsort(attn_flat[top_indices])[::-1]]
    print(f"\n🔬 分析: RNA = {rna_name} -> Protein = {prot_name}")
    print(f"🔍 高注意力核苷酸 (Top {top_k_pct}%, 共 {len(sorted_indices)} 个):")
    print("-" * 70)
    print(f"{'排名':<6} {'残基':<10} {'窗口序列':<25} {'注意力得分':<10}")
    print("-" * 70)

    combined_list = []
    for rank, idx in enumerate(sorted_indices, 1):
        pos_num = int(positions[idx])
        score = attn_flat[idx]
        nt = nt_letters[idx]
        residue_str = f"#{pos_num}{nt}"

        # ✅ 提取窗口序列
        window_seq = extract_window_sequence(full_seq_str, pos_num, window_size)

        combined_list.append(residue_str)
        print(f"{rank:<6} {residue_str:<10} {window_seq:<25} {score:.4f}")

    print("-" * 70)
    print(f"📋 残基列表: {', '.join(combined_list)}")
    print(f"💡 窗口大小: ±{window_size}nt, * 标记中心位置")


def visualize_rna_1d_with_labels(positions, attn, rna_name, prot_name,
                                 nt_letters=None, full_seq_str="",
                                 top_k_pct=1, label_top_n=10, window_size=3):
    """✅ 可视化标注中可选添加短窗口序列"""
    attn_flat = attn.flatten()
    threshold = np.percentile(attn_flat, 100 - top_k_pct)
    top_mask = attn_flat >= threshold
    top_indices = np.where(top_mask)[0]
    top_sorted = np.argsort(attn_flat)[::-1][:label_top_n]

    fig, ax = plt.subplots(figsize=(14, 6))

    # 背景连线（模拟序列骨架）
    ax.plot(positions, attn_flat, color='#CCCCCC', linewidth=1.5, alpha=0.5, zorder=1)

    # 普通节点
    ax.scatter(positions, attn_flat, c='#AAAAAA', s=20, alpha=0.6, edgecolors='none', zorder=2)

    # 高亮节点 (Top K)
    if len(top_indices) > 0:
        top_colors = plt.cm.Reds(attn_flat[top_indices] / (attn_flat.max() + 1e-8))
        ax.scatter(positions[top_indices], attn_flat[top_indices],
                   c=top_colors, s=120, alpha=0.95, edgecolors='black', linewidth=0.8, zorder=10)

    # 标注 Top N
    for idx in top_sorted:
        if not top_mask[idx]: continue
        pos_num = int(positions[idx])
        nt = nt_letters[idx] if nt_letters else ''

        # 标签格式: #位置+碱基 (可选短窗口)
        if window_size > 0 and full_seq_str:
            short_win = extract_window_sequence(full_seq_str, pos_num, window_size)
            # 截断过长窗口避免重叠
            if len(short_win) > 15:
                short_win = short_win[:6] + "..." + short_win[-6:]
            label = f"#{pos_num}{nt}\n{short_win}"
        else:
            label = f"#{pos_num}{nt}" if nt and nt != 'N' else f"#{pos_num}"

        ax.annotate(label, xy=(pos_num, attn_flat[idx]), xytext=(0, 12),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.25', facecolor='yellow', alpha=0.85),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=1), zorder=15)

    # 样式对齐 Protein 脚本
    ax.set_xlabel('Sequence Position', fontsize=11)
    ax.set_ylabel('Attention Score', fontsize=11)
    ax.set_title(f"{rna_name} -> {prot_name}\n关键核苷酸 (Top {top_k_pct}%)", fontsize=13, pad=15)
    ax.grid(True, linestyle='--', alpha=0.3)

    legend_text = f"高亮: {len(top_indices)} | 最高分: {attn_flat.max():.4f}"
    ax.text(0.02, 0.95, legend_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.show()
    return fig


if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_PATH = "./checkpoints/rpi_model_fold1_best.pth"
    # 样本数据路径（请按需修改）
    RNA_FILE = "../Data/RNA_Graph_fm/n375745.pt"
    PROT_FILE = "../Data/Protein_Graph_EMS/Q13148.pt"

    RNA_NAME = os.path.splitext(os.path.basename(RNA_FILE))[0]
    PROT_NAME = os.path.splitext(os.path.basename(PROT_FILE))[0]

    # ✅ 可配置窗口大小
    WINDOW_SIZE = 5  # 前后各取 5 个核苷酸

    print(f"🚀 设备: {DEVICE}")
    print(f"📁 RNA: {RNA_NAME} -> Protein: {PROT_NAME}")
    print(f"🪟 窗口序列大小: ±{WINDOW_SIZE}nt\n")

    if not os.path.exists(RNA_FILE) or not os.path.exists(PROT_FILE):
        print(f"❌ 数据文件不存在")
    else:
        rna_data_raw = torch.load(RNA_FILE, weights_only=False)
        prot_data_raw = torch.load(PROT_FILE, weights_only=False)

        model = RPIModel_RNAAttention().to(DEVICE)
        if os.path.exists(MODEL_PATH):
            ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
            state_dict = ckpt if 'state_dict' not in ckpt else ckpt['state_dict']
            model.load_state_dict(state_dict, strict=False)
            print("✅ 模型权重加载成功")

        model.eval()

        with torch.no_grad():
            rna_attn = model(
                Batch.from_data_list([rna_data_raw]).to(DEVICE),
                Batch.from_data_list([prot_data_raw]).to(DEVICE),
                T=0.1
            )

        # ✅ 获取核苷酸信息（含完整序列字符串）
        positions, nt_letters, full_seq_str = get_nucleotide_info(rna_data_raw)

        # ✅ 打印 Top-K（带窗口序列）
        print_topk_nucleotides(RNA_NAME, PROT_NAME, positions, rna_attn,
                               nt_letters=nt_letters, full_seq_str=full_seq_str,
                               top_k_pct=5, window_size=WINDOW_SIZE)

        # ✅ 1D 可视化（标注中可选显示短窗口）
        try:
            visualize_rna_1d_with_labels(
                positions, rna_attn,
                rna_name=RNA_NAME, prot_name=PROT_NAME,
                nt_letters=nt_letters, full_seq_str=full_seq_str,
                top_k_pct=5, label_top_n=15, window_size=3  # 图中标注用较小窗口避免重叠
            )
        except Exception as e:
            print(f"⚠️ 可视化失败: {e}")