# # -*- coding: utf-8 -*-
# import os
# import torch
# import numpy as np
# import random
# import matplotlib.pyplot as plt
# import matplotlib.font_manager as fm
# from torch_geometric.data import Batch
# from modelbase import RPIModel, MV_RPI_Block
#
# # ===== 0. 全局样式设置 =====
# plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei']
# plt.rcParams['axes.unicode_minus'] = False
#
# def set_seed(seed=42):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False
#
# set_seed(42)
#
# # ===== 1. 模型定义 =====
# class MV_RPI_Block_ProtAttention(MV_RPI_Block):
#     def forward(self, rna_node_x, prot_node_x, T=0.1):
#         x1 = self.W1_attention(rna_node_x)
#         x2 = self.W2_attention(prot_node_x)
#         return self.protein_attention_with_weights(x1, x2, T)
#
#     def protein_attention_with_weights(self, h1, h2, T):
#         rna_global = h1.mean(dim=0, keepdim=True)
#         scores = torch.matmul(h2, rna_global.t())
#         prot_attn = torch.softmax(scores / T, dim=0)
#         return prot_attn.detach().cpu().numpy()
#
# class RPIModel_ProtAttention(RPIModel):
#     def __init__(self, hidden_dim=128):
#         super().__init__(hidden_dim)
#         self.mv_rpi_block = MV_RPI_Block_ProtAttention(
#             n_heads=2, in_features=hidden_dim, head_out_feats=hidden_dim // 2
#         )
#
#     def forward(self, rna_data, prot_data, T=0.1):
#         rna_out = self.rna_graph_encoder(rna_data)
#         prot_out = self.prot_graph_encoder(prot_data)
#         r_node_x = rna_out['nt'].x if hasattr(rna_out, 'nt') and isinstance(rna_out, dict) else rna_out.x
#         p_node_x = prot_out['aa'].x if hasattr(prot_out, 'aa') and isinstance(prot_out, dict) else prot_out.x
#         return self.mv_rpi_block(r_node_x, p_node_x, T=T)
#
# # ===== 2. 数据处理 =====
# def get_residue_info(prot_data):
#     aa_node = prot_data['aa']
#     coords = aa_node.ca_xyz.cpu().numpy() if hasattr(aa_node, 'ca_xyz') else (
#         aa_node.pos.cpu().numpy() if hasattr(aa_node, 'pos') else np.zeros((aa_node.x.shape[0], 3)))
#     positions = aa_node.residue_id.cpu().numpy() if hasattr(aa_node, 'residue_id') else np.arange(coords.shape[0])
#     if positions.min() == 0: positions = positions + 1
#     aa_letters = ['X'] * coords.shape[0]
#     sequence = getattr(aa_node, 'sequence', getattr(prot_data, 'sequence', None))
#     if sequence is not None:
#         if isinstance(sequence, str):
#             aa_letters = [c.upper() for c in sequence[:len(coords)]]
#         elif hasattr(sequence, 'cpu'):
#             aa_letters = [str(c).upper()[:1] for c in sequence.cpu().numpy()[:len(coords)]]
#     return coords, positions, aa_letters
#
# # ===== 3. 核心绘图函数 (封闭矩形框版本) =====
# def visualize_attention_publication_style(positions, attn, rna_name, prot_name, aa_letters,
#                                           show_labels=True, start_pos=419, end_pos=454):
#     attn_flat = attn.flatten()
#     LIMON_COLOR = '#B5FF00'  # PyMOL Limon 亮绿
#     DARK_GREEN = '#4A7023'
#
#     mask = (positions >= start_pos) & (positions <= end_pos)
#     sub_pos = positions[mask]
#     sub_attn_raw = attn_flat[mask]
#     sub_aa = [aa_letters[i] for i, m in enumerate(mask) if m]
#
#     if len(sub_attn_raw) == 0: return
#
#     # # 局部归一化 [0, 1]
#     # attn_min, attn_max = sub_attn_raw.min(), sub_attn_raw.max()
#     # sub_attn = (sub_attn_raw - attn_min) / (attn_max - attn_min + 1e-9)
#     # 局部 Softmax 归一化（和为 1）
#     def softmax(x):
#         e_x = np.exp(x - np.max(x))  # 减去最大值防溢出
#         return e_x / e_x.sum()
#
#     sub_attn = softmax(sub_attn_raw)
#     # 1:1 正方形画布
#     fig, ax = plt.subplots(figsize=(8, 8))
#
#     # 绘图：无边框，颜色一致
#     ax.bar(sub_pos, sub_attn, color=LIMON_COLOR, edgecolor=LIMON_COLOR,
#            linewidth=0, alpha=1.0, width=0.8, label='Cross Attention Score')
#
#     # 物理比例锁定
#     x_range = end_pos - start_pos
#     ax.set_xlim(start_pos - 0.5, end_pos + 0.5)
#     ax.set_ylim(0, 1.1)
#     ax.set_aspect((x_range + 1) / 1.1)
#
#     # 坐标轴外观优化：显示四周所有边框
#     ax.set_facecolor('white')
#     for s in ['top', 'right', 'left', 'bottom']:
#         ax.spines[s].set_visible(True)
#         ax.spines[s].set_linewidth(1.0) # 设置边框粗细
#
#     # 刻度线设置
#     ax.tick_params(axis='both', which='major', direction='out', length=6)
#
#     # 刻度数字与标签字号
#     tick_label_size = 14
#     axis_label_size = 16
#
#     if show_labels:
#         # --- 带字版 ---
#         ax.set_xlabel("Residue Position", fontsize=axis_label_size, fontname='Arial', labelpad=12)
#         ax.set_ylabel("Normalized Score", fontsize=axis_label_size, fontname='Arial', labelpad=12)
#
#         # 图例：无边框
#         ax.legend(prop={'family': 'Arial', 'size': 12}, frameon=False, loc='upper right')
#
#         # 标注最高点
#         top_idx = np.argmax(sub_attn)
#         ax.text(sub_pos[top_idx], sub_attn[top_idx], f"#{int(sub_pos[top_idx])}{sub_aa[top_idx]}",
#                 ha='center', va='bottom', fontsize=12, fontname='Arial', color=DARK_GREEN, fontweight='bold')
#
#         # 设置刻度数字大小
#         ax.tick_params(axis='both', labelsize=tick_label_size)
#     else:
#         # --- 纯净版：对齐占位 ---
#         ax.set_xlabel(" ", fontsize=axis_label_size, labelpad=12)
#         ax.set_ylabel(" ", fontsize=axis_label_size, labelpad=12)
#
#         # 隐藏数字但保留刻度线
#         ax.set_xticklabels([])
#         ax.set_yticklabels([])
#
#         # 隐形图例占位
#         leg = ax.legend(prop={'family': 'Arial', 'size': 12}, frameon=False, loc='upper right')
#         for text in leg.get_texts(): text.set_alpha(0.0)
#         handles = leg.legend_handles if hasattr(leg, 'legend_handles') else leg.legendHandles
#         for h in handles: h.set_alpha(0.0)
#
#     # 强制所有刻度标签使用 Arial
#     for label in (ax.get_xticklabels() + ax.get_yticklabels()):
#         label.set_fontname('Arial')
#
#     plt.tight_layout()
#     # 打印前 N 个最高分数的残基
#     top_k = 10  # 可自行调整
#     top_indices = np.argsort(sub_attn)[::-1][:top_k]
#     print(f"\n📊 Top {top_k} 残基注意力分数（区间 {start_pos}-{end_pos}）:")
#     for rank, idx in enumerate(top_indices, 1):
#         pos = sub_pos[idx]
#         aa = sub_aa[idx] if idx < len(sub_aa) else '?'
#         score = sub_attn[idx]
#         print(f"  {rank:2d}. 位置 {int(pos):4d} ({aa}): {score:.6f}")
#     plt.show()
#
# # ===== 4. 主执行逻辑 =====
# if __name__ == "__main__":
#     try:
#         f_path = fm.findfont(fm.FontProperties(family='Arial'))
#         print(f"\n📢 绘图风格: Boxed Publication\n📢 字体路径: {f_path}\n" + "-" * 50)
#     except:
#         pass
#
#     DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     MODEL_PATH = "./checkpoints/rpi_model_fold1_best.pth"
#     RNA_FILE = "../Data/RNA_Graph_fm/Q07955.pt"
#     PROT_FILE = "../Data/Protein_Graph_EMS/Q07955.pt"
#
#     if os.path.exists(RNA_FILE) and os.path.exists(PROT_FILE):
#         rna_data = torch.load(RNA_FILE, weights_only=False)
#         prot_data = torch.load(PROT_FILE, weights_only=False)
#         model = RPIModel_ProtAttention().to(DEVICE)
#
#         if os.path.exists(MODEL_PATH):
#             model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False), strict=False)
#
#         model.eval()
#         with torch.no_grad():
#             prot_attn = model(Batch.from_data_list([rna_data]).to(DEVICE),
#                              Batch.from_data_list([prot_data]).to(DEVICE))
#
#         _, positions, aa_letters = get_residue_info(prot_data)
#
#         # ===== 根据蛋白名称自动选择显示区间 =====
#         prot_id = os.path.basename(PROT_FILE).split('.')[0]  # 例如 "Q07955" 或 "P35637"
#         if prot_id == "P35637":
#             start_pos, end_pos = 419, 454
#         elif prot_id == "Q07955":
#             start_pos, end_pos = 100, 196
#         else:
#             # 默认显示全部（或取你想要的安全区间）
#             start_pos = positions.min()
#             end_pos = positions.max()
#             print(f"⚠️ 未预设的蛋白 {prot_id}，显示全部残基。")
#
#         # 1. 带标签版
#         visualize_attention_publication_style(
#             positions, prot_attn, "RNA", "PROT", aa_letters, show_labels=True,
#             start_pos=start_pos, end_pos=end_pos
#         )
#         # 2. 纯净版
#         visualize_attention_publication_style(
#             positions, prot_attn, "RNA", "PROT", aa_letters, show_labels=False,
#             start_pos=start_pos, end_pos=end_pos
#         )
#     else:
#         print("❌ 错误：未找到数据文件。")
# -*- coding: utf-8 -*-
import os
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from torch_geometric.data import Batch
from modelbase import RPIModel, MV_RPI_Block

# ===== 0. 全局样式设置 =====
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ===== 1. 模型定义 =====
class MV_RPI_Block_ProtAttention(MV_RPI_Block):
    def forward(self, rna_node_x, prot_node_x, T=0.1):
        x1 = self.W1_attention(rna_node_x)
        x2 = self.W2_attention(prot_node_x)
        return self.protein_attention_with_weights(x1, x2, T)

    def protein_attention_with_weights(self, h1, h2, T):
        rna_global = h1.mean(dim=0, keepdim=True)
        scores = torch.matmul(h2, rna_global.t())
        prot_attn = torch.softmax(scores / T, dim=0)   # 全局 softmax
        return prot_attn.detach().cpu().numpy()

class RPIModel_ProtAttention(RPIModel):
    def __init__(self, hidden_dim=128):
        super().__init__(hidden_dim)
        self.mv_rpi_block = MV_RPI_Block_ProtAttention(
            n_heads=2, in_features=hidden_dim, head_out_feats=hidden_dim // 2
        )

    def forward(self, rna_data, prot_data, T=0.1):
        rna_out = self.rna_graph_encoder(rna_data)
        prot_out = self.prot_graph_encoder(prot_data)
        r_node_x = rna_out['nt'].x if hasattr(rna_out, 'nt') and isinstance(rna_out, dict) else rna_out.x
        p_node_x = prot_out['aa'].x if hasattr(prot_out, 'aa') and isinstance(prot_out, dict) else prot_out.x
        return self.mv_rpi_block(r_node_x, p_node_x, T=T)

# ===== 2. 数据处理 =====
def get_residue_info(prot_data):
    aa_node = prot_data['aa']
    coords = aa_node.ca_xyz.cpu().numpy() if hasattr(aa_node, 'ca_xyz') else (
        aa_node.pos.cpu().numpy() if hasattr(aa_node, 'pos') else np.zeros((aa_node.x.shape[0], 3)))
    positions = aa_node.residue_id.cpu().numpy() if hasattr(aa_node, 'residue_id') else np.arange(coords.shape[0])
    if positions.min() == 0: positions = positions + 1
    aa_letters = ['X'] * coords.shape[0]
    sequence = getattr(aa_node, 'sequence', getattr(prot_data, 'sequence', None))
    if sequence is not None:
        if isinstance(sequence, str):
            aa_letters = [c.upper() for c in sequence[:len(coords)]]
        elif hasattr(sequence, 'cpu'):
            aa_letters = [str(c).upper()[:1] for c in sequence.cpu().numpy()[:len(coords)]]
    return coords, positions, aa_letters

# ===== 3. 核心绘图函数（直接使用全局 softmax 分数） =====
def visualize_attention_publication_style(positions, attn, rna_name, prot_name, aa_letters,
                                          show_labels=True, start_pos=419, end_pos=454,
                                          print_scores=True):
    """
    attn: 全局 softmax 注意力权重 (shape: [protein_length, 1])
    直接使用原始分数绘图，不做任何局部重缩放。
    """
    attn_flat = attn.flatten()
    LIMON_COLOR = '#B5FF00'
    DARK_GREEN = '#4A7023'

    mask = (positions >= start_pos) & (positions <= end_pos)
    sub_pos = positions[mask]
    sub_attn = attn_flat[mask]         # 全局分数直接用于绘图
    sub_aa = [aa_letters[i] for i, m in enumerate(mask) if m]

    if len(sub_attn) == 0:
        print(f"⚠️ 区间 {start_pos}-{end_pos} 内无残基，跳过绘图。")
        return


    # 1:1 正方形画布
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.bar(sub_pos, sub_attn, color=LIMON_COLOR, edgecolor=LIMON_COLOR,
           linewidth=0, alpha=1.0, width=0.8, label='Cross Attention Score')

    # 物理比例锁定
    x_range = end_pos - start_pos
    ax.set_xlim(start_pos - 0.5, end_pos + 0.5)
    ax.set_ylim(0, 1)
    ax.set_aspect((x_range + 1) / 1)

    # 坐标轴外观
    ax.set_facecolor('white')
    for s in ['top', 'right', 'left', 'bottom']:
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(1.0)

    ax.tick_params(axis='both', which='major', direction='out', length=6)

    tick_label_size = 14
    axis_label_size = 16

    if show_labels:
        ax.set_xlabel("Residue Position", fontsize=axis_label_size, fontname='Arial', labelpad=12)
        ax.set_ylabel("Attention Weight (Global Softmax)", fontsize=axis_label_size, fontname='Arial', labelpad=12)

        ax.legend(prop={'family': 'Arial', 'size': 12}, frameon=False, loc='upper right')

        # 标注最高点
        top_idx = np.argmax(sub_attn)
        ax.text(sub_pos[top_idx], sub_attn[top_idx], f"#{int(sub_pos[top_idx])}{sub_aa[top_idx]}",
                ha='center', va='bottom', fontsize=12, fontname='Arial', color=DARK_GREEN, fontweight='bold')

        ax.tick_params(axis='both', labelsize=tick_label_size)
    else:
        # 纯净版：保留边框和刻度，但隐藏文字
        ax.set_xlabel(" ", fontsize=axis_label_size, labelpad=12)
        ax.set_ylabel(" ", fontsize=axis_label_size, labelpad=12)
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        leg = ax.legend(prop={'family': 'Arial', 'size': 12}, frameon=False, loc='upper right')
        for text in leg.get_texts(): text.set_alpha(0.0)
        handles = leg.legend_handles if hasattr(leg, 'legend_handles') else leg.legendHandles
        for h in handles: h.set_alpha(0.0)

    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontname('Arial')

    plt.tight_layout()

    # 打印区间 Top‑K（基于全局分数）
    if print_scores:
        top_k = 10
        top_indices = np.argsort(sub_attn)[::-1][:top_k]
        print(f"\n📊 区间 {start_pos}-{end_pos} 全局注意力 Top {top_k} 残基:")
        for rank, idx in enumerate(top_indices, 1):
            pos = sub_pos[idx]
            aa = sub_aa[idx] if idx < len(sub_aa) else '?'
            score = sub_attn[idx]
            print(f"  {rank:2d}. 位置 {int(pos):4d} ({aa}): {score:.6f}")

    plt.show()

# ===== 4. 主执行逻辑 =====
if __name__ == "__main__":
    try:
        f_path = fm.findfont(fm.FontProperties(family='Arial'))
        print(f"\n📢 绘图风格: Boxed Publication\n📢 字体路径: {f_path}\n" + "-" * 50)
    except:
        pass

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_PATH = "./checkpoints/rpi_model_fold1_best.pth"
    RNA_FILE = "../Data/RNA_Graph_fm/P35637.pt"
    PROT_FILE = "../Data/Protein_Graph_EMS/P35637.pt"

    if os.path.exists(RNA_FILE) and os.path.exists(PROT_FILE):
        rna_data = torch.load(RNA_FILE, weights_only=False)
        prot_data = torch.load(PROT_FILE, weights_only=False)
        model = RPIModel_ProtAttention().to(DEVICE)

        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False), strict=False)

        model.eval()
        with torch.no_grad():
            prot_attn = model(Batch.from_data_list([rna_data]).to(DEVICE),
                             Batch.from_data_list([prot_data]).to(DEVICE))

        _, positions, aa_letters = get_residue_info(prot_data)

        # 全局 Top‑K 打印
        attn_flat = prot_attn.flatten()
        top_k_global = 10
        global_top_indices = np.argsort(attn_flat)[::-1][:top_k_global]
        print(f"\n🔝 全局 Top {top_k_global} 注意力残基（整个蛋白质，全局 softmax 权重）:")
        for rank, idx in enumerate(global_top_indices, 1):
            pos = positions[idx] if idx < len(positions) else idx + 1
            aa = aa_letters[idx] if idx < len(aa_letters) else '?'
            score = attn_flat[idx]
            print(f"  {rank:2d}. 位置 {int(pos):4d} ({aa}): {score:.6f}")
        print("-" * 50)

        # 根据蛋白名称选择区间
        prot_id = os.path.basename(PROT_FILE).split('.')[0]
        if prot_id == "P35637":
            start_pos, end_pos = 419, 454
        elif prot_id == "Q07955":
            start_pos, end_pos = 100, 196
        else:
            start_pos = positions.min()
            end_pos = positions.max()
            print(f"⚠️ 未预设的蛋白 {prot_id}，显示全部残基。")

        # 绘图（全局注意力分数）
        visualize_attention_publication_style(
            positions, prot_attn, "RNA", "PROT", aa_letters,
            show_labels=True, start_pos=start_pos, end_pos=end_pos,
            print_scores=True
        )

        visualize_attention_publication_style(
            positions, prot_attn, "RNA", "PROT", aa_letters,
            show_labels=False, start_pos=start_pos, end_pos=end_pos,
            print_scores=False
        )
    else:
        print("❌ 错误：未找到数据文件。")