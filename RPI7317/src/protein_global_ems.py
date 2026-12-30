import os
import torch
from tqdm import tqdm
from transformers import EsmTokenizer, EsmModel

# 设置路径
input_dir = "../Data/Protein_Graph_7317"
output_file = "../Data/Protein_Graph_7317_global_ESM/protein_esm_features.pt"  # 统一输出文件
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# 初始化模型和工具
# ESM-2 650M is a large model, ensure you have enough VRAM
tokenizer = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D").eval()

# # 🔧 兼容性补丁：防止新版 transformers 检查缺失方法导致报错
# if not hasattr(model, "warn_if_padding_and_no_attention_mask"):
#     model.warn_if_padding_and_no_attention_mask = lambda *args, **kwargs: None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"ESM-2 Model loaded on {device}")


def extract_protein_esm_to_file(input_dir, output_file, window_size=1022, agg_method="mean"):
    """
    提取长蛋白质序列的 ESM-2 全局特征，保存为 {prot_id: feature} 字典
    agg_method: "mean" | "max" | "first"
    """
    files = [f for f in os.listdir(input_dir) if f.endswith(".pt")]
    feature_dict = {}

    success_count = 0
    fail_count = 0

    for filename in tqdm(files, desc=f"提取 Protein ESM 特征（窗口: {window_size}）"):
        prot_id = os.path.splitext(filename)[0]  # 以文件名作为唯一标识
        input_path = os.path.join(input_dir, filename)

        try:
            # 加载图数据
            data = torch.load(input_path, weights_only=False, map_location='cpu')
            if not hasattr(data, 'node_types') or 'aa' not in data.node_types:
                continue

            aa_data = data['aa']
            if not hasattr(aa_data, 'sequence'):
                continue

            # 获取氨基酸序列
            sequence = aa_data.sequence.strip().upper()

            # 检查非法字符 (标准20种氨基酸 + U/X/B/Z/J/O 等常见非标准符通常被 tokenizer 映射为 <unk>，这里做宽松处理或严格处理均可)
            # ESM tokenizer 能处理大多数非标准字符，但为了纯净度，建议只保留标准字符或让 tokenizer 自行处理
            if not sequence:
                continue

            L = len(sequence)
            chunk_cls_feats = []

            with torch.no_grad():
                # 连续分块处理长序列
                for i in range(0, L, window_size):
                    subseq = sequence[i:i + window_size]

                    # ESM Tokenizer 默认 add_special_tokens=True 会添加 <cls> 和 <eos>
                    inputs = tokenizer(subseq, return_tensors="pt", add_special_tokens=True).to(device)
                    outputs = model(**inputs)

                    # 提取窗口起始符 [CLS] 特征 (索引 0)
                    # last_hidden_state shape: (1, seq_len+2, hidden_dim)
                    cls_feat = outputs.last_hidden_state[0][0].cpu()
                    chunk_cls_feats.append(cls_feat)

            # 聚合所有 chunk 的 [CLS] 特征
            if chunk_cls_feats:
                chunk_tensor = torch.stack(chunk_cls_feats)  # (num_chunks, hidden_dim)

                if agg_method == "mean":
                    global_feat = chunk_tensor.mean(dim=0)
                elif agg_method == "max":
                    global_feat = chunk_tensor.max(dim=0).values
                elif agg_method == "first":
                    global_feat = chunk_tensor[0]
                else:
                    global_feat = chunk_tensor.mean(dim=0)
            else:
                # ESM-2 650M hidden size is 1280
                global_feat = torch.zeros(1280)

            feature_dict[prot_id] = global_feat
            success_count += 1

        except Exception as e:
            fail_count += 1
            if fail_count <= 5:
                print(f"⚠️ 处理 {filename} 失败: {e}")
            continue

    # 统一保存为单个文件
    torch.save(feature_dict, output_file)
    print(f"\n✅ 特征提取完成！")
    print(f"   成功: {success_count} | 失败/跳过: {fail_count}")
    print(f"   保存路径: {output_file}")


if __name__ == "__main__":
    # 启用同步调试模式
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    # 可选: agg_method="mean" / "max" / "first"
    # ESM-2 650M 的输出维度是 1280
    extract_protein_esm_to_file(input_dir, output_file, window_size=1022, agg_method="mean")