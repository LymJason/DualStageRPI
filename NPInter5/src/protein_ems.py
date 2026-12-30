import os
import torch
from tqdm import tqdm
from transformers import EsmTokenizer, EsmModel


# 设置路径
input_dir = "../Data/Protein_Graph_NPInter5"
output_dir = "../Data/Protein_Graph_EMS_NPInter5"
os.makedirs(output_dir, exist_ok=True)

# 初始化模型和工具
tokenizer = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
model = EsmModel.from_pretrained("facebook/esm2_t33_650M_UR50D").eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def safe_protein_embed(input_dir, output_dir, window_size=1022):
    """
    使用非重叠滑动窗口提取蛋白质 ESM 嵌入。
    不使用 offset_mapping，兼容 slow tokenizer。
    """
    files = [f for f in os.listdir(input_dir) if f.endswith(".pt")]

    for filename in tqdm(files, desc=f"提取 Protein ESM 嵌入（窗口大小: {window_size}）"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        try:
            # 加载图数据
            data = torch.load(input_path, weights_only=False)
            if not hasattr(data, 'node_types') or 'aa' not in data.node_types:
                continue

            aa_data = data['aa']
            if not hasattr(aa_data, 'sequence'):
                continue

            # 获取氨基酸序列
            sequence = aa_data.sequence.strip().upper()

            # 检查非法字符
            if not all(c in "ACDEFGHIKLMNPQRSTVWY" for c in sequence):
                continue

            L = len(sequence)
            all_embeddings = []

            with torch.no_grad():
                # 分块处理（无重叠）
                for i in range(0, L, window_size):
                    subseq = sequence[i:i + window_size]

                    # 分词并检查 token ID 是否合法
                    inputs = tokenizer(subseq, return_tensors="pt", add_special_tokens=True).to(device)
                    token_ids = inputs["input_ids"].cpu().numpy().flatten()

                    # 检查是否存在非法 token
                    if any(token_id >= tokenizer.vocab_size or token_id < 0 for token_id in token_ids):
                        continue

                    outputs = model(**inputs)
                    embeddings = outputs.last_hidden_state[0][1:-1]  # 去掉 cls 和 eos

                    # 手动对齐 token 到原始位置
                    for j in range(embeddings.size(0)):
                        pos_in_seq = i + j
                        if pos_in_seq < L:
                            all_embeddings.append(embeddings[j])

            # 构造最终 embedding
            final_embeddings = torch.stack(all_embeddings[:L])  # 截断或填充到 L

            # 强制对齐长度
            if final_embeddings.size(0) < L:
                pad_len = L - final_embeddings.size(0)
                pad_tensor = torch.zeros((pad_len, final_embeddings.size(1)), device=device)
                final_embeddings = torch.cat([final_embeddings, pad_tensor], dim=0)


            data['aa'].ems = final_embeddings.float().cpu()

            # 保存新图文件
            torch.save(data, output_path)

        except Exception as e:
            continue

    print("Protein ESM 嵌入已完成！")


if __name__ == "__main__":
    # 启用同步调试模式
    import os
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    # 调用主函数
    safe_protein_embed(input_dir, output_dir, window_size=1022)