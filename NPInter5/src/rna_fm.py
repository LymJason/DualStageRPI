import os
import torch
from tqdm import tqdm

def _patch_multimolecule_tokenizer():
    """绕过 unk_token_id 递归调用的猴子补丁"""
    try:
        from multimolecule import RnaTokenizer
        # 缓存原始方法
        _orig_convert = RnaTokenizer._convert_token_to_id

        def _safe_convert(self, token):
            # 1. 直接查表（最快路径）
            if token in self._token_to_id:
                return self._token_to_id[token]
            # 2. 如果是 unk_token，返回缓存值（阻断递归关键）
            if token == self.unk_token:
                if not hasattr(self, '_cached_unk_id'):
                    self._cached_unk_id = self._token_to_id.get(self.unk_token, 0)
                return self._cached_unk_id
            # 3. 其他未知 token
            return self._token_to_id.get(self.unk_token, 0)

        # 应用补丁
        RnaTokenizer._convert_token_to_id = _safe_convert
    except ImportError:
        print("警告: multimolecule 模块未安装，跳过 tokenizer 补丁。")
        pass


_patch_multimolecule_tokenizer()

try:
    from multimolecule import RnaTokenizer, RnaFmModel
except ImportError as e:
    raise ImportError(f"无法导入 multimolecule 模块，请检查安装: {e}")

# 设置路径
input_dir = "../Data/RNA_Graph_NPInter5"
output_dir = "../Data/RNA_Graph_fm_NPInter5"
os.makedirs(output_dir, exist_ok=True)

# 初始化模型和工具
try:
    tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnafm")
    model = RnaFmModel.from_pretrained("multimolecule/rnafm").eval()
except Exception as e:
    raise RuntimeError(f"初始化模型失败: {e}")

if not hasattr(model, "warn_if_padding_and_no_attention_mask"):
    # 注入一个空方法，阻断 transformers 内部调用时的报错
    model.warn_if_padding_and_no_attention_mask = lambda *args, **kwargs: None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"模型已加载到设备: {device}")


def safe_rna_fm_embed(input_dir, output_dir, window_size=1022):
    """
    使用非重叠滑动窗口提取 RNA-FM 嵌入。
    不使用 offset_mapping，兼容 slow tokenizer。
    """
    files = [f for f in os.listdir(input_dir) if f.endswith(".pt")]
    print(f"找到的 .pt 文件数量: {len(files)}")

    for filename in tqdm(files, desc=f"提取 RNA-FM 嵌入（窗口大小: {window_size}）"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        try:
            #print(f"\n正在处理文件: {filename}")
            # 加载图数据
            try:
                data = torch.load(input_path, weights_only=False)
                #print(f"成功加载文件: {filename}")
            except Exception as e:
                print(f"加载文件 {filename} 失败: {e}")
                continue

            # 检查数据结构
            if not hasattr(data, 'node_types') or 'nt' not in data.node_types:
                print(f"跳过文件 {filename}: 缺少 node_types 或 nt")
                continue

            nt_data = data['nt']
            if not hasattr(nt_data, 'sequence'):
                print(f"跳过文件 {filename}: 缺少 sequence 字段")
                continue

            sequence = nt_data.sequence.strip().upper()
            #print(f"读取序列: {sequence[:50]}... (长度: {len(sequence)})")

            # 检查非法字符
            if not all(c in "ACGU" for c in sequence):
                print(f"跳过文件 {filename}: 序列包含非法字符")
                continue

            L = len(sequence)
            all_embeddings = []

            with torch.no_grad():
                # 分块处理（无重叠）
                for i in range(0, L, window_size):
                    subseq = sequence[i:i + window_size]
                    #print(f"处理子序列: {subseq[:20]}... (起始位置: {i})")

                    # 分词并检查 token ID 是否合法
                    try:
                        inputs = tokenizer(subseq, return_tensors="pt", add_special_tokens=True).to(device)
                        token_ids = inputs["input_ids"].cpu().numpy().flatten()
                        #print(f"分词结果: {token_ids[:20]}... (长度: {len(token_ids)})")
                    except Exception as e:
                        print(f"分词失败: {e}")
                        continue

                    # 检查是否存在非法 token
                    if any(token_id >= tokenizer.vocab_size or token_id < 0 for token_id in token_ids):
                        print(f"跳过子序列: 存在非法 token ID")
                        continue

                    # 模型推理
                    try:
                        outputs = model(**inputs)
                        embeddings = outputs.last_hidden_state[0][1:-1]  # 去掉 cls 和 eos
                        #print(f"生成嵌入向量: {embeddings.shape}")
                    except Exception as e:
                        print(f"模型推理失败: {e}")
                        continue

                    # 手动对齐 token 到原始位置
                    for j in range(embeddings.size(0)):
                        pos_in_seq = i + j
                        if pos_in_seq < L:
                            all_embeddings.append(embeddings[j])

            # 构造最终 embedding
            final_embeddings = torch.stack(all_embeddings[:L])  # 截断或填充到 L
           # print(f"构造最终嵌入向量: {final_embeddings.shape}")

            # 强制对齐长度
            if final_embeddings.size(0) < L:
                pad_len = L - final_embeddings.size(0)
                pad_tensor = torch.zeros((pad_len, final_embeddings.size(1)), device=device)
                final_embeddings = torch.cat([final_embeddings, pad_tensor], dim=0)
                #print(f"填充后嵌入向量: {final_embeddings.shape}")

            # 替换 .x 特征
            data['nt'].x = final_embeddings.float().cpu()
            #print(f"更新节点特征完成")

            # 保存新图文件
            try:
                torch.save(data, output_path)
                #print(f"成功保存文件: {output_path}")
            except Exception as e:
                print(f"保存文件失败: {e}")

        except Exception as e:
            print(f"处理文件 {filename} 时发生错误: {e}")
            continue

    print("RNA-FM 嵌入已完成！")


if __name__ == "__main__":
    # 启用同步调试模式
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    # 调用主函数
    try:
        safe_rna_fm_embed(input_dir, output_dir, window_size=1022)
    except Exception as e:
        print(f"主程序运行失败: {e}")