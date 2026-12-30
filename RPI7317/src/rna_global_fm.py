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
        pass  # 如果还没安装 multimolecule，跳过


_patch_multimolecule_tokenizer()

from multimolecule import RnaTokenizer, RnaFmModel

# 设置路径
input_dir = "../Data/RNA_Graph_7317"
output_file = "../Data/RNA_Graph_7317_global_fm/rna_fm_features.pt"
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# 初始化模型和工具
tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnafm")
model = RnaFmModel.from_pretrained("multimolecule/rnafm").eval()

# 🔧 ========== 兼容性补丁：修复缺失方法导致的 AttributeError ==========
if not hasattr(model, "warn_if_padding_and_no_attention_mask"):
    # 注入一个空方法，阻断 transformers 内部调用时的报错
    model.warn_if_padding_and_no_attention_mask = lambda *args, **kwargs: None
# 🔧 ========== 补丁结束 ==========

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def extract_rna_fm_to_file(input_dir, output_file, window_size=1022, agg_method="mean"):
    """
    提取长 RNA 序列的 RNA-FM 全局特征，保存为 {rna_id: feature} 字典
    agg_method: "mean" | "max" | "first"
    """
    files = [f for f in os.listdir(input_dir) if f.endswith(".pt")]
    feature_dict = {}

    for filename in tqdm(files, desc=f"提取 RNA-FM 特征（窗口: {window_size}）"):
        rna_id = os.path.splitext(filename)[0]
        input_path = os.path.join(input_dir, filename)

        try:
            data = torch.load(input_path, weights_only=False)
            if not hasattr(data, 'node_types') or 'nt' not in data.node_types:
                continue

            nt_data = data['nt']
            if not hasattr(nt_data, 'sequence'):
                continue

            sequence = nt_data.sequence.strip().upper()
            if not sequence or not all(c in "ACGU" for c in sequence):
                continue

            L = len(sequence)
            chunk_cls_feats = []

            with torch.no_grad():
                for i in range(0, L, window_size):
                    subseq = sequence[i:i + window_size]
                    inputs = tokenizer(subseq, return_tensors="pt", add_special_tokens=True).to(device)
                    outputs = model(**inputs)

                    # 提取窗口起始符 [CLS] 特征 (索引 0)
                    cls_feat = outputs.last_hidden_state[0][0]
                    chunk_cls_feats.append(cls_feat.cpu())

            if chunk_cls_feats:
                chunk_tensor = torch.stack(chunk_cls_feats)
                if agg_method == "mean":
                    global_feat = chunk_tensor.mean(dim=0)
                elif agg_method == "max":
                    global_feat = chunk_tensor.max(dim=0).values
                elif agg_method == "first":
                    global_feat = chunk_tensor[0]
                else:
                    global_feat = chunk_tensor.mean(dim=0)
            else:
                global_feat = torch.zeros(640)

            feature_dict[rna_id] = global_feat

        except Exception as e:
            print(f"⚠️ 处理 {filename} 失败: {e}")
            continue

    torch.save(feature_dict, output_file)
    print(f"✅ 特征提取完成！已保存至 {output_file}，共 {len(feature_dict)} 条 RNA 特征。")


if __name__ == "__main__":
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    extract_rna_fm_to_file(input_dir, output_file, window_size=1022, agg_method="mean")