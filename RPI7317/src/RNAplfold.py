import os
import torch
from RNA import RNA

# 设置路径
input_file = "../Data/lncRNA_sequence_7317.fasta"
output_dir = "../Data/RNA_Graph_7317"
os.makedirs(output_dir, exist_ok=True)


def parse_fasta(fasta_file):
    """
    解析 FASTA 文件，返回 [(id, sequence)] 列表（支持多行序列拼接）
    """
    entries = []
    with open(fasta_file, "r", encoding="utf-8") as f:
        name = None
        seq_acc = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    entries.append((name, "".join(seq_acc)))
                name = line[1:].strip()
                seq_acc = []
            else:
                seq_acc.append(line)
        if name is not None:
            entries.append((name, "".join(seq_acc)))
    return entries


def main():
    entries = parse_fasta(input_file)
    print(f"🔍 共找到 {len(entries)} 个 RNA 条目")

    for rna_id, sequence in entries:
        print(f"🔄 正在处理: {rna_id}")
        try:
            rna = RNA(sequence=sequence, id=rna_id, mode="load_or_build")
            output_path = os.path.join(output_dir, f"{rna_id}.pt")
            torch.save(rna.graph, output_path)
            print(f"✅ 图已保存至: {output_path}")
        except Exception as e:
            print(f"❌ 处理失败: {rna_id} - {e}")

    print("\n🎉 所有 RPI7317 RNA 分子内图已成功生成并保存！")


if __name__ == "__main__":
    main()
