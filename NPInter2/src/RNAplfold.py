import os
import torch
from RNA import RNA

# 设置路径
input_file = "../Data/single_rna.fasta"
output_dir = "../Data/single_rna"
os.makedirs(output_dir, exist_ok=True)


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
                    print(len(''.join(seq_acc)))
                name = line[1:]
                seq_acc = []
            else:
                seq_acc.append(line)
        if name is not None:
            entries.append((name, ''.join(seq_acc)))
    print(len(entries))
    return entries


def main():
    entries = parse_fasta(input_file)
    print(f"🔍 共找到 {len(entries)} 个 RNA 条目")

    for id, sequence in entries:
        print(f"🔄 正在处理: {id}")
        try:
            rna = RNA(sequence=sequence, id=id, mode="load_or_build")
            graph = rna.graph

            output_path = os.path.join(output_dir, f"{id}.pt")
            torch.save(graph, output_path)
            print(f"✅ 图已保存至: {output_path}")

        except Exception as e:
            print(f"❌ 处理失败: {id} - {e}")

    print("\n🎉 所有RNA图结构已成功生成并保存！")

if __name__ == "__main__":
    main()