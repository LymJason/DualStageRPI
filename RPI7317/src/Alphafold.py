import os
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 设置输出目录
output_dir = "../Data/AlphaFold_PDB"
os.makedirs(output_dir, exist_ok=True)

# 初始化带重试机制的会话
session = requests.Session()
session.trust_env = False  # 禁用环境代理

retries = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retries)
session.mount("http://", adapter)
session.mount("https://", adapter)


def download_pdb(uniprot_id):
    """
    根据 UniProt ID 从 AlphaFold DB 下载 PDB 文件（优先尝试 v4，失败回退到 v6）
    """
    output_file = os.path.join(output_dir, f"{uniprot_id}.pdb")
    if os.path.exists(output_file):
        print(f"✅ {uniprot_id}.pdb 已存在，跳过下载。")
        return True

    for version in ("v4", "v6"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_{version}.pdb"
        try:
            response = session.get(url, timeout=30)
            if response.status_code == 200:
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(response.text)
                print(f"✅ {uniprot_id}.pdb ({version}) 下载成功。")
                return True
        except Exception as e:
            print(f"⚠️ {uniprot_id} ({version}) 下载异常: {e}")

    print(f"❌ {uniprot_id} 下载失败（AlphaFold DB 无对应结构）")
    return False


def main():
    excel_file = "../Data/RPI7317.xlsx"
    if not os.path.exists(excel_file):
        print(f"❌ 输入文件不存在: {excel_file}")
        return

    df = pd.read_excel(excel_file)
    if "Protein names" not in df.columns:
        raise ValueError("输入文件必须包含 'Protein names' 列！")

    uniprot_ids = sorted(df["Protein names"].dropna().astype(str).str.strip().unique().tolist())
    print(f"🔍 共找到 {len(uniprot_ids)} 个 UniProt ID，开始多线程下载...\n")

    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(download_pdb, uniprot_ids))

    success_count = sum(results)
    print(f"\n🎉 下载完成！共处理 {len(uniprot_ids)} 个 ID，成功下载 {success_count} 个 PDB 文件。")
    print(f"📁 所有文件已保存至: {output_dir}")


if __name__ == "__main__":
    main()
