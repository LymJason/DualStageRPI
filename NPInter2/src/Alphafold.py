import os
import requests
from concurrent.futures import ThreadPoolExecutor
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 设置输出目录
output_dir = "../Data/AlphaFold_PDB"
os.makedirs(output_dir, exist_ok=True)

# UniProt ID 映射字典
UNIPROT_ID_MAP = {
    "Q96RK9": "Q53GS9",#565，565，uniprot输入Q96RK9自动映射为Q53GS9
    "Q8MXS2": "P90978",#471，492，不作为数据集中的样本
    "Q9W0Y8": "A0A0B4KGE9",#2821,934，不作为数据集中的样本，新增AF-Q9W0Y8-3-F1-v6 2407
    "C8TKH6": "K4XJ92",#302，302序列一致，近期发现alphafold已删除
    "B1WB49": "A6H8Y1",#2621，2624，不作为数据集中的样本
    "C8UF15": "P0A9F6",#305，305
    "Q86X94": "Q92804",#592，592，uniprot输入Q86X94自动映射为Q92804
    "Q15410": "Q8WVK2",#155，155，uniprot输入Q15410自动映射为Q8WVK2
    "Q9N3S3": "Q9N3S4",#339，749，不作为数据集中的样本，近期发现alphafold有339
    "C8TVH5": "P0A9I3",#190，190
    "P11531": "A0A2J8WJ21"#3678，1225，不作为数据集中的样本
}

# 初始化带重试机制的会话
session = requests.Session()
session.trust_env = False  # 禁用环境代理

# 设置重试策略
retries = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
adapter = HTTPAdapter(max_retries=retries)
session.mount('http://', adapter)
session.mount('https://', adapter)

def download_pdb(uniprot_id):
    """
    根据 UniProt ID 下载 PDB 文件，支持映射替换
    """
    original_id = uniprot_id  # 保留原始 ID 用于文件名

    # 检查是否需要映射替换
    if uniprot_id in UNIPROT_ID_MAP:
        uniprot_id = UNIPROT_ID_MAP[uniprot_id]
        print(f"🔁 映射替换: {original_id} → {uniprot_id}")

    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v4.pdb"
    output_file = os.path.join(output_dir, f"{original_id}.pdb")  # 使用原始 ID 作为文件名

    if os.path.exists(output_file):
        print(f"✅ {original_id}.pdb 已存在，跳过下载。")
        return True

    try:
        response = session.get(url, timeout=30)
        if response.status_code == 200:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(response.text)
            print(f"✅ {original_id}.pdb 下载成功。")
            return True
        else:
            print(f"❌ {original_id} 下载失败，HTTP 状态码: {response.status_code}")
            return False
    except Exception as e:
        print(f"⚠️ {original_id} 下载异常: {e}")
        return False

def main():
    input_file = "../Data/all_ids.txt"  # 每行一个 UniProt ID

    if os.path.exists(input_file):
        with open(input_file, 'r', encoding='utf-8') as f:
            uniprot_ids = [line.strip() for line in f if line.strip()]
    else:
        import pandas as pd
        csv_file = "../Data/NPInter2.csv"
        if not os.path.exists(csv_file):
            print(f"❌ 输入文件不存在: {input_file} 或 {csv_file}")
            return
        df = pd.read_csv(csv_file, sep='\t')
        prot_df = df[df['Target Node Attribute'] == 'protein']
        uniprot_ids = sorted(prot_df['target_node'].dropna().astype(str).unique().tolist())

    print(f"🔍 共找到 {len(uniprot_ids)} 个 UniProt ID，开始多线程下载...\n")

    # 多线程下载
    with ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(download_pdb, uniprot_ids))

    success_count = sum(results)
    print(f"\n🎉 下载完成！共处理 {len(uniprot_ids)} 个 ID，成功下载 {success_count} 个 PDB 文件。")
    print(f"📁 所有文件已保存至: {output_dir}")

if __name__ == "__main__":
    main()