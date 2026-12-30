# DualStageRPI

**基于交互注意力与子图聚合的 RNA–蛋白质互作预测方法研究**
(*Research on RNA-Protein Interaction Prediction Based on Cross-Attention and Subgraph Aggregation*)

本仓库为本科毕业论文 **DualStageRPI** 的完整代码与实验复现仓库，严格对应论文各章节实验：
- **阶段一（分子内结构建模与跨分子交互）**：利用 RNAplfold 与 AlphaFold2 构建 RNA/蛋白质分子内图，结合 RNA-FM 与 ESM-2 提取残基级表征，通过 HB-GCN / Post-LN Residual GCN 编码器与交互注意力模块（Cross-Attention Block）学习分子级表征及互作置信度。
- **阶段二（全局互作网络邻居子图聚合增强）**：基于训练集正样本构建全局 RNA–蛋白质互作网络，按折严格防泄露提取目标分子的邻居子图特征并聚合增强，输入分类预测头输出最终互作概率。

---

## 目录结构

```text
DualStageRPI/
├── NPInter2/                        # NPInter2.0 基准数据集（10,406 样本，五折交叉验证）
│   ├── Data/
│   │   ├── NPInter2.csv             # 互作对原始数据
│   │   ├── lncRNA_sequence.fasta    # RNA 序列
│   │   ├── protein_sequence.fasta   # 蛋白质序列
│   │   ├── graph.pt                 # 全局互作异构图
│   │   ├── AlphaFold_PDB/           # 449 个蛋白质 AlphaFold 三维结构
│   │   ├── Protein_Graph/           # 蛋白质 Cα 接触图（阈值 8 Å）
│   │   ├── RNA_Graphs/              # 4,636 个 RNA 分子内图（共价键 + RNAplfold 配对概率）
│   │   ├── RNA_Graph_global_fm/     # RNA-FM 全局特征（用于 w/o S1 消融实验）
│   │   ├── Protein_Graph_global_ESM/# ESM-2 全局特征（用于 w/o S1 消融实验）
│   │   ├── single_rna.fasta         # 案例分析（6G99 / 2M8D）短 RNA 序列
│   │   ├── single_rna/              # 案例分析 RNA 构图
│   │   └── single_rna_fm/           # 案例分析 RNA-FM 嵌入特征
│   └── src/
│       ├── Alphafold.py             # 下载 AlphaFold PDB 结构
│       ├── Contact_map_NPInter2.py  # 构建蛋白质接触图
│       ├── RNA.py / RNAplfold.py    # 基于 RNAplfold 构建 RNA 分子内图
│       ├── Graph.py                 # 构建全局互作图 graph.pt
│       ├── rna_fm.py / protein_ems.py             # 提取残基级 RNA-FM / ESM-2 特征
│       ├── rna_global_fm.py / protein_global_ems.py # 提取全局语言模型特征（消融 w/o S1）
│       ├── generate_split_indices.py / split_indices.pt # 固定五折划分索引
│       ├── dataset.py               # 数据集加载
│       ├── modelbase.py / trainbase.py / checkpoints/          # 阶段一完整模型与五折权重
│       ├── extract_teacher_all.py / teacher_cache_strict/      # 阶段一表征与置信度缓存
│       ├── model_no_attention.py / trainbase_no_attention.py / extract_no_attention.py # 消融实验 DualStageRPI_{w/o Attn}
│       ├── preprocess_student_features_{nonb,weighted,gaosi,guiyihua,zhijie,llm}.py # 阶段二聚合预处理
│       ├── student_processed_*/ & student_checkpoints_*/       # 各策略处理特征与五折权重（weighted 特征可用脚本秒级重建）
│       ├── modelstudent.py / trainstudent.py                   # 阶段二分类预测头与训练脚本
│       ├── visual_attention_protein.py  # 论文 4.4.1 / 图 4-4：6G99 & 2M8D 结合位点注意力可视化
│       ├── umap_visualization.py        # 论文 4.4.2 / 图 4-5：特征空间 UMAP 可视化
│       └── case_study_foxo3.py          # 论文 4.4.3：疾病相关蛋白 FOXO3 (O00425) 案例分析
│
├── RPI7317/                         # RPI7317 基准数据集（7,299 样本，五折交叉验证）
│   ├── Data/                        # RPI7317.xlsx、FASTA、PDB、分子内图与全局 LLM 特征
│   └── src/                         # 同 NPInter2 的阶段一、阶段二、消融与五种聚合策略代码与权重
│
├── NPInter5/                        # 论文 4.3 节：NPInter5.0 未见分子独立泛化测试集（2,298 样本）
│   ├── Data/                        # NPInter5_cleaned.xlsx、FASTA 与蛋白 UniProt ID 列表
│   └── src/                         # Alphafold / 构图 / 特征提取与 test_NPInter5.py 独立测试脚本
│
├── scripts/                         # 论文实验图表绘制脚本
│   ├── plot_aggregation_strategies.py # 论文图 4-2：不同聚合策略五折性能对比
│   └── plot_npinter5_comparison.py    # 论文图 4-3：NPInter5.0 AUROC/AUPRC 对比
├── requirements.txt
└── README.md
```

---

## 环境配置

建议使用 Python 3.9+ 和 CUDA GPU 环境：

```bash
pip install -r requirements.txt
```

如需从原始 FASTA 重新构建 RNA 分子内图，还需安装 **ViennaRNA**（提供 `RNAplfold` 命令行工具）：

```bash
conda install -c bioconda viennarna
```

---

## 大体积特征与缓存说明

受 GitHub 仓库体积与单次推送限制，以下可通过仓库脚本直接重建的大体积目录未上传至 Git，并在 `.gitignore` 中忽略：
1. **残基级预训练嵌入图**（总计 >35 GB）：`RNA_Graph_fm`、`Protein_Graph_EMS`、`RNA_Graph_7317_fm`、`Protein_Graph_7317_EMS`、`RNA_Graph_fm_NPInter5`、`Protein_Graph_EMS_NPInter5`（在对应 `src/` 下运行 `rna_fm.py` 和 `protein_ems.py` 生成）；
2. **NPInter5 构图中间文件**（约 493 MB）：`AlphaFold_PDB_NPInter5`、`Protein_Graph_NPInter5`、`RNA_Graph_NPInter5`（在 `NPInter5/src/` 下依次运行 `Alphafold.py`、`contact_map.py`、`rna_rnaplfold.py` 生成）；
3. **部分可快速重建的缓存/消融权重**：`student_processed_weighted/`（运行 `preprocess_student_features_weighted.py` 数秒生成）、`checkpoints_no_attention/` 与 `teacher_cache_no_attention/`（运行 `trainbase_no_attention.py`、`extract_no_attention.py` 生成）。

仓库已自带阶段一完整模型权重（`checkpoints/`）、阶段一特征缓存（`teacher_cache_strict/`）、全局 LLM 特征以及 6 套阶段二五折权重（`student_checkpoints_*`），可开箱复现主要结果、UMAP 可视化（图 4-5）和 FOXO3 案例分析（4.4.3 节）。

---

## 复现步骤

以下以 `NPInter2` 为例（`RPI7317` 流程完全一致，进入 `RPI7317/src` 运行对应脚本即可）：

### 1. 数据构图与预训练特征提取（可选，基础图文件已提供）
```bash
cd NPInter2/src
python Alphafold.py              # 下载 AlphaFold PDB
python Contact_map_NPInter2.py   # 构建蛋白质接触图 (8 Å)
python RNAplfold.py              # 构建 RNA 分子内图
python Graph.py                  # 构建全局互作图 graph.pt
python rna_fm.py                 # 生成 RNA_Graph_fm/（残基级 640 维特征）
python protein_ems.py            # 生成 Protein_Graph_EMS/（残基级 1280 维特征）
python generate_split_indices.py # 生成固定五折划分 split_indices.pt
```

### 2. 阶段一训练与特征缓存
```bash
# 完整阶段一模型（HB-GCN + Residual GCN + Cross-Attention）
python trainbase.py
python extract_teacher_all.py

# 消融实验 DualStageRPI_{w/o Attn}（去除交互注意力，采用全局平均池化）
python trainbase_no_attention.py
python extract_no_attention.py
```

### 3. 阶段二邻居子图聚合与分类器训练（论文表 4-4、表 4-5）
```bash
# 选择对应的邻居聚合预处理脚本：
# nonb（无邻居聚合） | weighted（置信度加权平均） | gaosi（高斯核加权）
# guiyihua（置信度归一化加权，RPI7317 最优） | zhijie（直接平均，NPInter2.0 最优）
# llm（仅语言模型编码 + 二阶段，消融实验 w/o S1）
python preprocess_student_features_zhijie.py
python trainstudent.py --strategy zhijie
```

在 `RPI7317/src` 下的最优策略为 `guiyihua`：
```bash
cd RPI7317/src
python preprocess_student_features_guiyihua.py
python trainstudent.py --strategy guiyihua
```

### 4. 未见分子泛化测试（论文 4.3 节 / 图 4-3）
```bash
cd NPInter5/src
python rna_fm.py
python protein_ems.py
python test_NPInter5.py
```

### 5. 案例分析与论文图表复现（论文 4.2.4、4.3、4.4 节）
```bash
# 图 4-4：交互注意力结合位点可视化（6G99: P35637，2M8D: Q07955，需先生成 Protein_Graph_EMS）
cd NPInter2/src
python visual_attention_protein.py --protein P35637
python visual_attention_protein.py --protein Q07955

# 图 4-5：特征空间 UMAP 可视化
python umap_visualization.py

# 4.4.3 节：FOXO3 (O00425) 疾病相关蛋白案例分析
python case_study_foxo3.py --protein O00425 --strategy zhijie

# 图 4-2 & 图 4-3：聚合策略对比图与 NPInter5 对比图
cd ../../scripts
python plot_aggregation_strategies.py
python plot_npinter5_comparison.py
```

---

## 主要实验结果（五折交叉验证）

| 数据集 | 最优聚合策略 | ACC | SN | SP | PRE | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RPI7317** | 置信度归一化加权 (`guiyihua`) | 92.7% | 93.9% | 91.5% | 91.7% | 0.854 |
| **NPInter2.0** | 直接平均 (`zhijie`) | 97.6% | 98.7% | 96.4% | 96.5% | 0.952 |
