# # generate_split_indices.py
# import torch
# import numpy as np
# import os
# from sklearn.model_selection import KFold
#
#
# def generate_splits():
#     config = {
#         "graph_path": "../Data/graph.pt",
#         "seed": 42,
#         "n_splits": 5,
#         "save_path": "./split_indices.pt"
#     }
#
#     print(f"Loading graph to generate indices...")
#     main_graph = torch.load(config['graph_path'], weights_only=False)
#     rna_ids = main_graph['rna'].id.tolist()
#     prot_ids = main_graph['protein'].id.tolist()
#     edge_index = main_graph[('rna', 'interacts_with', 'protein')].edge_index
#     pos_pairs = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
#     num_pos = len(pos_pairs)
#
#     # 设置随机种子
#     np.random.seed(config["seed"])
#     torch.manual_seed(config["seed"])
#
#     # 生成负样本池
#     pos_set = set(pos_pairs)
#     neg_pool = [(r, p) for r in range(len(rna_ids)) for p in range(len(prot_ids)) if (r, p) not in pos_set]
#
#     # 随机打乱并取与正样本相同数量的负样本
#     np.random.shuffle(neg_pool)
#     neg_pairs = neg_pool[:num_pos]  # 取10406个负样本
#
#     print(f"负样本池大小: {len(neg_pool)}")
#     print(f"使用负样本数量: {len(neg_pairs)}")
#
#     # 五折划分正样本
#     kf = KFold(n_splits=config["n_splits"], shuffle=True, random_state=config["seed"])
#
#     split_data = {
#         'rna_ids': rna_ids,
#         'prot_ids': prot_ids,
#         'pos_pairs': pos_pairs,
#         'neg_pairs': neg_pairs,
#         'folds': {}
#     }
#
#     # 为每一折划分正负样本
#     for fold, (train_idx, val_idx) in enumerate(kf.split(pos_pairs)):
#         fold_num = fold + 1
#
#         # 正样本划分
#         train_pos = [pos_pairs[i] for i in train_idx]
#         val_pos = [pos_pairs[i] for i in val_idx]
#
#         # 负样本划分（按顺序切片，与trainbase.py完全一致）
#         train_neg = neg_pairs[:len(train_pos)]
#         val_neg = neg_pairs[len(train_pos):len(train_pos) + len(val_pos)]
#
#         # 存储这一折的完整信息
#         split_data['folds'][fold_num] = {
#             # 正样本信息
#             'train_pos_indices': train_idx.tolist(),
#             'val_pos_indices': val_idx.tolist(),
#             'train_pos': train_pos,  # 直接存储正样本对
#             'val_pos': val_pos,
#
#             # 负样本信息
#             'train_neg_indices': list(range(len(train_pos))),  # 0 到 len(train_pos)-1
#             'val_neg_indices': list(range(len(train_pos), len(train_pos) + len(val_pos))),
#             'train_neg': train_neg,  # 直接存储负样本对
#             'val_neg': val_neg,
#
#             # 统计信息
#             'train_pos_count': len(train_pos),
#             'val_pos_count': len(val_pos),
#             'train_neg_count': len(train_neg),
#             'val_neg_count': len(val_neg),
#             'total_samples': len(train_pos) + len(val_pos) + len(train_neg) + len(val_neg)
#         }
#
#         print(f"\nFold {fold_num}:")
#         print(f"  训练集: {len(train_pos)}正 + {len(train_neg)}负 = {len(train_pos) + len(train_neg)}样本")
#         print(f"  验证集: {len(val_pos)}正 + {len(val_neg)}负 = {len(val_pos) + len(val_neg)}样本")
#         print(f"  训练负样本索引范围: 0-{len(train_pos) - 1}")
#         print(f"  验证负样本索引范围: {len(train_pos)}-{len(train_pos) + len(val_pos) - 1}")
#
#     # 保存所有信息
#     torch.save(split_data, config["save_path"])
#     print(f"\n✅ 索引已生成: {config['save_path']}")
#     print(f"正样本总数: {len(pos_pairs)}")
#     print(f"负样本总数: {len(neg_pairs)}")
#     print(f"总样本数: {len(pos_pairs) + len(neg_pairs)}")
#
#
# if __name__ == "__main__":
#     generate_splits()
# generate_split_indices.py
import torch
import numpy as np
import os
from sklearn.model_selection import KFold


def generate_splits():
    config = {
        "graph_path": "../Data/graph.pt",
        "seed": 42,
        "n_splits": 5,
        "save_path": "./split_indices.pt"
    }

    print(f"Loading graph to generate indices...")
    main_graph = torch.load(config['graph_path'], weights_only=False)
    rna_ids = main_graph['rna'].id.tolist()
    prot_ids = main_graph['protein'].id.tolist()
    edge_index = main_graph[('rna', 'interacts_with', 'protein')].edge_index
    pos_pairs = list(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    num_pos = len(pos_pairs)

    # 设置随机种子
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    # 生成负样本池
    pos_set = set(pos_pairs)
    neg_pool = [(r, p) for r in range(len(rna_ids)) for p in range(len(prot_ids)) if (r, p) not in pos_set]

    # 随机打乱并取与正样本相同数量的负样本
    np.random.shuffle(neg_pool)
    neg_pairs = neg_pool[:num_pos]  # 取10406个负样本

    print(f"负样本池大小: {len(neg_pool)}")
    print(f"使用负样本数量: {len(neg_pairs)}")

    # 打印负样本统计信息
    print("\n负样本统计:")
    print(f"  负样本数据类型: {type(neg_pairs)}")
    print(f"  第一个负样本: {neg_pairs[0]} (RNA索引={neg_pairs[0][0]}, 蛋白质索引={neg_pairs[0][1]})")

    # 打印前10个负样本
    print("\n前10个负样本:")
    for i in range(min(10, len(neg_pairs))):
        print(f"  {i + 1}: {neg_pairs[i]}")

    # 五折划分正样本
    kf = KFold(n_splits=config["n_splits"], shuffle=True, random_state=config["seed"])

    split_data = {
        'rna_ids': rna_ids,
        'prot_ids': prot_ids,
        'pos_pairs': pos_pairs,
        'neg_pairs': neg_pairs,
        'folds': {}
    }

    # 为每一折划分正负样本
    for fold, (train_idx, val_idx) in enumerate(kf.split(pos_pairs)):
        fold_num = fold + 1

        # 正样本划分
        train_pos = [pos_pairs[i] for i in train_idx]
        val_pos = [pos_pairs[i] for i in val_idx]

        # 负样本划分（按顺序切片，与trainbase.py完全一致）
        train_neg = neg_pairs[:len(train_pos)]
        val_neg = neg_pairs[len(train_pos):len(train_pos) + len(val_pos)]

        # 存储这一折的完整信息
        split_data['folds'][fold_num] = {
            # 正样本信息
            'train_pos_indices': train_idx.tolist(),
            'val_pos_indices': val_idx.tolist(),
            'train_pos': train_pos,  # 直接存储正样本对
            'val_pos': val_pos,

            # 负样本信息
            'train_neg_indices': list(range(len(train_pos))),  # 0 到 len(train_pos)-1
            'val_neg_indices': list(range(len(train_pos), len(train_pos) + len(val_pos))),
            'train_neg': train_neg,  # 直接存储负样本对
            'val_neg': val_neg,

            # 统计信息
            'train_pos_count': len(train_pos),
            'val_pos_count': len(val_pos),
            'train_neg_count': len(train_neg),
            'val_neg_count': len(val_neg),
            'total_samples': len(train_pos) + len(val_pos) + len(train_neg) + len(val_neg)
        }

        print(f"\nFold {fold_num}:")
        print(f"  训练集: {len(train_pos)}正 + {len(train_neg)}负 = {len(train_pos) + len(train_neg)}样本")
        print(f"  验证集: {len(val_pos)}正 + {len(val_neg)}负 = {len(val_pos) + len(val_neg)}样本")

        # 打印该折的负样本信息
        print(f"  训练负样本 (前3个): {train_neg[:3]}")
        print(f"  验证负样本 (前3个): {val_neg[:3]}")
        print(f"  训练负样本索引范围: 0-{len(train_pos) - 1}")
        print(f"  验证负样本索引范围: {len(train_pos)}-{len(train_pos) + len(val_pos) - 1}")

    # 保存所有信息
    torch.save(split_data, config["save_path"])
    print(f"\n✅ 索引已生成: {config['save_path']}")
    print(f"正样本总数: {len(pos_pairs)}")
    print(f"负样本总数: {len(neg_pairs)}")
    print(f"总样本数: {len(pos_pairs) + len(neg_pairs)}")


if __name__ == "__main__":
    generate_splits()