import os
import torch
from torch.utils.data import Dataset
import random

class RPIDataset(Dataset):
    def __init__(self, main_graph, rna_dir, protein_dir, samples):
        self.main_graph = main_graph
        self.rna_ids = self.main_graph['rna'].id.tolist()
        self.protein_ids = self.main_graph['protein'].id.tolist()
        self.rna_dir = rna_dir
        self.protein_dir = protein_dir
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rna_idx, protein_idx, label = self.samples[idx]
        rna_id = self.rna_ids[rna_idx]
        prot_id = self.protein_ids[protein_idx]
        rna_path = os.path.join(self.rna_dir, f"{rna_id}.pt")
        if os.path.exists(rna_path):
            rna_secondary = torch.load(rna_path, weights_only=False)
        else:
            raise ValueError(f"Missing graph file for RNA {rna_id}")
        prot_path = os.path.join(self.protein_dir, f"{prot_id}.pt")
        if os.path.exists(prot_path):
            protein_secondary = torch.load(prot_path, weights_only=False)
        else:
            raise ValueError(f"Missing graph file for Protein {prot_id}")
        return {
            'rna_secondary': rna_secondary,
            'prot_secondary': protein_secondary,
            'label': label,
            'rna_idx': rna_idx,
            'prot_idx': protein_idx,
        }

    @classmethod
    def from_pair_lists(cls, main_graph, rna_dir, protein_dir, pos_pairs, neg_pairs):
        samples = []
        samples += [(p[0], p[1], 1) for p in pos_pairs]
        samples += [(n[0], n[1], 0) for n in neg_pairs]
        return cls(main_graph, rna_dir, protein_dir, samples)

def collate_fn(batch):
    import torch
    labels = torch.tensor([item['label'] for item in batch], dtype=torch.float)
    rna_secondary_list = [item['rna_secondary'] for item in batch]
    prot_secondary_list = [item['prot_secondary'] for item in batch]
    return {
        'rna_secondary': rna_secondary_list,
        'prot_secondary': prot_secondary_list,
        'label': labels,
        'rna_idx': torch.tensor([item['rna_idx'] for item in batch]),
        'prot_idx': torch.tensor([item['prot_idx'] for item in batch]),
    }
