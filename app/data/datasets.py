import torch
from torch_geometric.data import Dataset, Data
from app.data.featurizer import smiles_to_pyg_data, InvalidSMILESError
import pandas as pd
import numpy as np
from typing import List, Tuple

class MultiTaskMoleculeDataset(Dataset):
    """
    Dataset for multi-task molecular property prediction.
    Supports classification (e.g., B3DB) and regression (e.g., TDC Solubility).
    """
    def __init__(self, smiles_list: List[str], labels: np.ndarray, protein_embs: np.ndarray = None):
        super(MultiTaskMoleculeDataset, self).__init__()
        self.smiles_list = smiles_list
        self.labels = torch.tensor(labels, dtype=torch.float)
        
        # If protein embeddings aren't provided, we'll use a dummy one for the demo
        if protein_embs is not None:
            self.protein_embs = torch.tensor(protein_embs, dtype=torch.float)
        else:
            self.protein_embs = torch.zeros((len(smiles_list), 1280))

        # Filter out invalid SMILES
        self.valid_indices = []
        for i, smiles in enumerate(self.smiles_list):
            try:
                # Just a quick check to see if it's featurizable
                _ = smiles_to_pyg_data(smiles)
                self.valid_indices.append(i)
            except InvalidSMILESError:
                continue
                
    def len(self):
        return len(self.valid_indices)

    def get(self, idx):
        real_idx = self.valid_indices[idx]
        smiles = self.smiles_list[real_idx]
        data = smiles_to_pyg_data(smiles)
        data.y = self.labels[real_idx]
        data.protein_emb = self.protein_embs[real_idx]
        return data

def get_dummy_b3db_tdc_data(num_samples=100):
    """
    Creates dummy data mimicking B3DB (Binary Classification) and 
    TDC (Regression Task, e.g., Lipophilicity and Solubility).
    Total 3 tasks: 
    1. B3DB (Classification)
    2. TDC Lipo (Regression)
    3. TDC Sol (Regression)
    """
    # Using some real SMILES from RDKit examples
    base_smiles = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
    smiles_list = [base_smiles[i % len(base_smiles)] for i in range(num_samples)]
    
    # Random labels: 
    # Col 0: B3DB (0 or 1)
    # Col 1: Lipo (float)
    # Col 2: Sol (float)
    labels = np.random.randn(num_samples, 3)
    labels[:, 0] = np.random.randint(0, 2, size=num_samples) 
    
    protein_embs = np.random.randn(num_samples, 1280)
    
    return smiles_list, labels, protein_embs
