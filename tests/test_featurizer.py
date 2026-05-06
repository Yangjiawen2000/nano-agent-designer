import pytest
import torch
from app.data.featurizer import smiles_to_pyg_data, InvalidSMILESError

def test_valid_smiles():
    # Ethanol
    smiles = "CCO"
    data = smiles_to_pyg_data(smiles)
    
    assert data.x.shape[0] == 3  # C, C, O
    assert data.x.shape[1] == 5  # 5 node features
    assert data.edge_index.shape[1] == 4  # 2 bonds * 2 directions
    assert data.edge_attr.shape[1] == 2  # 2 edge features

def test_aromatic_smiles():
    # Benzene
    smiles = "c1ccccc1"
    data = smiles_to_pyg_data(smiles)
    
    assert data.x.shape[0] == 6
    # Check if aromatic feature (index 4) is 1.0 for all atoms
    assert torch.all(data.x[:, 4] == 1.0)

def test_invalid_smiles():
    # Invalid SMILES
    invalid_smiles = "C1CC" # Unclosed ring
    with pytest.raises(InvalidSMILESError):
        smiles_to_pyg_data(invalid_smiles)

def test_another_invalid_smiles():
    # Non-chemical string
    invalid_smiles = "NotAMolecule"
    with pytest.raises(InvalidSMILESError):
        smiles_to_pyg_data(invalid_smiles)
