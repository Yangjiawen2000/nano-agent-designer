import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

class InvalidSMILESError(Exception):
    """Custom exception for invalid SMILES strings."""
    pass

def get_atom_features(atom):
    """
    Extract node features for an atom.
    Features: Atom type (atomic number), degree, formal charge, is_in_ring, is_aromatic.
    """
    return [
        atom.GetAtomicNum(),
        atom.GetTotalDegree(),
        atom.GetFormalCharge(),
        1.0 if atom.IsInRing() else 0.0,
        1.0 if atom.GetIsAromatic() else 0.0
    ]

def get_bond_features(bond):
    """
    Extract edge features for a bond.
    Features: Bond type (as float), is_conjugated.
    """
    bt = bond.GetBondType()
    bond_type_mapping = {
        Chem.rdchem.BondType.SINGLE: 1.0,
        Chem.rdchem.BondType.DOUBLE: 2.0,
        Chem.rdchem.BondType.TRIPLE: 3.0,
        Chem.rdchem.BondType.AROMATIC: 1.5,
    }
    bond_type = bond_type_mapping.get(bt, 0.0)
    
    return [
        bond_type,
        1.0 if bond.GetIsConjugated() else 0.0
    ]

def smiles_to_pyg_data(smiles: str) -> Data:
    """
    Converts a SMILES string to a PyTorch Geometric Data object.
    
    Args:
        smiles: The SMILES string of the molecule.
        
    Returns:
        A torch_geometric.data.Data object with x (node features) and edge_index, 
        edge_attr (bond features).
        
    Raises:
        InvalidSMILESError: If RDKit cannot parse the SMILES string.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise InvalidSMILESError(f"RDKit failed to parse SMILES: {smiles}")
        
        # Node features
        node_features = []
        for atom in mol.GetAtoms():
            node_features.append(get_atom_features(atom))
        x = torch.tensor(node_features, dtype=torch.float)
        
        # Edge indices and edge features
        edge_indices = []
        edge_attrs = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            
            # Undirected graph: add both directions
            edge_indices.append([i, j])
            edge_indices.append([j, i])
            
            bond_feat = get_bond_features(bond)
            edge_attrs.append(bond_feat)
            edge_attrs.append(bond_feat)
            
        if len(edge_indices) > 0:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            # Handle molecules with no bonds (e.g., noble gases)
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float)
            
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        
    except Exception as e:
        if isinstance(e, InvalidSMILESError):
            raise e
        raise InvalidSMILESError(f"An error occurred while processing SMILES '{smiles}': {str(e)}")
