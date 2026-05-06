import torch
from torch_geometric.data import Data, Batch
from app.models.encoders import StateEncoder
from app.data.featurizer import smiles_to_pyg_data

def test_state_encoder():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 1. Setup encoder
    encoder = StateEncoder(
        node_in_dim=5, 
        edge_in_dim=2, 
        protein_in_dim=1280, 
        hidden_dim=128, 
        out_dim=512,
        device=device
    )
    
    # 2. Prepare dummy data
    # Molecular data (using featurizer from previous task)
    mol_data = smiles_to_pyg_data("CCO")
    # Wrap in a batch for the forward pass
    batch_mol = Batch.from_data_list([mol_data, mol_data]) 
    
    # Protein embedding (batch_size=2, dim=1280)
    protein_emb = torch.randn(2, 1280)
    
    # 3. Forward pass
    output = encoder(batch_mol, protein_emb)
    
    # 4. Assertions
    print(f"Output shape: {output.shape}")
    assert output.shape == (2, 512)
    assert output.device.type == device
    print("Test passed!")

if __name__ == "__main__":
    test_state_encoder()
