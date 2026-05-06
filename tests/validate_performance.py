import torch
import time
from torch_geometric.data import Data, Batch
from app.models.encoders import StateEncoder

def validate_performance():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Validation Device: {device}")
    
    # 1. Initialize Encoder
    encoder = StateEncoder(
        node_in_dim=5,
        edge_in_dim=2,
        protein_in_dim=1280,
        hidden_dim=128,
        out_dim=512,
        device=device
    )
    
    # 2. Generate Random Batch Data
    batch_size = 32
    data_list = []
    for _ in range(batch_size):
        num_nodes = torch.randint(10, 50, (1,)).item()
        num_edges = torch.randint(20, 100, (1,)).item()
        
        x = torch.randn(num_nodes, 5)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        edge_attr = torch.randn(num_edges, 2)
        
        data_list.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr))
    
    batch_mol = Batch.from_data_list(data_list)
    protein_emb = torch.randn(batch_size, 1280)
    
    # 3. Warm-up
    for _ in range(5):
        _ = encoder(batch_mol, protein_emb)
        
    # 4. Performance measurement
    start_time = time.time()
    iterations = 50
    for _ in range(iterations):
        output = encoder(batch_mol, protein_emb)
    end_time = time.time()
    
    avg_time = (end_time - start_time) / iterations
    
    print(f"Average Forward Pass Time (Batch Size {batch_size}): {avg_time:.4f} seconds")
    print(f"Final Output Shape: {output.shape}")
    
    # Final Checks
    assert output.shape == (batch_size, 512)
    assert output.device.type == device
    print("Acceptance criteria met.")

if __name__ == "__main__":
    validate_performance()
