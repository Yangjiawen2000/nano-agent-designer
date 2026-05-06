import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

class StateEncoder(nn.Module):
    """
    Dual-branch encoder that compresses molecular graphs and protein embeddings 
    into a joint state vector.
    """
    def __init__(
        self, 
        node_in_dim: int = 5, 
        edge_in_dim: int = 2,
        protein_in_dim: int = 1280, # Default for ESM-2 (t33_640M)
        hidden_dim: int = 128,
        out_dim: int = 512,
        device: str = None
    ):
        super(StateEncoder, self).__init__()
        
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        # Branch 1: Molecular Graph Encoder (3-layer GAT)
        self.gat1 = GATConv(node_in_dim, hidden_dim, edge_dim=edge_in_dim)
        self.gat2 = GATConv(hidden_dim, hidden_dim, edge_dim=edge_in_dim)
        self.gat3 = GATConv(hidden_dim, hidden_dim, edge_dim=edge_in_dim)
        
        # Branch 2: Protein Embedding Projection
        self.protein_proj = nn.Linear(protein_in_dim, 256)
        
        # Fusion Layer
        # hidden_dim (from GNN) + 256 (from Protein) -> out_dim (512)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + 256, out_dim),
            nn.ReLU()
        )
        
        self.to(self.device)

    def forward(self, molecule_data, protein_emb):
        """
        Args:
            molecule_data: PyG Data or Batch object
            protein_emb: Pre-extracted ESM-2 features [batch_size, protein_in_dim]
        """
        x, edge_index, edge_attr, batch = (
            molecule_data.x.to(self.device),
            molecule_data.edge_index.to(self.device),
            molecule_data.edge_attr.to(self.device),
            molecule_data.batch
        )
        
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        else:
            batch = batch.to(self.device)
            
        protein_emb = protein_emb.to(self.device)

        # 1. Molecular Graph Branch
        h = F.relu(self.gat1(x, edge_index, edge_attr))
        h = F.relu(self.gat2(h, edge_index, edge_attr))
        h = self.gat3(h, edge_index, edge_attr)
        
        # Global pooling (e.g., mean) to get a single vector per molecule
        h_mol = global_mean_pool(h, batch) # [batch_size, hidden_dim]
        
        # 2. Protein Branch
        h_prot = F.relu(self.protein_proj(protein_emb)) # [batch_size, 256]
        
        # 3. Fusion
        combined = torch.cat([h_mol, h_prot], dim=-1)
        state_vector = self.fusion(combined)
        
        return state_vector
