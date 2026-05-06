import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from app.data.datasets import MultiTaskMoleculeDataset, get_dummy_b3db_tdc_data
from app.models.encoders import StateEncoder
from app.models.moe import MoEPredictor
import time

def train():
    # 1. Configuration
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    batch_size = 32
    epochs = 10
    lr = 1e-3
    lb_weight = 0.1 # Load balancing loss weight
    
    # Loss weights for classification vs regression
    # Task 0: Classification (B3DB)
    # Task 1: Regression (TDC Lipo)
    # Task 2: Regression (TDC Sol)
    w_clf = 1.0
    w_reg = 0.5
    
    # 2. Data Preparation
    smiles, labels, proteins = get_dummy_b3db_tdc_data(num_samples=200)
    dataset = MultiTaskMoleculeDataset(smiles, labels, proteins)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # 3. Model Initialization
    encoder = StateEncoder(device=str(device))
    predictor = MoEPredictor(device=str(device))
    
    optimizer = optim.Adam(list(encoder.parameters()) + list(predictor.parameters()), lr=lr)
    
    # Criteria
    criterion_clf = nn.BCEWithLogitsLoss()
    criterion_reg = nn.MSELoss()
    
    # 4. Training Loop
    encoder.train()
    predictor.train()
    
    print(f"Starting training for {epochs} epochs...")
    for epoch in range(epochs):
        epoch_loss = 0
        epoch_clf_loss = 0
        epoch_reg_loss = 0
        epoch_lb_loss = 0
        
        start_time = time.time()
        for batch in loader:
            optimizer.zero_grad()
            
            # Forward pass
            # Note: protein_emb needs to be extracted from the batch object
            # In PyG Batch, attributes are concatenated. We need to reshape protein_emb back
            protein_emb = batch.protein_emb.view(-1, 1280).to(device)
            
            state = encoder(batch, protein_emb)
            preds, lb_loss = predictor(state)
            
            # Targets
            targets = batch.y.view(-1, 3).to(device)
            
            # Task 0: Classification
            loss_clf = criterion_clf(preds[:, 0], targets[:, 0])
            
            # Task 1 & 2: Regression
            loss_reg = criterion_reg(preds[:, 1:], targets[:, 1:])
            
            # Combined Loss
            total_loss = (w_clf * loss_clf) + (w_reg * loss_reg) + (lb_weight * lb_loss)
            
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
            epoch_clf_loss += loss_clf.item()
            epoch_reg_loss += loss_reg.item()
            epoch_lb_loss += lb_loss.item()
            
        avg_loss = epoch_loss / len(loader)
        avg_clf = epoch_clf_loss / len(loader)
        avg_reg = epoch_reg_loss / len(loader)
        
        duration = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} [Clf: {avg_clf:.4f}, Reg: {avg_reg:.4f}] | Time: {duration:.2f}s")

    print("Training complete.")

if __name__ == "__main__":
    train()
