import torch
from app.models.moe import MoEPredictor

def test_moe_predictor():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Testing MoEPredictor on device: {device}")
    
    predictor = MoEPredictor(input_dim=512, num_experts=3, device=device)
    
    batch_size = 16
    x = torch.randn(batch_size, 512)
    
    output, lb_loss = predictor(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Load balancing loss: {lb_loss.item():.4f}")
    
    # Assertions
    assert output.shape == (batch_size, 3)
    assert lb_loss.item() >= 0
    assert output.device.type == device
    print("Functional test passed!")

def test_cv_squared_loss():
    predictor = MoEPredictor(input_dim=512, num_experts=3, device="cpu")
    
    # Case 1: Perfectly balanced
    # 3 experts, probs = [1/3, 1/3, 1/3] for all samples
    balanced_probs = torch.full((10, 3), 1/3.0)
    loss_balanced = predictor.cv_squared_loss(balanced_probs)
    print(f"Loss (balanced): {loss_balanced.item():.4f}")
    assert abs(loss_balanced.item()) < 1e-6
    
    # Case 2: Highly unbalanced
    # 3 experts, probs = [1, 0, 0] for all samples
    unbalanced_probs = torch.zeros((10, 3))
    unbalanced_probs[:, 0] = 1.0
    loss_unbalanced = predictor.cv_squared_loss(unbalanced_probs)
    print(f"Loss (unbalanced): {loss_unbalanced.item():.4f}")
    # For 3 experts, max CV^2 = (3 * (1^2 + 0^2 + 0^2)) - 1 = 2
    assert abs(loss_unbalanced.item() - 2.0) < 1e-6
    
    print("CV Squared Loss test passed!")

if __name__ == "__main__":
    test_moe_predictor()
    test_cv_squared_loss()
