import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    """
    A single expert MLP that predicts 3 molecular properties.
    """
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256, output_dim: int = 3):
        super(Expert, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class MoEPredictor(nn.Module):
    """
    Mixture of Experts Predictor with a gating mechanism and load balancing.
    """
    def __init__(
        self, 
        input_dim: int = 512, 
        num_experts: int = 3, 
        expert_hidden_dim: int = 256,
        device: str = None
    ):
        super(MoEPredictor, self).__init__()
        
        if device is None:
            self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.num_experts = num_experts
        
        # 3 parallel Experts
        self.experts = nn.ModuleList([
            Expert(input_dim, expert_hidden_dim, output_dim=3) 
            for _ in range(num_experts)
        ])
        
        # Router (Gating Network)
        self.router = nn.Linear(input_dim, num_experts)
        
        self.to(self.device)

    def cv_squared_loss(self, gate_probs):
        """
        Computes the squared coefficient of variation for load balancing.
        gate_probs: [batch_size, num_experts] - the output of the router after softmax.
        """
        # f_i is the fraction of the total probability mass assigned to expert i
        # Mean across the batch for each expert
        f = torch.mean(gate_probs, dim=0) 
        
        # CV^2 = Var(f) / Mean(f)^2
        # Since sum(f) = 1, Mean(f) = 1 / num_experts
        num_experts = f.size(0)
        cv_squared = (num_experts * torch.sum(f**2)) - 1
        return cv_squared

    def forward(self, x):
        """
        Args:
            x: [batch_size, 512] state vector
        Returns:
            final_output: [batch_size, 3] weighted prediction (penetration, affinity, toxicity)
            lb_loss: Load balancing loss scalar
        """
        x = x.to(self.device)
        
        # 1. Get routing weights
        router_logits = self.router(x)
        gate_probs = F.softmax(router_logits, dim=-1) # [batch_size, num_experts]
        
        # 2. Get expert outputs
        # expert_outputs: [num_experts, batch_size, 3]
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=0)
        
        # 3. Weighted combination
        # gate_probs is [batch_size, num_experts] -> reshape to [num_experts, batch_size, 1]
        weights = gate_probs.t().unsqueeze(-1)
        
        # weighted_sum: [batch_size, 3]
        final_output = torch.sum(weights * expert_outputs, dim=0)
        
        # 4. Load balancing loss
        lb_loss = self.cv_squared_loss(gate_probs)
        
        return final_output, lb_loss
