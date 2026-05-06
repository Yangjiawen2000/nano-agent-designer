import torch
import numpy as np
from app.rl.env import LNPDesignEnv
from app.models.encoders import StateEncoder
from app.models.moe import MoEPredictor

def test_lnp_env():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Testing LNPDesignEnv on {device}")
    
    # 1. Initialize dependencies
    encoder = StateEncoder(device=device)
    predictor = MoEPredictor(device=device)
    protein_emb = torch.randn(1, 1280)
    
    fragments = ["CC", "CCO", "c1ccccc1", "N", "O=C=O"]
    
    # 2. Initialize Environment
    env = LNPDesignEnv(
        fragments=fragments,
        encoder=encoder,
        predictor=predictor,
        protein_emb=protein_emb,
        device=device
    )
    
    # 3. Test Reset
    obs, info = env.reset()
    print(f"Initial SMILES: {info['smiles']}")
    assert obs.shape == (512,)
    
    # 4. Test Step (Success)
    # Action 1: Add "CCO"
    obs, reward, terminated, truncated, info = env.step(1)
    print(f"Step 1 (Action CCO) - Reward: {reward:.4f}, Terminated: {terminated}, SMILES: {info['smiles']}")
    assert not terminated
    assert reward != -10.0
    
    # 5. Test Step (Failure Simulation)
    # RDKit will fail to sanitize some combinations if they are chemically impossible.
    # For a simple test, we can try to force a failure by providing an invalid fragment in the list.
    env_fail = LNPDesignEnv(
        fragments=["C(C)(C)(C)(C)(C)"], # Valency violation if attached to something else
        encoder=encoder,
        predictor=predictor,
        protein_emb=protein_emb,
        device=device
    )
    env_fail.reset()
    obs, reward, terminated, truncated, info = env_fail.step(0)
    print(f"Step Fail - Reward: {reward}, Terminated: {terminated}")
    assert terminated
    assert reward == -10.0

    print("RL Environment tests passed!")

if __name__ == "__main__":
    test_lnp_env()
