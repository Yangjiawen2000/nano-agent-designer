import torch
import numpy as np
from app.rl.env import LNPDesignEnv
from app.models.encoders import StateEncoder
from app.models.moe import MoEPredictor

def run_acceptance():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Final Acceptance Test on {device}...")
    
    # Setup
    encoder = StateEncoder(device=device)
    predictor = MoEPredictor(device=device)
    protein_emb = torch.randn(1, 1280)
    
    # 1. Test step(0) persistence
    fragments = ["CC", "CCO"]
    env = LNPDesignEnv(fragments, encoder, predictor, protein_emb, device=device)
    env.reset()
    
    print("Testing env.step(0)...")
    try:
        obs, reward, term, trunc, info = env.step(0)
        print(f"Success! Reward: {reward:.4f}, Terminated: {term}")
        assert not term, "Action 0 should be valid for initial state C + CC"
    except Exception as e:
        print(f"FAILED: env.step(0) crashed with error: {e}")
        return

    # 2. Test illegal action interception
    # 'c1ccc1' (benzene fragment) added to 'C' is valid, 
    # but we can try something that violates valency or is intentionally broken.
    # Fragment 'C(C)(C)(C)(C)(C)' is a classic valency violator.
    env_illegal = LNPDesignEnv(["C(C)(C)(C)(C)(C)"], encoder, predictor, protein_emb, device=device)
    env_illegal.reset()
    
    print("\nTesting illegal action interception...")
    obs, reward, term, trunc, info = env_illegal.step(0)
    
    print(f"Illegal Action Reward: {reward}")
    print(f"Illegal Action Terminated: {term}")
    
    assert reward == -10.0, f"Expected -10.0 reward, got {reward}"
    assert term == True, "Expected terminated=True for illegal action"
    
    print("\nAcceptance Checklist Verified!")

if __name__ == "__main__":
    run_acceptance()
