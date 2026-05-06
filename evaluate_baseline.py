import torch
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from app.rl.env import LNPDesignEnv
from app.models.encoders import StateEncoder
from app.models.moe import MoEPredictor
from app.data.featurizer import smiles_to_pyg_data
from torch_geometric.data import Batch
from rdkit import Chem
import os

def get_latest_model_path():
    model_root = "models"
    if not os.path.exists(model_root):
        return None
    runs = os.listdir(model_root)
    if not runs:
        return None
    # For simplicity, pick the first one found or you can sort by time
    latest_run = runs[-1]
    model_dir = os.path.join(model_root, latest_run)
    # The WandbCallback saves models as 'model.zip' usually
    model_path = os.path.join(model_dir, "model.zip")
    if os.path.exists(model_path):
        return model_path
    return None

def evaluate():
    device = "cpu" # StableBaselines3 MlpPolicy recommendation
    
    # 1. Baseline: Acetylcholine modified LNP (Reference example)
    # Based on common ACh-lipid structures in literature (e.g., ACh-DMAP)
    baseline_smiles = "CCCCCCCCCCCCCCCCCC(=O)OCC[N+](C)(C)CC1=CC=C(C=C1)N(C)C"
    
    # 2. Load Models
    print("Loading models...")
    encoder = StateEncoder(device="mps" if torch.backends.mps.is_available() else "cpu")
    predictor = MoEPredictor(device="mps" if torch.backends.mps.is_available() else "cpu")
    
    model_path = get_latest_model_path()
    if model_path:
        print(f"Loading PPO model from {model_path}")
        ppo_model = PPO.load(model_path)
    else:
        print("Warning: No trained model found. Using random policy for demonstration.")
        ppo_model = None

    # 3. Setup Env for Generation
    fragments = ["CC", "CCO", "c1ccccc1", "N", "CN", "C=O", "C#N", "O=C(O)C", "OCC[N+](C)(C)C"]
    protein_emb = torch.randn(1, 1280)
    env = LNPDesignEnv(fragments, encoder, predictor, protein_emb, device=encoder.device)

    # 4. Generate 1000 Molecules
    print("Generating 1000 molecules...")
    generated_molecules = []
    
    for i in range(1000):
        obs, info = env.reset()
        done = False
        total_reward = 0
        while not done:
            if ppo_model:
                action, _ = ppo_model.predict(obs, deterministic=False)
            else:
                action = env.action_space.sample()
            
            obs, reward, term, trunc, info = env.step(action)
            total_reward += reward
            done = term or trunc
        
        generated_molecules.append({
            "smiles": info["smiles"],
            "reward": total_reward
        })
        if (i+1) % 200 == 0:
            print(f"Generated {i+1}/1000...")

    # 5. Filter Top 5
    df_gen = pd.DataFrame(generated_molecules)
    # Remove duplicates and failed ones
    df_gen = df_gen[df_gen["reward"] > -5.0].drop_duplicates(subset=["smiles"])
    top_5 = df_gen.sort_values(by="reward", ascending=False).head(5)

    # 6. Comparative Scoring
    results = []
    
    # Score Baseline
    with torch.no_grad():
        pyg_baseline = smiles_to_pyg_data(baseline_smiles)
        batch_baseline = Batch.from_data_list([pyg_baseline]).to(encoder.device)
        state_baseline = encoder(batch_baseline, protein_emb.to(encoder.device))
        preds_baseline, _ = predictor(state_baseline)
        p, a, t = preds_baseline[0].cpu().numpy()
        results.append({
            "Source": "ACS Nano Baseline",
            "SMILES": baseline_smiles,
            "Penetration": f"{p:.3f}",
            "Affinity": f"{a:.3f}",
            "Toxicity": f"{t:.3f}",
            "Total Reward": f"{p+a-t:.3f}"
        })

    # Score AI Top 5
    for idx, row in top_5.iterrows():
        sm = row["smiles"]
        with torch.no_grad():
            pyg = smiles_to_pyg_data(sm)
            batch = Batch.from_data_list([pyg]).to(encoder.device)
            state = encoder(batch, protein_emb.to(encoder.device))
            preds, _ = predictor(state)
            p, a, t = preds[0].cpu().numpy()
            results.append({
                "Source": f"AI Agent #{idx+1}",
                "SMILES": sm,
                "Penetration": f"{p:.3f}",
                "Affinity": f"{a:.3f}",
                "Toxicity": f"{t:.3f}",
                "Total Reward": f"{p+a-t:.3f}"
            })

    # 7. Output Markdown Table
    df_final = pd.DataFrame(results)
    print("\n### Molecule Performance Comparison")
    print(df_final.to_markdown(index=False))

if __name__ == "__main__":
    evaluate()
