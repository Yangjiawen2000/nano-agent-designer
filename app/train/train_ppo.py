import os
import torch
import wandb
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Image
from wandb.integration.sb3 import WandbCallback

from app.rl.env import LNPDesignEnv
from app.models.encoders import StateEncoder
from app.models.moe import MoEPredictor

class MoleculeMetricsCallback(BaseCallback):
    """
    Custom callback for tracking molecular design metrics.
    - valid_mol_rate: Percentage of steps that didn't result in an invalid molecule.
    """
    def __init__(self, verbose=0):
        super(MoleculeMetricsCallback, self).__init__(verbose)
        self.total_steps = 0
        self.invalid_steps = 0

    def _on_step(self) -> bool:
        # Check if the last step was terminated due to invalidity
        # Stable-Baselines3 stores 'dones' in locals.
        done = self.locals.get("dones")[0]
        reward = self.locals.get("rewards")[0]
        
        self.total_steps += 1
        if done and reward == -10.0:
            self.invalid_steps += 1
            
        if self.total_steps % 100 == 0:
            valid_rate = 1.0 - (self.invalid_steps / self.total_steps)
            self.logger.record("custom/valid_mol_rate", valid_rate)
            
        return True

def train_ppo():
    # 1. Setup Device and Config
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    config = {
        "policy_type": "MlpPolicy",
        "total_timesteps": 10000,
        "env_name": "LNPDesign-v0",
        "learning_rate": 3e-4,
        "batch_size": 64,
        "n_steps": 512,
    }

    # 2. Initialize wandb
    # Note: Using mode="disabled" for local runs without API key, 
    # the user can enable it by setting the API key.
    run = wandb.init(
        project="nano-agent-designer",
        config=config,
        sync_tensorboard=True,
        monitor_gym=True,
        save_code=True,
        mode="disabled" if "WANDB_API_KEY" not in os.environ else "online"
    )

    # 3. Initialize Models and Env
    encoder = StateEncoder(device=device)
    predictor = MoEPredictor(device=device)
    protein_emb = torch.randn(1, 1280)
    fragments = ["CC", "CCO", "c1ccccc1", "N", "CN", "C=O", "C#N"]

    env = LNPDesignEnv(
        fragments=fragments,
        encoder=encoder,
        predictor=predictor,
        protein_emb=protein_emb,
        device=device
    )

    # 4. Initialize PPO
    model = PPO(
        config["policy_type"],
        env,
        verbose=1,
        learning_rate=config["learning_rate"],
        batch_size=config["batch_size"],
        n_steps=config["n_steps"],
        device="cpu"
    )

    # 5. Train
    model.learn(
        total_timesteps=config["total_timesteps"],
        callback=[
            WandbCallback(
                model_save_path=f"models/{run.id}",
                verbose=2,
            ),
            MoleculeMetricsCallback()
        ]
    )

    # 6. Cleanup
    run.finish()
    print("PPO Training Finished.")

if __name__ == "__main__":
    train_ppo()
