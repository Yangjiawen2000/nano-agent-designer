import gymnasium as gym
from gymnasium import spaces
import torch
import numpy as np
from rdkit import Chem
from rdkit import RDLogger
from app.data.featurizer import smiles_to_pyg_data
from torch_geometric.data import Batch

# Suppress RDKit console warnings for failed sanitization
RDLogger.DisableLog('rdApp.*')

class LNPDesignEnv(gym.Env):
    """
    Reinforcement Learning Environment for LNP (Lipid Nanoparticle) Design.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self, 
        fragments: list, 
        encoder: torch.nn.Module, 
        predictor: torch.nn.Module, 
        protein_emb: torch.Tensor,
        device: str = "mps"
    ):
        super(LNPDesignEnv, self).__init__()
        
        self.fragments = fragments
        self.encoder = encoder
        self.predictor = predictor
        self.protein_emb = protein_emb.to(device)
        self.device = device
        
        # Action space: Select one of the N fragments
        self.action_space = spaces.Discrete(len(fragments))
        
        # Observation space: 512-dimensional state vector from encoder
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(512,), dtype=np.float32
        )
        
        self.current_mol = None
        self.current_smiles = ""
        self.steps = 0
        self.max_steps = 20
        
        # Set models to eval mode
        self.encoder.eval()
        self.predictor.eval()

    def _get_obs(self):
        """Helper to get the 512-dim state from current molecule."""
        with torch.no_grad():
            pyg_data = smiles_to_pyg_data(self.current_smiles)
            batch = Batch.from_data_list([pyg_data]).to(self.device)
            state = self.encoder(batch, self.protein_emb)
            return state.cpu().numpy().flatten().astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Start with a simple carbon atom as seed
        self.current_smiles = "C"
        self.current_mol = Chem.MolFromSmiles(self.current_smiles)
        self.steps = 0
        
        observation = self._get_obs()
        info = {"smiles": self.current_smiles}
        
        return observation, info

    def step(self, action):
        self.steps += 1
        fragment_smiles = self.fragments[action]
        
        try:
            # 1. Attempt to combine fragment
            frag_mol = Chem.MolFromSmiles(fragment_smiles)
            if frag_mol is None:
                raise ValueError("Invalid fragment")
            
            combined_mol = Chem.CombineMols(self.current_mol, frag_mol)
            
            # 2. Sanitize to check chemical validity
            Chem.SanitizeMol(combined_mol)
            
            # Update state
            self.current_mol = combined_mol
            self.current_smiles = Chem.MolToSmiles(self.current_mol)
            
            # 3. Use MoE for reward calculation
            observation = self._get_obs()
            with torch.no_grad():
                state_tensor = torch.from_numpy(observation).unsqueeze(0).to(self.device)
                outputs, _ = self.predictor(state_tensor)
                p, a, t = outputs[0]
                reward = float(p + a - t)
            
            terminated = False
            truncated = self.steps >= self.max_steps
            
        except Exception as e:
            # Failure: -10 penalty and terminate
            reward = -10.0
            terminated = True
            truncated = False
            observation = np.zeros((512,), dtype=np.float32)
            
        info = {"smiles": self.current_smiles}
        
        return observation, reward, terminated, truncated, info
