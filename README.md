# Nano-Agent Designer: AI-Driven LNP Molecular Design

Nano-Agent Designer is a deep reinforcement learning framework specifically designed for the autonomous design of Lipid Nanoparticles (LNPs). It integrates molecular graph representation learning, protein language models, and multi-objective expert systems to optimize for blood-brain barrier (BBB) penetration, target affinity, and low toxicity.

## 🚀 Key Features

- **Dual-Branch State Encoding**: Fuses molecular topology (3-layer GAT) with target protein features (ESM-2 embeddings).
- **Multi-Objective Mixture of Experts (MoE)**: Specialized expert networks for distinct properties with automated load balancing (CV² Loss).
- **Chemical-Aware RL Environment**: A Gymnasium-based environment that enforces chemical valency and stability via RDKit sanitization.
- **Hardware Optimized**: Full support for Apple Silicon (M1/M2/M3) via PyTorch MPS acceleration.
- **Production Ready**: Integrated with Weights & Biases (WandB) for experiment tracking and Stable-Baselines3 for robust PPO training.

---

## 🏗️ Model Architecture

### 1. State Encoder (`app/models/encoders.py`)
- **Molecular Branch**: Uses 3 layers of Graph Attention Networks (GAT) to process SMILES-derived molecular graphs.
- **Protein Branch**: Projects 1280-dimensional ESM-2 embeddings into a latent space.
- **Fusion**: Concatenates both features into a **512-dimensional joint state vector**.

### 2. MoE Predictor (`app/models/moe.py`)
- **Three Parallel Experts**: Specialized MLPs for **Penetration**, **Affinity**, and **Toxicity**.
- **Gating Mechanism**: A Softmax router determines the influence of each expert based on the current state.
- **Load Balancing**: Implements Squared Coefficient of Variation loss to prevent expert collapse.

### 3. RL Environment (`app/rl/env.py`)
- **Action Space**: Discrete selection from a curated library of chemical fragments.
- **Reward Function**: $R = \alpha \cdot \text{BBB} + \beta \cdot \text{Affinity} - \gamma \cdot \text{Toxicity}$.
- **Safety**: Invalid chemical steps receive a **-10 penalty** and immediate episode termination.

---

## 🛠️ Getting Started

### Prerequisites
- Python 3.10+
- PyTorch 2.2+
- RDKit

### Installation
```bash
# Clone the repository
git clone https://github.com/Yangjiawen2000/nano-agent-designer.git
cd nano-agent-designer

# Install dependencies
pip install -r requirements.txt
```

### Training Pipeline

#### Phase 1: MoE Multi-Task Training
Train the predictor on molecular property datasets (B3DB, TDC).
```bash
export PYTHONPATH=$PYTHONPATH:.
python3 app/train/train_moe.py
```

#### Phase 2: PPO Reinforcement Learning
Train the generative agent to design new molecules.
```bash
python3 app/train/train_ppo.py
```

### Evaluation & Benchmarking
Compare AI-generated molecules against established baselines (e.g., ACS Nano acetylcholine-lipid).
```bash
python3 evaluate_baseline.py
```

---

## 📊 Monitoring
Experiments are logged to **Weights & Biases**. To track your runs:
1. Set your API key: `export WANDB_API_KEY=your_key`
2. Monitor `custom/valid_mol_rate` to ensure the agent is learning chemical rules.
3. Monitor `rollout/ep_rew_mean` for reward convergence.

## 🧪 Testing
Run the suite of unit tests to verify system integrity:
```bash
pytest tests/
```

## 📜 License
MIT License.
