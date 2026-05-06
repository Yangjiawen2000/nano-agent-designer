# Nano-Agent Designer: AI 驱动的 LNP 纳米药物分子自主设计框架

Nano-Agent Designer 是一个基于深度强化学习（DRL）的分子设计框架，专门用于自主设计 **脂质纳米颗粒（LNP）**。该项目集成了分子图表示学习、蛋白质语言模型以及多目标专家系统（MoE），旨在优化分子的 **血脑屏障（BBB）穿透性**、**靶点亲和力** 以及 **低毒性**。

## 🚀 核心特性

- **双分支状态编码 (Dual-Branch Encoding)**：融合了分子拓扑结构（3 层 GAT 网络）与靶点蛋白特征（ESM-2 预训练模型嵌入）。
- **多目标专家系统 (MoE)**：针对穿透性、亲和力、毒性设有独立专家网络，并通过门控机制动态加权。
- **化学感知强化学习环境**：基于 Gymnasium 构建，利用 RDKit 在步进过程中强制执行化学价键规则与稳定性检查（Sanitize）。
- **硬件加速优化**：针对 Apple Silicon (M1/M2/M3) 芯片，通过 PyTorch MPS 提供完整的 GPU 加速支持。
- **工业级监控**：集成 Weights & Biases (WandB) 进行实验追踪，并使用 Stable-Baselines3 进行鲁棒的 PPO 训练。

---

## 🏗️ 模型架构

### 1. 状态编码器 (`app/models/encoders.py`)
- **分子分支**：采用 3 层图注意力网络（GAT），处理由 SMILES 转换的分子图数据。
- **蛋白分支**：将 1280 维的 ESM-2 特征映射至低维潜在空间。
- **融合层**：拼接双分支特征，输出 **512 维联合状态向量**，为强化学习提供决策依据。

### 2. MoE 预测器 (`app/models/moe.py`)
- **并行专家**：包含三个独立的专家 MLP，分别对应 **穿透性 (Penetration)**、**亲和力 (Affinity)** 和 **毒性 (Toxicity)**。
- **门控路由**：Softmax 路由根据当前状态决定各专家的权重。
- **负载均衡**：实现变异系数平方损失（CV² Loss），防止出现“赢者通吃”效应，确保专家系统均衡训练。

### 3. 强化学习环境 (`app/rl/env.py`)
- **动作空间**：预定义的化学片段库（Fragments），Agent 通过拼接片段构建分子。
- **奖励公式**：$R = \alpha \cdot \text{BBB} + \beta \cdot \text{Affinity} - \gamma \cdot \text{Toxicity}$。
- **安全拦截**：任何产生非法化学结构的动作都将受到 **-10 的强惩罚** 并立即终止当前回合。

---

## 🛠️ 快速开始

### 环境要求
- Python 3.10+
- PyTorch 2.2+ (支持 MPS 加速)
- RDKit
- Stable-Baselines3

### 安装步骤
```bash
# 克隆仓库
git clone https://github.com/Yangjiawen2000/nano-agent-designer.git
cd nano-agent-designer

# 安装依赖
pip install -r requirements.txt
```

### 训练流程

#### 阶段 1：MoE 多任务预训练
训练预测器识别分子属性（支持 B3DB 分类与 TDC 回归任务）。
```bash
export PYTHONPATH=$PYTHONPATH:.
python3 app/train/train_moe.py
```

#### 阶段 2：PPO 强化学习微调
训练生成式 Agent 学习最优的片段拼接策略。
```bash
python3 app/train/train_ppo.py
```

### 基准评估
将 AI 生成的分子与 ACS Nano 论文中的乙酰胆碱修饰脂质（ACh-lipid）进行性能对标。
```bash
python3 evaluate_baseline.py
```

---

## 📊 实验监控
项目支持 **Weights & Biases** 监控。
- **核心指标**：
    - `custom/valid_mol_rate`：监控合法分子生成率（应收敛至 80% 以上）。
    - `rollout/ep_rew_mean`：监控平均回合奖励的增长曲线。
- **启用方法**：设置环境变量 `export WANDB_API_KEY=your_key` 即可开启在线监控。

## 🧪 单元测试
本项目包含完善的测试套件，可验证特征提取、模型推理及环境逻辑：
```bash
pytest tests/
```

## 📜 项目结构
- `app/data/`: SMILES 特征化与多任务数据集。
- `app/models/`: GNN 编码器与 MoE 预测架构。
- `app/rl/`: 强化学习环境与动态奖励计算。
- `app/train/`: 针对不同阶段的训练脚本。
- `tests/`: 硬件加速与模型功能验证。

## 📄 开源协议
本项目采用 MIT 协议。
