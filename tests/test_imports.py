"""Smoke tests for the project scaffold."""


def test_core_imports() -> None:
    import gymnasium  # noqa: F401
    import rdkit  # noqa: F401
    import stable_baselines3  # noqa: F401
    import torch  # noqa: F401
    import torch_geometric  # noqa: F401
    import wandb  # noqa: F401


def test_env_reset() -> None:
    from app.rl.envs import NanoAgentDesignEnv

    env = NanoAgentDesignEnv()
    observation, info = env.reset()

    assert observation.shape == env.observation_space.shape
    assert info == {}

