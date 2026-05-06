"""Starter RL training entry point using Stable-Baselines3."""

from __future__ import annotations

from stable_baselines3 import PPO

from app.rl.envs import NanoAgentDesignEnv


def main() -> None:
    env = NanoAgentDesignEnv()
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=128)


if __name__ == "__main__":
    main()

