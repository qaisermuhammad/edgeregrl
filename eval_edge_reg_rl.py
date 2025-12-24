from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch

from edge_regrl import EnvironmentConfig, HierarchicalPPO, PPOConfig
from simulation.registry_env import EdgeRegistryEnv

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained EdgeRegRL checkpoint.")
    parser.add_argument("--dataset", required=True, help="Dataset JSON used for evaluation.")
    parser.add_argument("--checkpoint", required=True, help="Path to the trained policy checkpoint.")
    parser.add_argument("--episodes", type=int, default=1, help="Number of evaluation episodes.")
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--predictor", default="ema")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    env_config = EnvironmentConfig(
        dataset_path=args.dataset,
        max_steps=args.max_steps,
        seed=args.seed,
        predictor_type=None if args.predictor.lower() == "none" else args.predictor,
    )
    env = EdgeRegistryEnv(env_config)

    obs = env.reset()
    server_count = env.server_count()
    action_config = {
        "budget_bins": env_config.registry_budget_max,
        "replication_bins": 4,
        "toggles_per_step": env_config.max_toggles_per_step,
    }
    agent = HierarchicalPPO(
        observation_dim=len(obs),
        action_config=action_config,
        config=PPOConfig(batch_size=1),
        device=args.device,
    )
    agent.load(args.checkpoint)

    aggregated_metrics: Dict[str, float] = {}
    total_reward = 0.0

    for episode in range(args.episodes):
        obs = env.reset()
        server_count = env.server_count()
        done = False
        step_count = 0

        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = agent.act(obs_tensor, server_count, deterministic=True, record_transition=False)
            result = env.step(action)
            total_reward += result.reward
            step_count += 1

            for key, value in result.info.items():
                aggregated_metrics[key] = aggregated_metrics.get(key, 0.0) + value

            obs = result.observation
            server_count = env.server_count()
            done = result.terminated or result.truncated or step_count >= args.max_steps

    steps = max(1, args.episodes * args.max_steps)
    print("==== EdgeRegRL Evaluation ====")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Average reward: {total_reward / steps:.4f}")
    for key, value in aggregated_metrics.items():
        print(f"{key}: {value / steps:.4f}")


if __name__ == "__main__":
    main()

