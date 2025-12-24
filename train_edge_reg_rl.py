from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch

from simulation.registry_env import EdgeRegistryEnv
from edge_regrl import EnvironmentConfig, PPOConfig, HierarchicalPPO
from edge_regrl.logging import MetricsLogger


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the EdgeRegRL policy with PPO.")
    parser.add_argument("--dataset", required=True, help="Path to the dataset JSON produced by the datasets module.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of training episodes (environment resets).")
    parser.add_argument("--max-steps", type=int, default=3600, help="Steps per episode.")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/edge_regrl"), help="Directory to store metrics.")
    parser.add_argument("--save-path", type=Path, default=Path("checkpoints/edge_regrl.pt"), help="Where to store trained weights.")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu or cuda).")
    parser.add_argument("--predictor", default="ema", help="Predictor type (ema or none).")
    parser.add_argument("--batch-size", type=int, default=128, help="Rollout buffer size / PPO batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate.")
    parser.add_argument("--epochs", type=int, default=4, help="PPO epochs per update.")
    parser.add_argument("--update-every", type=int, default=128, help="Number of environment steps between PPO updates.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for reproducibility.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    env_config = EnvironmentConfig(
        dataset_path=args.dataset,
        max_steps=args.max_steps,
        seed=args.seed,
        predictor_type=None if args.predictor.lower() == "none" else args.predictor,
    )
    ppo_config = PPOConfig(
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    env = EdgeRegistryEnv(env_config)
    metrics_logger = MetricsLogger(output_dir=args.log_dir)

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
        config=ppo_config,
        device=args.device,
    )

    global_step = 0
    for episode in range(args.episodes):
        obs = env.reset()
        server_count = env.server_count()
        done = False
        episode_reward = 0.0

        while not done and global_step < args.max_steps * args.episodes:
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = agent.act(obs_tensor, server_count)
            step_result = env.step(action)
            agent.finish_step(step_result.reward, float(step_result.terminated))

            log_payload: Dict[str, float] = {"reward": step_result.reward}
            log_payload.update(step_result.info)
            metrics_logger.log(global_step, log_payload)

            episode_reward += step_result.reward
            global_step += 1
            obs = step_result.observation
            server_count = env.server_count()
            done = step_result.terminated or step_result.truncated

            if global_step % args.update_every == 0 or done:
                agent.update()

        print(f"Episode {episode + 1}/{args.episodes} reward: {episode_reward:.2f}")

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(args.save_path))
    print(f"Model checkpoint saved to {args.save_path}")


if __name__ == "__main__":
    main()

