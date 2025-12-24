#!/usr/bin/env python3
"""
Comprehensive Experiment Automation Script for EdgeRegRL

This script provides a complete framework for running and managing experiments
including baselines, EdgeRegRL variants, and ablation studies with parallel
execution support, result aggregation, and detailed logging.

Author: EdgeRegRL Team
Date: 2025-12-24
"""

import os
import sys
import json
import csv
import argparse
import logging
import subprocess
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from multiprocessing import Pool, cpu_count
from collections import defaultdict
import traceback

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    name: str
    script: str
    args: List[str]
    category: str
    description: str
    timeout: int = 3600  # 1 hour default timeout
    retries: int = 2


@dataclass
class ExperimentResult:
    """Result of a single experiment run."""
    name: str
    category: str
    status: str  # 'success', 'failed', 'timeout'
    duration: float
    output_file: Optional[str]
    error_message: Optional[str]
    metrics: Dict[str, Any]
    timestamp: str


class ExperimentRunner:
    """Main class for managing and executing experiments."""
    
    def __init__(self, 
                 results_dir: str = "results/comprehensive",
                 log_dir: str = "logs/experiments",
                 num_workers: Optional[int] = None,
                 verbose: bool = False):
        """
        Initialize the experiment runner.
        
        Args:
            results_dir: Directory to store experiment results
            log_dir: Directory to store logs
            num_workers: Number of parallel workers (default: CPU count - 1)
            verbose: Enable verbose logging
        """
        self.results_dir = Path(results_dir)
        self.log_dir = Path(log_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.num_workers = num_workers or max(1, cpu_count() - 1)
        self.verbose = verbose
        
        # Setup logging
        self.setup_logging()
        
        # Experiment configurations
        self.experiments: List[ExperimentConfig] = []
        self.results: List[ExperimentResult] = []
        
        self.logger.info(f"ExperimentRunner initialized with {self.num_workers} workers")
    
    def setup_logging(self):
        """Configure logging for the experiment runner."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.log_dir / f"experiment_run_{timestamp}.log"
        
        # Create logger
        self.logger = logging.getLogger("ExperimentRunner")
        self.logger.setLevel(logging.DEBUG if self.verbose else logging.INFO)
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        
        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info(f"Logging initialized. Log file: {log_file}")
    
    def add_baseline_experiments(self):
        """Add baseline algorithm experiments."""
        baselines = [
            ("central", "Centralized Training"),
            ("community", "Community-based FL"),
            ("p2p", "Peer-to-Peer FL"),
            ("dynamic", "Dynamic Aggregation"),
            ("resource_aware_dynamic", "Resource-Aware Dynamic")
        ]
        
        for baseline_name, description in baselines:
            self.experiments.append(ExperimentConfig(
                name=f"baseline_{baseline_name}",
                script="src/baselines/train_baseline.py",
                args=[
                    "--baseline", baseline_name,
                    "--episodes", "1000",
                    "--results-dir", str(self.results_dir / "baselines")
                ],
                category="baseline",
                description=description,
                timeout=3600
            ))
        
        self.logger.info(f"Added {len(baselines)} baseline experiments")
    
    def add_edgeregrl_experiments(self):
        """Add EdgeRegRL experiments with different configurations."""
        configs = [
            ("default", "EdgeRegRL Default Configuration", []),
            ("high_capacity", "High Network Capacity", [
                "--network-capacity", "100"
            ]),
            ("low_capacity", "Low Network Capacity", [
                "--network-capacity", "20"
            ]),
            ("many_devices", "Large-Scale (100 devices)", [
                "--num-devices", "100"
            ]),
            ("few_devices", "Small-Scale (20 devices)", [
                "--num-devices", "20"
            ]),
            ("high_heterogeneity", "High Data Heterogeneity", [
                "--data-heterogeneity", "0.9"
            ]),
            ("low_heterogeneity", "Low Data Heterogeneity", [
                "--data-heterogeneity", "0.1"
            ])
        ]
        
        for config_name, description, extra_args in configs:
            args = [
                "--episodes", "1000",
                "--results-dir", str(self.results_dir / "edgeregrl")
            ] + extra_args
            
            self.experiments.append(ExperimentConfig(
                name=f"edgeregrl_{config_name}",
                script="src/train.py",
                args=args,
                category="edgeregrl",
                description=description,
                timeout=4800  # 80 minutes
            ))
        
        self.logger.info(f"Added {len(configs)} EdgeRegRL experiments")
    
    def add_ablation_experiments(self):
        """Add ablation study experiments."""
        
        # State representation ablations
        state_ablations = [
            ("no_network", "Without Network Features", ["--disable-network-features"]),
            ("no_device", "Without Device Features", ["--disable-device-features"]),
            ("no_historical", "Without Historical Features", ["--disable-historical-features"]),
            ("minimal", "Minimal State", ["--minimal-state"])
        ]
        
        for ablation_name, description, extra_args in state_ablations:
            self.experiments.append(ExperimentConfig(
                name=f"ablation_state_{ablation_name}",
                script="src/train.py",
                args=[
                    "--episodes", "500",
                    "--results-dir", str(self.results_dir / "ablation" / "state")
                ] + extra_args,
                category="ablation_state",
                description=description,
                timeout=3000
            ))
        
        # Reward function ablations
        reward_ablations = [
            ("no_accuracy", "Without Accuracy Reward", ["--disable-accuracy-reward"]),
            ("no_efficiency", "Without Efficiency Reward", ["--disable-efficiency-reward"]),
            ("no_fairness", "Without Fairness Reward", ["--disable-fairness-reward"]),
            ("accuracy_only", "Accuracy Only", ["--reward-weights", "1.0,0.0,0.0"])
        ]
        
        for ablation_name, description, extra_args in reward_ablations:
            self.experiments.append(ExperimentConfig(
                name=f"ablation_reward_{ablation_name}",
                script="src/train.py",
                args=[
                    "--episodes", "500",
                    "--results-dir", str(self.results_dir / "ablation" / "reward")
                ] + extra_args,
                category="ablation_reward",
                description=description,
                timeout=3000
            ))
        
        # Predictor ablations
        predictor_ablations = [
            ("no_predictor", "Without Quality Predictor", ["--disable-predictor"]),
            ("simple_predictor", "Simple Linear Predictor", ["--predictor-type", "linear"]),
            ("lstm_predictor", "LSTM Predictor", ["--predictor-type", "lstm"]),
            ("transformer_predictor", "Transformer Predictor", ["--predictor-type", "transformer"])
        ]
        
        for ablation_name, description, extra_args in predictor_ablations:
            self.experiments.append(ExperimentConfig(
                name=f"ablation_predictor_{ablation_name}",
                script="src/train.py",
                args=[
                    "--episodes", "500",
                    "--results-dir", str(self.results_dir / "ablation" / "predictor")
                ] + extra_args,
                category="ablation_predictor",
                description=description,
                timeout=3000
            ))
        
        total_ablations = len(state_ablations) + len(reward_ablations) + len(predictor_ablations)
        self.logger.info(f"Added {total_ablations} ablation experiments")
    
    def add_quick_experiments(self):
        """Add quick test experiments with reduced episodes."""
        quick_experiments = [
            ("baseline_central", "src/baselines/train_baseline.py", 
             ["--baseline", "central", "--episodes", "100"]),
            ("baseline_p2p", "src/baselines/train_baseline.py", 
             ["--baseline", "p2p", "--episodes", "100"]),
            ("edgeregrl_quick", "src/train.py", 
             ["--episodes", "100"])
        ]
        
        for name, script, args in quick_experiments:
            args_with_dir = args + ["--results-dir", str(self.results_dir / "quick")]
            self.experiments.append(ExperimentConfig(
                name=f"quick_{name}",
                script=script,
                args=args_with_dir,
                category="quick",
                description=f"Quick test: {name}",
                timeout=600  # 10 minutes
            ))
        
        self.logger.info(f"Added {len(quick_experiments)} quick test experiments")
    
    def run_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run a single experiment.
        
        Args:
            config: Experiment configuration
            
        Returns:
            ExperimentResult object
        """
        start_time = time.time()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.logger.info(f"Starting experiment: {config.name}")
        self.logger.debug(f"Script: {config.script}, Args: {config.args}")
        
        # Prepare command
        script_path = PROJECT_ROOT / config.script
        cmd = [sys.executable, str(script_path)] + config.args
        
        # Prepare output file
        output_dir = self.results_dir / config.category
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{config.name}_{timestamp}.json"
        
        attempt = 0
        last_error = None
        
        while attempt <= config.retries:
            try:
                # Run the experiment
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=config.timeout,
                    cwd=PROJECT_ROOT
                )
                
                duration = time.time() - start_time
                
                if result.returncode == 0:
                    self.logger.info(f"Experiment {config.name} completed successfully in {duration:.2f}s")
                    
                    # Parse metrics from output
                    metrics = self.parse_metrics(result.stdout)
                    
                    return ExperimentResult(
                        name=config.name,
                        category=config.category,
                        status="success",
                        duration=duration,
                        output_file=str(output_file),
                        error_message=None,
                        metrics=metrics,
                        timestamp=timestamp
                    )
                else:
                    last_error = f"Exit code {result.returncode}: {result.stderr}"
                    self.logger.warning(
                        f"Experiment {config.name} failed (attempt {attempt + 1}/{config.retries + 1}): {last_error}"
                    )
                    
            except subprocess.TimeoutExpired:
                last_error = f"Timeout after {config.timeout}s"
                self.logger.warning(
                    f"Experiment {config.name} timed out (attempt {attempt + 1}/{config.retries + 1})"
                )
                
            except Exception as e:
                last_error = f"Exception: {str(e)}\n{traceback.format_exc()}"
                self.logger.error(
                    f"Experiment {config.name} raised exception (attempt {attempt + 1}/{config.retries + 1}): {e}"
                )
            
            attempt += 1
            if attempt <= config.retries:
                wait_time = 5 * attempt  # Exponential backoff
                self.logger.info(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
        
        # All attempts failed
        duration = time.time() - start_time
        self.logger.error(f"Experiment {config.name} failed after {config.retries + 1} attempts")
        
        return ExperimentResult(
            name=config.name,
            category=config.category,
            status="failed",
            duration=duration,
            output_file=None,
            error_message=last_error,
            metrics={},
            timestamp=timestamp
        )
    
    def parse_metrics(self, output: str) -> Dict[str, Any]:
        """
        Parse metrics from experiment output.
        
        Args:
            output: Stdout from experiment
            
        Returns:
            Dictionary of parsed metrics
        """
        metrics = {}
        
        try:
            # Look for JSON output in the logs
            for line in output.split('\n'):
                if 'final_metrics' in line.lower() or 'results' in line.lower():
                    try:
                        # Try to extract JSON
                        json_start = line.find('{')
                        if json_start != -1:
                            json_str = line[json_start:]
                            metrics = json.loads(json_str)
                            break
                    except json.JSONDecodeError:
                        continue
            
            # If no JSON found, try to parse key metrics from text
            if not metrics:
                lines = output.split('\n')
                for line in lines:
                    if 'accuracy' in line.lower():
                        parts = line.split(':')
                        if len(parts) == 2:
                            try:
                                metrics['accuracy'] = float(parts[1].strip().rstrip('%'))
                            except ValueError:
                                pass
                    elif 'loss' in line.lower():
                        parts = line.split(':')
                        if len(parts) == 2:
                            try:
                                metrics['loss'] = float(parts[1].strip())
                            except ValueError:
                                pass
                    elif 'reward' in line.lower():
                        parts = line.split(':')
                        if len(parts) == 2:
                            try:
                                metrics['reward'] = float(parts[1].strip())
                            except ValueError:
                                pass
        
        except Exception as e:
            self.logger.warning(f"Error parsing metrics: {e}")
        
        return metrics
    
    def run_experiments_parallel(self, experiments: Optional[List[ExperimentConfig]] = None):
        """
        Run experiments in parallel using multiprocessing.
        
        Args:
            experiments: List of experiments to run (default: all)
        """
        experiments = experiments or self.experiments
        
        if not experiments:
            self.logger.warning("No experiments to run")
            return
        
        self.logger.info(f"Running {len(experiments)} experiments with {self.num_workers} workers")
        
        start_time = time.time()
        
        with Pool(processes=self.num_workers) as pool:
            results = pool.map(self.run_experiment, experiments)
        
        self.results.extend(results)
        
        total_duration = time.time() - start_time
        self.logger.info(f"All experiments completed in {total_duration:.2f}s")
        
        # Print summary
        self.print_summary()
    
    def run_experiments_sequential(self, experiments: Optional[List[ExperimentConfig]] = None):
        """
        Run experiments sequentially (for debugging).
        
        Args:
            experiments: List of experiments to run (default: all)
        """
        experiments = experiments or self.experiments
        
        if not experiments:
            self.logger.warning("No experiments to run")
            return
        
        self.logger.info(f"Running {len(experiments)} experiments sequentially")
        
        start_time = time.time()
        
        for config in experiments:
            result = self.run_experiment(config)
            self.results.append(result)
        
        total_duration = time.time() - start_time
        self.logger.info(f"All experiments completed in {total_duration:.2f}s")
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print summary of experiment results."""
        if not self.results:
            self.logger.info("No results to summarize")
            return
        
        # Count by status
        status_counts = defaultdict(int)
        category_counts = defaultdict(int)
        
        for result in self.results:
            status_counts[result.status] += 1
            category_counts[result.category] += 1
        
        # Calculate statistics
        total = len(self.results)
        success_rate = (status_counts['success'] / total * 100) if total > 0 else 0
        total_duration = sum(r.duration for r in self.results)
        avg_duration = total_duration / total if total > 0 else 0
        
        # Print summary
        print("\n" + "="*70)
        print("EXPERIMENT SUMMARY")
        print("="*70)
        print(f"Total Experiments: {total}")
        print(f"Success Rate: {success_rate:.1f}%")
        print(f"Total Duration: {total_duration:.2f}s ({total_duration/60:.1f}m)")
        print(f"Average Duration: {avg_duration:.2f}s")
        print("\nStatus Breakdown:")
        for status, count in status_counts.items():
            print(f"  {status.capitalize()}: {count}")
        print("\nCategory Breakdown:")
        for category, count in category_counts.items():
            print(f"  {category}: {count}")
        print("="*70 + "\n")
        
        # Log failed experiments
        failed = [r for r in self.results if r.status != 'success']
        if failed:
            print(f"\nFailed Experiments ({len(failed)}):")
            for result in failed:
                print(f"  - {result.name}: {result.error_message}")
    
    def save_results(self, format: str = 'both'):
        """
        Save experiment results to files.
        
        Args:
            format: Output format ('json', 'csv', or 'both')
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save as JSON
        if format in ['json', 'both']:
            json_file = self.results_dir / f"results_{timestamp}.json"
            with open(json_file, 'w') as f:
                json.dump(
                    [asdict(r) for r in self.results],
                    f,
                    indent=2
                )
            self.logger.info(f"Results saved to {json_file}")
        
        # Save as CSV
        if format in ['csv', 'both']:
            csv_file = self.results_dir / f"results_{timestamp}.csv"
            with open(csv_file, 'w', newline='') as f:
                if self.results:
                    fieldnames = ['name', 'category', 'status', 'duration', 
                                  'output_file', 'error_message', 'timestamp']
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for result in self.results:
                        row = asdict(result)
                        row.pop('metrics')  # Remove metrics dict for CSV
                        writer.writerow(row)
            self.logger.info(f"Results saved to {csv_file}")
        
        # Save summary statistics
        self.save_summary_stats(timestamp)
    
    def save_summary_stats(self, timestamp: str):
        """
        Save summary statistics.
        
        Args:
            timestamp: Timestamp string for filename
        """
        stats_file = self.results_dir / f"summary_{timestamp}.json"
        
        # Calculate statistics by category
        category_stats = defaultdict(lambda: {
            'total': 0,
            'success': 0,
            'failed': 0,
            'timeout': 0,
            'avg_duration': 0.0,
            'total_duration': 0.0
        })
        
        for result in self.results:
            cat = result.category
            category_stats[cat]['total'] += 1
            category_stats[cat][result.status] += 1
            category_stats[cat]['total_duration'] += result.duration
        
        # Calculate averages
        for cat, stats in category_stats.items():
            if stats['total'] > 0:
                stats['avg_duration'] = stats['total_duration'] / stats['total']
                stats['success_rate'] = stats['success'] / stats['total'] * 100
        
        # Overall statistics
        total_experiments = len(self.results)
        overall_stats = {
            'total_experiments': total_experiments,
            'successful': sum(1 for r in self.results if r.status == 'success'),
            'failed': sum(1 for r in self.results if r.status == 'failed'),
            'timeout': sum(1 for r in self.results if r.status == 'timeout'),
            'total_duration': sum(r.duration for r in self.results),
            'avg_duration': sum(r.duration for r in self.results) / total_experiments if total_experiments > 0 else 0,
            'success_rate': sum(1 for r in self.results if r.status == 'success') / total_experiments * 100 if total_experiments > 0 else 0,
            'timestamp': timestamp,
            'category_stats': dict(category_stats)
        }
        
        with open(stats_file, 'w') as f:
            json.dump(overall_stats, f, indent=2)
        
        self.logger.info(f"Summary statistics saved to {stats_file}")
    
    def get_experiments_by_category(self, category: str) -> List[ExperimentConfig]:
        """Get all experiments for a specific category."""
        return [exp for exp in self.experiments if exp.category == category]


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Run comprehensive EdgeRegRL experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all experiments
  python scripts/run_comprehensive_experiments.py --mode all
  
  # Run only baseline experiments
  python scripts/run_comprehensive_experiments.py --mode baselines
  
  # Run quick tests with 4 workers
  python scripts/run_comprehensive_experiments.py --mode quick --workers 4
  
  # Run ablation studies sequentially (for debugging)
  python scripts/run_comprehensive_experiments.py --mode ablation --sequential
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['all', 'baselines', 'edgeregrl', 'ablation', 'quick'],
        default='quick',
        help='Experiment mode to run (default: quick)'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count - 1)'
    )
    
    parser.add_argument(
        '--sequential',
        action='store_true',
        help='Run experiments sequentially instead of in parallel'
    )
    
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results/comprehensive',
        help='Directory to store results (default: results/comprehensive)'
    )
    
    parser.add_argument(
        '--log-dir',
        type=str,
        default='logs/experiments',
        help='Directory to store logs (default: logs/experiments)'
    )
    
    parser.add_argument(
        '--output-format',
        type=str,
        choices=['json', 'csv', 'both'],
        default='both',
        help='Output format for results (default: both)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Create experiment runner
    runner = ExperimentRunner(
        results_dir=args.results_dir,
        log_dir=args.log_dir,
        num_workers=args.workers,
        verbose=args.verbose
    )
    
    # Add experiments based on mode
    if args.mode == 'all':
        runner.add_baseline_experiments()
        runner.add_edgeregrl_experiments()
        runner.add_ablation_experiments()
    elif args.mode == 'baselines':
        runner.add_baseline_experiments()
    elif args.mode == 'edgeregrl':
        runner.add_edgeregrl_experiments()
    elif args.mode == 'ablation':
        runner.add_ablation_experiments()
    elif args.mode == 'quick':
        runner.add_quick_experiments()
    
    # Run experiments
    if args.sequential:
        runner.run_experiments_sequential()
    else:
        runner.run_experiments_parallel()
    
    # Save results
    runner.save_results(format=args.output_format)
    
    # Print final summary
    runner.print_summary()
    
    # Exit with appropriate code
    failed_count = sum(1 for r in runner.results if r.status != 'success')
    sys.exit(0 if failed_count == 0 else 1)


if __name__ == '__main__':
    main()
