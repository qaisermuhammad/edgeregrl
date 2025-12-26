#!/usr/bin/env python3
"""
Comprehensive Visualization Script for EdgeRegRL Experimental Results

This script generates publication-quality figures including:
- Performance comparison plots (latency, energy, throughput)
- Distribution plots (box plots, violin plots, CDFs)
- Scalability curves
- Ablation study results
- Stress test visualizations
- Heatmaps and correlation matrices

Author: EdgeRegRL Team
Date: 2025-12-24
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats

# Suppress warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Publication-quality plot settings
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'lines.linewidth': 2,
    'lines.markersize': 8,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--'
})


# Color palette for algorithms
ALGORITHM_COLORS = {
    'edgeregrl': '#2E7D32',      # Dark green
    'central': '#1976D2',         # Blue
    'community': '#F57C00',       # Orange
    'p2p': '#7B1FA2',            # Purple
    'dynamic': '#C62828',         # Red
    'resource_aware_dynamic': '#0097A7'  # Cyan
}

# Markers for algorithms
ALGORITHM_MARKERS = {
    'edgeregrl': 'o',
    'central': 's',
    'community': '^',
    'p2p': 'v',
    'dynamic': 'D',
    'resource_aware_dynamic': 'P'
}


class ExperimentVisualizer:
    """Main class for generating publication-quality visualizations."""
    
    def __init__(self, output_dir: str = 'figures', 
                 formats: List[str] = ['pdf', 'png'],
                 style: str = 'seaborn-v0_8-paper'):
        """
        Initialize the visualizer.
        
        Args:
            output_dir: Directory to save figures
            formats: Output formats (e.g., ['pdf', 'png'])
            style: Matplotlib style
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.formats = formats
        
        # Set style
        try:
            plt.style.use(style)
        except:
            logger.warning(f"Style '{style}' not found, using default")
        
        logger.info(f"Visualizer initialized. Output: {self.output_dir}")
    
    def save_figure(self, fig: plt.Figure, filename: str):
        """
        Save figure in multiple formats.
        
        Args:
            fig: Matplotlib figure object
            filename: Base filename (without extension)
        """
        for fmt in self.formats:
            filepath = self.output_dir / f"{filename}.{fmt}"
            fig.savefig(filepath, format=fmt, bbox_inches='tight', dpi=300)
            logger.info(f"Saved: {filepath}")
    
    def plot_performance_comparison(self, data: Dict[str, Dict[str, np.ndarray]],
                                   metrics: List[str] = ['latency', 'energy', 'throughput']):
        """
        Create comprehensive performance comparison plots.
        
        Args:
            data: Dictionary mapping algorithms to metrics
            metrics: List of metrics to plot
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 5))
        
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            
            # Prepare data for this metric
            plot_data = []
            labels = []
            colors = []
            
            for algo_name, algo_data in data.items():
                if metric in algo_data:
                    plot_data.append(algo_data[metric])
                    labels.append(algo_name)
                    colors.append(ALGORITHM_COLORS.get(algo_name, '#666666'))
            
            # Create box plot
            bp = ax.boxplot(plot_data, labels=labels, patch_artist=True,
                           showmeans=True, meanline=True,
                           medianprops=dict(color='black', linewidth=2),
                           meanprops=dict(color='red', linewidth=2))
            
            # Color the boxes
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Formatting
            ax.set_ylabel(metric.capitalize())
            ax.set_xlabel('Algorithm')
            ax.set_title(f'{metric.capitalize()} Comparison')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        self.save_figure(fig, 'performance_comparison')
        plt.close(fig)
    
    def plot_cdf(self, data: Dict[str, np.ndarray], metric_name: str = 'Latency',
                title: str = 'Cumulative Distribution Function'):
        """
        Plot cumulative distribution function for all algorithms.
        
        Args:
            data: Dictionary mapping algorithm names to metric values
            metric_name: Name of the metric
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for algo_name, values in data.items():
            sorted_values = np.sort(values)
            cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
            
            ax.plot(sorted_values, cdf,
                   label=algo_name,
                   color=ALGORITHM_COLORS.get(algo_name, '#666666'),
                   marker=ALGORITHM_MARKERS.get(algo_name, 'o'),
                   markevery=max(1, len(sorted_values) // 10),
                   linewidth=2)
        
        ax.set_xlabel(metric_name)
        ax.set_ylabel('CDF')
        ax.set_title(title)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.save_figure(fig, f'cdf_{metric_name.lower()}')
        plt.close(fig)
    
    def plot_violin(self, data: Dict[str, Dict[str, np.ndarray]], 
                   metric: str = 'latency'):
        """
        Create violin plot for metric distribution.
        
        Args:
            data: Dictionary mapping algorithms to metrics
            metric: Metric to visualize
        """
        # Prepare DataFrame for seaborn
        df_list = []
        for algo_name, algo_data in data.items():
            if metric in algo_data:
                for value in algo_data[metric]:
                    df_list.append({'Algorithm': algo_name, metric: value})
        
        df = pd.DataFrame(df_list)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create violin plot
        sns.violinplot(data=df, x='Algorithm', y=metric, ax=ax,
                      palette=ALGORITHM_COLORS, inner='box')
        
        ax.set_title(f'{metric.capitalize()} Distribution')
        ax.set_ylabel(metric.capitalize())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        self.save_figure(fig, f'violin_{metric}')
        plt.close(fig)
    
    def plot_scalability(self, scalability_data: Dict[str, Dict[int, float]],
                        metric: str = 'latency',
                        xlabel: str = 'Number of Nodes'):
        """
        Plot scalability curves.
        
        Args:
            scalability_data: Dict[algorithm][num_nodes] = metric_value
            metric: Metric name
            xlabel: X-axis label
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for algo_name, scale_data in scalability_data.items():
            nodes = sorted(scale_data.keys())
            values = [scale_data[n] for n in nodes]
            
            ax.plot(nodes, values,
                   label=algo_name,
                   color=ALGORITHM_COLORS.get(algo_name, '#666666'),
                   marker=ALGORITHM_MARKERS.get(algo_name, 'o'),
                   linewidth=2.5)
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'Scalability: {metric.capitalize()} vs {xlabel}')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        # Optional: log scale for x-axis if large range
        if max(scalability_data[list(scalability_data.keys())[0]].keys()) / \
           min(scalability_data[list(scalability_data.keys())[0]].keys()) > 10:
            ax.set_xscale('log')
        
        plt.tight_layout()
        self.save_figure(fig, f'scalability_{metric}')
        plt.close(fig)
    
    def plot_ablation_study(self, ablation_data: Dict[str, float],
                           baseline_value: float,
                           metric_name: str = 'Performance',
                           title: str = 'Ablation Study Results'):
        """
        Create bar plot for ablation study results.
        
        Args:
            ablation_data: Dictionary mapping variant names to metric values
            baseline_value: Baseline (full model) performance
            metric_name: Name of the metric
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Add baseline to data
        variants = ['Full Model'] + list(ablation_data.keys())
        values = [baseline_value] + list(ablation_data.values())
        
        # Calculate percentage change from baseline
        pct_changes = [0] + [(v - baseline_value) / baseline_value * 100 
                             for v in ablation_data.values()]
        
        # Color bars based on performance relative to baseline
        colors = ['#2E7D32']  # Green for baseline
        for pct in pct_changes[1:]:
            if pct < -5:  # Significantly worse
                colors.append('#C62828')  # Red
            elif pct < 0:  # Slightly worse
                colors.append('#F57C00')  # Orange
            else:  # Better or equal
                colors.append('#1976D2')  # Blue
        
        # Create bar plot
        bars = ax.bar(range(len(variants)), values, color=colors, alpha=0.7,
                     edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for i, (bar, val, pct) in enumerate(zip(bars, values, pct_changes)):
            height = bar.get_height()
            label = f'{val:.2f}'
            if i > 0:
                label += f'\n({pct:+.1f}%)'
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   label, ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel(metric_name)
        ax.set_title(title)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants, rotation=45, ha='right')
        
        # Add horizontal line at baseline
        ax.axhline(y=baseline_value, color='black', linestyle='--',
                  linewidth=1, alpha=0.5, label='Baseline')
        
        plt.tight_layout()
        self.save_figure(fig, 'ablation_study')
        plt.close(fig)
    
    def plot_stress_test_results(self, stress_data: Dict[str, Dict[str, List[float]]],
                                stress_levels: List[str],
                                metric: str = 'latency'):
        """
        Visualize stress test results.
        
        Args:
            stress_data: Dict[algorithm][stress_level] = [metric values]
            stress_levels: Labels for stress levels (e.g., ['Normal', 'High', 'Extreme'])
            metric: Metric to visualize
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(stress_levels))
        width = 0.8 / len(stress_data)
        
        for idx, (algo_name, algo_stress_data) in enumerate(stress_data.items()):
            means = [np.mean(algo_stress_data.get(level, [0])) for level in stress_levels]
            stds = [np.std(algo_stress_data.get(level, [0])) for level in stress_levels]
            
            offset = (idx - len(stress_data)/2) * width + width/2
            
            ax.bar(x + offset, means, width,
                  label=algo_name,
                  color=ALGORITHM_COLORS.get(algo_name, '#666666'),
                  alpha=0.7,
                  yerr=stds,
                  capsize=3,
                  error_kw={'linewidth': 1.5})
        
        ax.set_xlabel('Stress Level')
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f'Stress Test: {metric.capitalize()} Under Load')
        ax.set_xticks(x)
        ax.set_xticklabels(stress_levels)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        self.save_figure(fig, f'stress_test_{metric}')
        plt.close(fig)
    
    def plot_heatmap(self, data: pd.DataFrame,
                    title: str = 'Performance Heatmap',
                    cmap: str = 'RdYlGn_r',
                    annot: bool = True):
        """
        Create heatmap visualization.
        
        Args:
            data: DataFrame with algorithms as rows, metrics as columns
            title: Plot title
            cmap: Colormap
            annot: Whether to annotate cells
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        sns.heatmap(data, annot=annot, fmt='.2f', cmap=cmap,
                   cbar_kws={'label': 'Value'}, ax=ax,
                   linewidths=0.5, linecolor='gray')
        
        ax.set_title(title)
        plt.tight_layout()
        self.save_figure(fig, 'heatmap_performance')
        plt.close(fig)
    
    def plot_correlation_matrix(self, data: pd.DataFrame,
                               title: str = 'Metric Correlations'):
        """
        Plot correlation matrix between metrics.
        
        Args:
            data: DataFrame with metrics as columns
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        corr = data.corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
                   cmap='coolwarm', center=0, vmin=-1, vmax=1,
                   square=True, linewidths=1, cbar_kws={'label': 'Correlation'},
                   ax=ax)
        
        ax.set_title(title)
        plt.tight_layout()
        self.save_figure(fig, 'correlation_matrix')
        plt.close(fig)
    
    def plot_time_series(self, time_series_data: Dict[str, List[Tuple[float, float]]],
                        ylabel: str = 'Metric',
                        xlabel: str = 'Time (s)',
                        title: str = 'Performance Over Time'):
        """
        Plot time series data for algorithms.
        
        Args:
            time_series_data: Dict[algorithm] = [(time, value), ...]
            ylabel: Y-axis label
            xlabel: X-axis label
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for algo_name, ts_data in time_series_data.items():
            times = [t for t, v in ts_data]
            values = [v for t, v in ts_data]
            
            ax.plot(times, values,
                   label=algo_name,
                   color=ALGORITHM_COLORS.get(algo_name, '#666666'),
                   marker=ALGORITHM_MARKERS.get(algo_name, 'o'),
                   markevery=max(1, len(times) // 20),
                   linewidth=2)
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.save_figure(fig, 'time_series')
        plt.close(fig)
    
    def plot_multi_metric_comparison(self, data: Dict[str, Dict[str, float]],
                                    metrics: List[str],
                                    normalize: bool = True):
        """
        Create radar/spider plot for multi-metric comparison.
        
        Args:
            data: Dict[algorithm][metric] = value
            metrics: List of metrics to include
            normalize: Whether to normalize metrics to [0, 1]
        """
        n_metrics = len(metrics)
        angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Normalize data if requested
        if normalize:
            normalized_data = {}
            for metric in metrics:
                values = [data[algo].get(metric, 0) for algo in data.keys()]
                min_val, max_val = min(values), max(values)
                range_val = max_val - min_val if max_val > min_val else 1
                
                for algo in data.keys():
                    if algo not in normalized_data:
                        normalized_data[algo] = {}
                    normalized_data[algo][metric] = (data[algo].get(metric, 0) - min_val) / range_val
            
            plot_data = normalized_data
        else:
            plot_data = data
        
        # Plot each algorithm
        for algo_name, algo_data in plot_data.items():
            values = [algo_data.get(metric, 0) for metric in metrics]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values,
                   'o-',
                   label=algo_name,
                   color=ALGORITHM_COLORS.get(algo_name, '#666666'),
                   linewidth=2)
            ax.fill(angles, values,
                   alpha=0.15,
                   color=ALGORITHM_COLORS.get(algo_name, '#666666'))
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1 if normalize else None)
        ax.set_title('Multi-Metric Performance Comparison', y=1.08, fontsize=16)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        plt.tight_layout()
        self.save_figure(fig, 'radar_comparison')
        plt.close(fig)
    
    def create_comprehensive_report(self, data: Dict[str, Dict[str, np.ndarray]]):
        """
        Generate a comprehensive visual report with multiple subplots.
        
        Args:
            data: Complete experimental data
        """
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        metrics = ['latency', 'energy', 'throughput']
        available_metrics = [m for m in metrics if any(m in algo_data for algo_data in data.values())]
        
        # Row 1: Box plots for each metric
        for idx, metric in enumerate(available_metrics[:3]):
            ax = fig.add_subplot(gs[0, idx])
            
            plot_data = []
            labels = []
            colors = []
            
            for algo_name, algo_data in data.items():
                if metric in algo_data:
                    plot_data.append(algo_data[metric])
                    labels.append(algo_name)
                    colors.append(ALGORITHM_COLORS.get(algo_name, '#666666'))
            
            bp = ax.boxplot(plot_data, labels=labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax.set_title(f'{metric.capitalize()}')
            ax.set_ylabel(metric.capitalize())
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Row 2: Violin plots
        for idx, metric in enumerate(available_metrics[:3]):
            ax = fig.add_subplot(gs[1, idx])
            
            df_list = []
            for algo_name, algo_data in data.items():
                if metric in algo_data:
                    for value in algo_data[metric]:
                        df_list.append({'Algorithm': algo_name, metric: value})
            
            df = pd.DataFrame(df_list)
            sns.violinplot(data=df, x='Algorithm', y=metric, ax=ax, palette=ALGORITHM_COLORS)
            ax.set_title(f'{metric.capitalize()} Distribution')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Row 3: Summary statistics
        ax = fig.add_subplot(gs[2, :])
        
        summary_data = []
        for algo_name, algo_data in data.items():
            row = {'Algorithm': algo_name}
            for metric in available_metrics:
                if metric in algo_data:
                    row[f'{metric}_mean'] = np.mean(algo_data[metric])
                    row[f'{metric}_std'] = np.std(algo_data[metric])
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.set_index('Algorithm')
        
        # Create table
        ax.axis('tight')
        ax.axis('off')
        table = ax.table(cellText=summary_df.round(2).values,
                        colLabels=summary_df.columns,
                        rowLabels=summary_df.index,
                        cellLoc='center',
                        loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        fig.suptitle('Comprehensive Experimental Results', fontsize=20, y=0.98)
        
        plt.tight_layout()
        self.save_figure(fig, 'comprehensive_report')
        plt.close(fig)


def load_experimental_data(data_file: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load experimental data from JSON file.
    
    Args:
        data_file: Path to data file
        
    Returns:
        Dictionary mapping algorithms to metrics
    """
    with open(data_file, 'r') as f:
        raw_data = json.load(f)
    
    processed_data = {}
    for algo_name, metrics in raw_data.items():
        processed_data[algo_name] = {
            metric: np.array(values)
            for metric, values in metrics.items()
        }
    
    return processed_data


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Generate publication-quality visualizations for EdgeRegRL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate all visualizations
  python generate_plots.py --input results.json --output figures/
  
  # Generate specific plot types
  python generate_plots.py --input results.json --plots cdf boxplot violin
  
  # Use custom output format
  python generate_plots.py --input results.json --formats pdf png svg
        """
    )
    
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Input JSON file with experimental data')
    parser.add_argument('--output', '-o', type=str, default='figures',
                       help='Output directory for figures (default: figures)')
    parser.add_argument('--formats', nargs='+', default=['pdf', 'png'],
                       help='Output formats (default: pdf png)')
    parser.add_argument('--plots', nargs='+', default=['all'],
                       choices=['all', 'boxplot', 'cdf', 'violin', 'heatmap',
                               'scalability', 'ablation', 'stress', 'radar',
                               'comprehensive'],
                       help='Types of plots to generate (default: all)')
    parser.add_argument('--style', type=str, default='seaborn-v0_8-paper',
                       help='Matplotlib style (default: seaborn-v0_8-paper)')
    parser.add_argument('--dpi', type=int, default=300,
                       help='Figure DPI (default: 300)')
    
    args = parser.parse_args()
    
    # Update DPI
    plt.rcParams['figure.dpi'] = args.dpi
    plt.rcParams['savefig.dpi'] = args.dpi
    
    # Load data
    logger.info(f"Loading data from: {args.input}")
    data = load_experimental_data(Path(args.input))
    logger.info(f"Loaded data for {len(data)} algorithms")
    
    # Initialize visualizer
    visualizer = ExperimentVisualizer(
        output_dir=args.output,
        formats=args.formats,
        style=args.style
    )
    
    # Determine which plots to generate
    plot_types = args.plots
    if 'all' in plot_types:
        plot_types = ['boxplot', 'cdf', 'violin', 'heatmap', 'radar', 'comprehensive']
    
    # Generate plots
    logger.info("Generating visualizations...")
    
    if 'boxplot' in plot_types or 'comprehensive' in plot_types:
        logger.info("Creating performance comparison plot...")
        visualizer.plot_performance_comparison(data)
    
    if 'cdf' in plot_types:
        logger.info("Creating CDF plots...")
        for metric in ['latency', 'energy']:
            metric_data = {
                algo: algo_data[metric]
                for algo, algo_data in data.items()
                if metric in algo_data
            }
            if metric_data:
                visualizer.plot_cdf(metric_data, metric_name=metric.capitalize())
    
    if 'violin' in plot_types:
        logger.info("Creating violin plots...")
        for metric in ['latency', 'energy', 'throughput']:
            if any(metric in algo_data for algo_data in data.values()):
                visualizer.plot_violin(data, metric=metric)
    
    if 'heatmap' in plot_types:
        logger.info("Creating heatmap...")
        # Prepare summary data for heatmap
        summary_data = []
        for algo_name, algo_data in data.items():
            row = {'Algorithm': algo_name}
            for metric, values in algo_data.items():
                row[metric] = np.mean(values)
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data).set_index('Algorithm')
        visualizer.plot_heatmap(df)
    
    if 'radar' in plot_types:
        logger.info("Creating radar chart...")
        # Prepare data for radar chart
        radar_data = {}
        metrics = set()
        for algo_name, algo_data in data.items():
            radar_data[algo_name] = {}
            for metric, values in algo_data.items():
                radar_data[algo_name][metric] = np.mean(values)
                metrics.add(metric)
        
        visualizer.plot_multi_metric_comparison(
            radar_data,
            metrics=list(metrics),
            normalize=True
        )
    
    if 'comprehensive' in plot_types:
        logger.info("Creating comprehensive report...")
        visualizer.create_comprehensive_report(data)
    
    logger.info(f"All visualizations saved to: {args.output}")
    logger.info("Visualization generation complete!")


if __name__ == "__main__":
    main()
