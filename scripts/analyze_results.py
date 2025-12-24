#!/usr/bin/env python3
"""
Comprehensive Statistical Analysis for EdgeRegRL Results

This script provides extensive statistical analysis functionality including:
- Hypothesis testing for latency, energy consumption, and stability metrics
- ANOVA tests for comparing multiple algorithms
- Bootstrap percentile testing for robust inference
- Effect size calculations (Cohen's d, eta-squared)
- Confidence intervals
- Automated report generation (JSON and text summary)

Author: EdgeRegRL Team
Date: 2025-12-24
"""

import numpy as np
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict
import warnings

# Statistical computation imports
from scipy import stats
from scipy.stats import f_oneway, kruskal, shapiro, levene, mannwhitneyu, wilcoxon
from scipy.stats import ttest_ind, ttest_rel, normaltest


@dataclass
class StatisticalTestResult:
    """Container for statistical test results"""
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    interpretation: str
    
    def to_dict(self):
        return asdict(self)


@dataclass
class EffectSize:
    """Container for effect size metrics"""
    cohens_d: Optional[float] = None
    eta_squared: Optional[float] = None
    interpretation: str = ""
    
    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class ConfidenceInterval:
    """Container for confidence interval"""
    lower: float
    upper: float
    confidence_level: float
    mean: float
    
    def to_dict(self):
        return asdict(self)


class StatisticalAnalyzer:
    """Main class for comprehensive statistical analysis"""
    
    def __init__(self, alpha: float = 0.05, confidence_level: float = 0.95, 
                 n_bootstrap: int = 10000, random_seed: int = 42):
        """
        Initialize the statistical analyzer
        
        Args:
            alpha: Significance level for hypothesis tests
            confidence_level: Confidence level for intervals
            n_bootstrap: Number of bootstrap samples
            random_seed: Random seed for reproducibility
        """
        self.alpha = alpha
        self.confidence_level = confidence_level
        self.n_bootstrap = n_bootstrap
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.results = {
            'metadata': {
                'analysis_date': datetime.utcnow().isoformat(),
                'alpha': alpha,
                'confidence_level': confidence_level,
                'n_bootstrap': n_bootstrap
            },
            'normality_tests': {},
            'homogeneity_tests': {},
            'hypothesis_tests': {},
            'anova_tests': {},
            'bootstrap_tests': {},
            'effect_sizes': {},
            'confidence_intervals': {},
            'summary_statistics': {}
        }
    
    def test_normality(self, data: np.ndarray, name: str) -> StatisticalTestResult:
        """
        Test if data follows normal distribution using Shapiro-Wilk test
        
        Args:
            data: Array of data points
            name: Name/label for the data
            
        Returns:
            StatisticalTestResult object
        """
        if len(data) < 3:
            return StatisticalTestResult(
                test_name="Shapiro-Wilk",
                statistic=np.nan,
                p_value=np.nan,
                significant=False,
                alpha=self.alpha,
                interpretation="Insufficient data for normality test"
            )
        
        statistic, p_value = shapiro(data)
        significant = p_value < self.alpha
        
        interpretation = (
            f"Data is {'NOT ' if significant else ''}normally distributed "
            f"(p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Shapiro-Wilk",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        self.results['normality_tests'][name] = result.to_dict()
        return result
    
    def test_homogeneity(self, *groups: np.ndarray, names: List[str]) -> StatisticalTestResult:
        """
        Test homogeneity of variance using Levene's test
        
        Args:
            groups: Variable number of data arrays
            names: Names for each group
            
        Returns:
            StatisticalTestResult object
        """
        if len(groups) < 2:
            raise ValueError("Need at least 2 groups for homogeneity test")
        
        statistic, p_value = levene(*groups)
        significant = p_value < self.alpha
        
        interpretation = (
            f"Variances are {'NOT ' if significant else ''}homogeneous "
            f"across groups (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Levene",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"Homogeneity: {' vs '.join(names)}"
        self.results['homogeneity_tests'][test_name] = result.to_dict()
        return result
    
    def independent_ttest(self, group1: np.ndarray, group2: np.ndarray,
                         name1: str, name2: str) -> StatisticalTestResult:
        """
        Perform independent samples t-test
        
        Args:
            group1: First group data
            group2: Second group data
            name1: Name of first group
            name2: Name of second group
            
        Returns:
            StatisticalTestResult object
        """
        statistic, p_value = ttest_ind(group1, group2)
        significant = p_value < self.alpha
        
        mean_diff = np.mean(group1) - np.mean(group2)
        interpretation = (
            f"{name1} vs {name2}: Mean difference = {mean_diff:.4f}, "
            f"{'Significant' if significant else 'Not significant'} (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Independent t-test",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"t-test: {name1} vs {name2}"
        self.results['hypothesis_tests'][test_name] = result.to_dict()
        return result
    
    def paired_ttest(self, group1: np.ndarray, group2: np.ndarray,
                    name1: str, name2: str) -> StatisticalTestResult:
        """
        Perform paired samples t-test
        
        Args:
            group1: First group data (paired)
            group2: Second group data (paired)
            name1: Name of first group
            name2: Name of second group
            
        Returns:
            StatisticalTestResult object
        """
        if len(group1) != len(group2):
            raise ValueError("Paired test requires equal sample sizes")
        
        statistic, p_value = ttest_rel(group1, group2)
        significant = p_value < self.alpha
        
        mean_diff = np.mean(group1 - group2)
        interpretation = (
            f"{name1} vs {name2} (paired): Mean difference = {mean_diff:.4f}, "
            f"{'Significant' if significant else 'Not significant'} (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Paired t-test",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"Paired t-test: {name1} vs {name2}"
        self.results['hypothesis_tests'][test_name] = result.to_dict()
        return result
    
    def mann_whitney_test(self, group1: np.ndarray, group2: np.ndarray,
                         name1: str, name2: str) -> StatisticalTestResult:
        """
        Perform Mann-Whitney U test (non-parametric alternative to t-test)
        
        Args:
            group1: First group data
            group2: Second group data
            name1: Name of first group
            name2: Name of second group
            
        Returns:
            StatisticalTestResult object
        """
        statistic, p_value = mannwhitneyu(group1, group2, alternative='two-sided')
        significant = p_value < self.alpha
        
        interpretation = (
            f"{name1} vs {name2} (non-parametric): "
            f"{'Significant' if significant else 'Not significant'} "
            f"difference in distributions (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Mann-Whitney U",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"Mann-Whitney: {name1} vs {name2}"
        self.results['hypothesis_tests'][test_name] = result.to_dict()
        return result
    
    def one_way_anova(self, *groups: np.ndarray, names: List[str]) -> StatisticalTestResult:
        """
        Perform one-way ANOVA test
        
        Args:
            groups: Variable number of data arrays
            names: Names for each group
            
        Returns:
            StatisticalTestResult object
        """
        if len(groups) < 2:
            raise ValueError("Need at least 2 groups for ANOVA")
        
        statistic, p_value = f_oneway(*groups)
        significant = p_value < self.alpha
        
        interpretation = (
            f"One-way ANOVA across {len(groups)} groups ({', '.join(names)}): "
            f"{'Significant' if significant else 'Not significant'} "
            f"differences detected (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="One-way ANOVA",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"ANOVA: {' vs '.join(names)}"
        self.results['anova_tests'][test_name] = result.to_dict()
        return result
    
    def kruskal_wallis_test(self, *groups: np.ndarray, names: List[str]) -> StatisticalTestResult:
        """
        Perform Kruskal-Wallis H-test (non-parametric alternative to ANOVA)
        
        Args:
            groups: Variable number of data arrays
            names: Names for each group
            
        Returns:
            StatisticalTestResult object
        """
        if len(groups) < 2:
            raise ValueError("Need at least 2 groups for Kruskal-Wallis test")
        
        statistic, p_value = kruskal(*groups)
        significant = p_value < self.alpha
        
        interpretation = (
            f"Kruskal-Wallis test across {len(groups)} groups ({', '.join(names)}): "
            f"{'Significant' if significant else 'Not significant'} "
            f"differences detected (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Kruskal-Wallis",
            statistic=float(statistic),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"Kruskal-Wallis: {' vs '.join(names)}"
        self.results['anova_tests'][test_name] = result.to_dict()
        return result
    
    def cohens_d(self, group1: np.ndarray, group2: np.ndarray,
                name1: str, name2: str) -> EffectSize:
        """
        Calculate Cohen's d effect size
        
        Args:
            group1: First group data
            group2: Second group data
            name1: Name of first group
            name2: Name of second group
            
        Returns:
            EffectSize object
        """
        mean1, mean2 = np.mean(group1), np.mean(group2)
        std1, std2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
        n1, n2 = len(group1), len(group2)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))
        
        d = (mean1 - mean2) / pooled_std
        
        # Interpretation guidelines
        abs_d = abs(d)
        if abs_d < 0.2:
            interpretation = "negligible"
        elif abs_d < 0.5:
            interpretation = "small"
        elif abs_d < 0.8:
            interpretation = "medium"
        else:
            interpretation = "large"
        
        effect_size = EffectSize(
            cohens_d=float(d),
            interpretation=f"Cohen's d = {d:.4f} ({interpretation} effect)"
        )
        
        test_name = f"Cohen's d: {name1} vs {name2}"
        self.results['effect_sizes'][test_name] = effect_size.to_dict()
        return effect_size
    
    def eta_squared(self, *groups: np.ndarray, names: List[str]) -> EffectSize:
        """
        Calculate eta-squared effect size for ANOVA
        
        Args:
            groups: Variable number of data arrays
            names: Names for each group
            
        Returns:
            EffectSize object
        """
        # Combine all data
        all_data = np.concatenate(groups)
        grand_mean = np.mean(all_data)
        
        # Between-group sum of squares
        ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
        
        # Total sum of squares
        ss_total = np.sum((all_data - grand_mean)**2)
        
        # Eta-squared
        eta_sq = ss_between / ss_total if ss_total > 0 else 0
        
        # Interpretation guidelines
        if eta_sq < 0.01:
            interpretation = "negligible"
        elif eta_sq < 0.06:
            interpretation = "small"
        elif eta_sq < 0.14:
            interpretation = "medium"
        else:
            interpretation = "large"
        
        effect_size = EffectSize(
            eta_squared=float(eta_sq),
            interpretation=f"η² = {eta_sq:.4f} ({interpretation} effect)"
        )
        
        test_name = f"Eta-squared: {' vs '.join(names)}"
        self.results['effect_sizes'][test_name] = effect_size.to_dict()
        return effect_size
    
    def bootstrap_confidence_interval(self, data: np.ndarray, name: str,
                                     statistic_func=np.mean) -> ConfidenceInterval:
        """
        Calculate bootstrap confidence interval
        
        Args:
            data: Array of data points
            name: Name/label for the data
            statistic_func: Function to calculate statistic (default: mean)
            
        Returns:
            ConfidenceInterval object
        """
        bootstrap_statistics = []
        n = len(data)
        
        for _ in range(self.n_bootstrap):
            sample = np.random.choice(data, size=n, replace=True)
            bootstrap_statistics.append(statistic_func(sample))
        
        bootstrap_statistics = np.array(bootstrap_statistics)
        
        # Calculate percentile confidence interval
        alpha_percentile = (1 - self.confidence_level) / 2
        lower = np.percentile(bootstrap_statistics, alpha_percentile * 100)
        upper = np.percentile(bootstrap_statistics, (1 - alpha_percentile) * 100)
        
        ci = ConfidenceInterval(
            lower=float(lower),
            upper=float(upper),
            confidence_level=self.confidence_level,
            mean=float(statistic_func(data))
        )
        
        self.results['confidence_intervals'][name] = ci.to_dict()
        return ci
    
    def bootstrap_hypothesis_test(self, group1: np.ndarray, group2: np.ndarray,
                                 name1: str, name2: str,
                                 statistic_func=np.mean) -> StatisticalTestResult:
        """
        Perform bootstrap hypothesis test for difference in statistics
        
        Args:
            group1: First group data
            group2: Second group data
            name1: Name of first group
            name2: Name of second group
            statistic_func: Function to calculate statistic (default: mean)
            
        Returns:
            StatisticalTestResult object
        """
        # Observed difference
        observed_diff = statistic_func(group1) - statistic_func(group2)
        
        # Combine groups for permutation
        combined = np.concatenate([group1, group2])
        n1 = len(group1)
        
        # Bootstrap permutation test
        bootstrap_diffs = []
        for _ in range(self.n_bootstrap):
            permuted = np.random.permutation(combined)
            perm_group1 = permuted[:n1]
            perm_group2 = permuted[n1:]
            diff = statistic_func(perm_group1) - statistic_func(perm_group2)
            bootstrap_diffs.append(diff)
        
        bootstrap_diffs = np.array(bootstrap_diffs)
        
        # Two-tailed p-value
        p_value = np.mean(np.abs(bootstrap_diffs) >= np.abs(observed_diff))
        significant = p_value < self.alpha
        
        interpretation = (
            f"Bootstrap test {name1} vs {name2}: "
            f"Observed difference = {observed_diff:.4f}, "
            f"{'Significant' if significant else 'Not significant'} (p={p_value:.4f})"
        )
        
        result = StatisticalTestResult(
            test_name="Bootstrap Permutation",
            statistic=float(observed_diff),
            p_value=float(p_value),
            significant=significant,
            alpha=self.alpha,
            interpretation=interpretation
        )
        
        test_name = f"Bootstrap: {name1} vs {name2}"
        self.results['bootstrap_tests'][test_name] = result.to_dict()
        return result
    
    def calculate_summary_statistics(self, data: np.ndarray, name: str) -> Dict[str, float]:
        """
        Calculate comprehensive summary statistics
        
        Args:
            data: Array of data points
            name: Name/label for the data
            
        Returns:
            Dictionary of summary statistics
        """
        stats_dict = {
            'count': int(len(data)),
            'mean': float(np.mean(data)),
            'median': float(np.median(data)),
            'std': float(np.std(data, ddof=1)),
            'min': float(np.min(data)),
            'max': float(np.max(data)),
            'q25': float(np.percentile(data, 25)),
            'q75': float(np.percentile(data, 75)),
            'iqr': float(np.percentile(data, 75) - np.percentile(data, 25)),
            'skewness': float(stats.skew(data)),
            'kurtosis': float(stats.kurtosis(data))
        }
        
        self.results['summary_statistics'][name] = stats_dict
        return stats_dict
    
    def compare_algorithms(self, data_dict: Dict[str, np.ndarray],
                          metric_name: str, paired: bool = False) -> Dict[str, Any]:
        """
        Comprehensive comparison of multiple algorithms on a metric
        
        Args:
            data_dict: Dictionary mapping algorithm names to data arrays
            metric_name: Name of the metric being compared
            paired: Whether the data is paired
            
        Returns:
            Dictionary containing all comparison results
        """
        print(f"\n{'='*80}")
        print(f"Analyzing Metric: {metric_name}")
        print(f"{'='*80}\n")
        
        comparison_results = {
            'metric': metric_name,
            'algorithms': list(data_dict.keys()),
            'paired': paired
        }
        
        # Summary statistics for each algorithm
        print("Summary Statistics:")
        print("-" * 80)
        for name, data in data_dict.items():
            stats_dict = self.calculate_summary_statistics(data, f"{metric_name}_{name}")
            print(f"{name}:")
            print(f"  Mean ± SD: {stats_dict['mean']:.4f} ± {stats_dict['std']:.4f}")
            print(f"  Median [IQR]: {stats_dict['median']:.4f} [{stats_dict['q25']:.4f}, {stats_dict['q75']:.4f}]")
            print(f"  Range: [{stats_dict['min']:.4f}, {stats_dict['max']:.4f}]")
        
        # Normality tests
        print(f"\nNormality Tests:")
        print("-" * 80)
        all_normal = True
        for name, data in data_dict.items():
            result = self.test_normality(data, f"{metric_name}_{name}")
            print(f"{name}: {result.interpretation}")
            if result.significant:
                all_normal = False
        
        # Confidence intervals
        print(f"\nBootstrap {int(self.confidence_level*100)}% Confidence Intervals:")
        print("-" * 80)
        for name, data in data_dict.items():
            ci = self.bootstrap_confidence_interval(data, f"{metric_name}_{name}")
            print(f"{name}: [{ci.lower:.4f}, {ci.upper:.4f}]")
        
        # Pairwise comparisons
        if len(data_dict) == 2:
            names = list(data_dict.keys())
            data1, data2 = data_dict[names[0]], data_dict[names[1]]
            
            print(f"\nPairwise Comparison:")
            print("-" * 80)
            
            # Parametric test
            if paired:
                result = self.paired_ttest(data1, data2, names[0], names[1])
            else:
                # Test homogeneity
                homog = self.test_homogeneity(data1, data2, names=names)
                result = self.independent_ttest(data1, data2, names[0], names[1])
            print(f"Parametric: {result.interpretation}")
            
            # Non-parametric test
            if not paired:
                result_np = self.mann_whitney_test(data1, data2, names[0], names[1])
                print(f"Non-parametric: {result_np.interpretation}")
            
            # Bootstrap test
            bootstrap_result = self.bootstrap_hypothesis_test(data1, data2, names[0], names[1])
            print(f"Bootstrap: {bootstrap_result.interpretation}")
            
            # Effect size
            effect = self.cohens_d(data1, data2, names[0], names[1])
            print(f"Effect Size: {effect.interpretation}")
            
        elif len(data_dict) > 2:
            print(f"\nMultiple Group Comparison:")
            print("-" * 80)
            
            groups = list(data_dict.values())
            names = list(data_dict.keys())
            
            # Test homogeneity
            homog = self.test_homogeneity(*groups, names=names)
            print(f"Homogeneity: {homog.interpretation}")
            
            # ANOVA (parametric)
            anova_result = self.one_way_anova(*groups, names=names)
            print(f"ANOVA: {anova_result.interpretation}")
            
            # Kruskal-Wallis (non-parametric)
            kw_result = self.kruskal_wallis_test(*groups, names=names)
            print(f"Kruskal-Wallis: {kw_result.interpretation}")
            
            # Effect size
            effect = self.eta_squared(*groups, names=names)
            print(f"Effect Size: {effect.interpretation}")
            
            # Pairwise comparisons if ANOVA is significant
            if anova_result.significant or kw_result.significant:
                print(f"\nPost-hoc Pairwise Comparisons:")
                print("-" * 80)
                for i, name1 in enumerate(names):
                    for name2 in names[i+1:]:
                        result = self.mann_whitney_test(
                            data_dict[name1], data_dict[name2], name1, name2
                        )
                        effect = self.cohens_d(
                            data_dict[name1], data_dict[name2], name1, name2
                        )
                        print(f"{name1} vs {name2}: {result.interpretation}, {effect.interpretation}")
        
        return comparison_results
    
    def save_results(self, output_dir: Path, prefix: str = "analysis"):
        """
        Save analysis results to JSON and text files
        
        Args:
            output_dir: Directory to save results
            prefix: Prefix for output files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        json_file = output_dir / f"{prefix}_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nJSON results saved to: {json_file}")
        
        # Save text summary
        text_file = output_dir / f"{prefix}_{timestamp}_summary.txt"
        with open(text_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("STATISTICAL ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Analysis Date: {self.results['metadata']['analysis_date']}\n")
            f.write(f"Significance Level (α): {self.results['metadata']['alpha']}\n")
            f.write(f"Confidence Level: {self.results['metadata']['confidence_level']}\n")
            f.write(f"Bootstrap Samples: {self.results['metadata']['n_bootstrap']}\n\n")
            
            # Summary statistics
            if self.results['summary_statistics']:
                f.write("SUMMARY STATISTICS\n")
                f.write("-" * 80 + "\n")
                for name, stats in self.results['summary_statistics'].items():
                    f.write(f"\n{name}:\n")
                    f.write(f"  N: {stats['count']}\n")
                    f.write(f"  Mean ± SD: {stats['mean']:.4f} ± {stats['std']:.4f}\n")
                    f.write(f"  Median: {stats['median']:.4f}\n")
                    f.write(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]\n")
                    f.write(f"  IQR: [{stats['q25']:.4f}, {stats['q75']:.4f}]\n")
                f.write("\n")
            
            # Hypothesis tests
            if self.results['hypothesis_tests']:
                f.write("\nHYPOTHESIS TESTS\n")
                f.write("-" * 80 + "\n")
                for name, test in self.results['hypothesis_tests'].items():
                    f.write(f"\n{name}:\n")
                    f.write(f"  {test['interpretation']}\n")
                f.write("\n")
            
            # ANOVA tests
            if self.results['anova_tests']:
                f.write("\nANOVA TESTS\n")
                f.write("-" * 80 + "\n")
                for name, test in self.results['anova_tests'].items():
                    f.write(f"\n{name}:\n")
                    f.write(f"  {test['interpretation']}\n")
                f.write("\n")
            
            # Effect sizes
            if self.results['effect_sizes']:
                f.write("\nEFFECT SIZES\n")
                f.write("-" * 80 + "\n")
                for name, effect in self.results['effect_sizes'].items():
                    f.write(f"\n{name}:\n")
                    f.write(f"  {effect['interpretation']}\n")
                f.write("\n")
            
            # Confidence intervals
            if self.results['confidence_intervals']:
                f.write("\nCONFIDENCE INTERVALS\n")
                f.write("-" * 80 + "\n")
                for name, ci in self.results['confidence_intervals'].items():
                    f.write(f"\n{name}:\n")
                    f.write(f"  Mean: {ci['mean']:.4f}\n")
                    f.write(f"  {int(ci['confidence_level']*100)}% CI: [{ci['lower']:.4f}, {ci['upper']:.4f}]\n")
                f.write("\n")
        
        print(f"Text summary saved to: {text_file}")


def load_experimental_data(data_file: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Load experimental data from JSON file
    
    Expected format:
    {
        "algorithm_name": {
            "latency": [values],
            "energy": [values],
            "stability": [values]
        },
        ...
    }
    
    Args:
        data_file: Path to JSON data file
        
    Returns:
        Dictionary mapping algorithm names to metric arrays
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
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description="Comprehensive Statistical Analysis for EdgeRegRL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze results from JSON file
  python analyze_results.py --input results.json --output analysis/
  
  # Use custom significance level and bootstrap samples
  python analyze_results.py --input results.json --alpha 0.01 --bootstrap 20000
  
  # Specify metrics to analyze
  python analyze_results.py --input results.json --metrics latency energy
        """
    )
    
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Input JSON file with experimental data')
    parser.add_argument('--output', '-o', type=str, default='analysis_results',
                       help='Output directory for results (default: analysis_results)')
    parser.add_argument('--alpha', type=float, default=0.05,
                       help='Significance level for hypothesis tests (default: 0.05)')
    parser.add_argument('--confidence', type=float, default=0.95,
                       help='Confidence level for intervals (default: 0.95)')
    parser.add_argument('--bootstrap', type=int, default=10000,
                       help='Number of bootstrap samples (default: 10000)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--metrics', nargs='+', default=None,
                       help='Specific metrics to analyze (default: all)')
    parser.add_argument('--paired', action='store_true',
                       help='Use paired tests (assumes paired experimental design)')
    parser.add_argument('--prefix', type=str, default='analysis',
                       help='Prefix for output files (default: analysis)')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data from: {args.input}")
    data = load_experimental_data(Path(args.input))
    
    # Get available metrics
    all_metrics = set()
    for algo_data in data.values():
        all_metrics.update(algo_data.keys())
    
    metrics_to_analyze = args.metrics if args.metrics else list(all_metrics)
    
    print(f"Algorithms: {list(data.keys())}")
    print(f"Metrics to analyze: {metrics_to_analyze}")
    
    # Initialize analyzer
    analyzer = StatisticalAnalyzer(
        alpha=args.alpha,
        confidence_level=args.confidence,
        n_bootstrap=args.bootstrap,
        random_seed=args.seed
    )
    
    # Analyze each metric
    for metric in metrics_to_analyze:
        if metric not in all_metrics:
            print(f"Warning: Metric '{metric}' not found in data, skipping...")
            continue
        
        # Extract data for this metric across all algorithms
        metric_data = {
            algo_name: algo_data[metric]
            for algo_name, algo_data in data.items()
            if metric in algo_data
        }
        
        # Perform comprehensive comparison
        analyzer.compare_algorithms(metric_data, metric, paired=args.paired)
    
    # Save results
    analyzer.save_results(Path(args.output), prefix=args.prefix)
    
    print(f"\n{'='*80}")
    print("Analysis complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
