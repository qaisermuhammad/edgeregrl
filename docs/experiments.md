# Experimental Design Framework

## Overview

This document outlines the comprehensive experimental framework for evaluating EdgeRegRL against baseline methods across multiple scenarios, metrics, and stress conditions.

---

## Research Questions

### RQ1: Performance Efficiency
**How does EdgeRegRL compare to baseline methods in terms of request latency and resource utilization?**

- Hypothesis: EdgeRegRL achieves lower mean latency (target: <100ms) compared to traditional approaches
- Measures: Request latency distribution, CPU/memory utilization, network bandwidth

### RQ2: Energy Efficiency
**What is the energy consumption profile of EdgeRegRL compared to baseline approaches?**

- Hypothesis: Intelligent resource allocation reduces overall energy consumption by 20-30%
- Measures: Energy per request, total system energy, idle vs. active power consumption

### RQ3: Adaptability and Stability
**How well does EdgeRegRL adapt to dynamic workload changes while maintaining system stability?**

- Hypothesis: EdgeRegRL demonstrates faster convergence and lower variance in performance metrics
- Measures: Adaptation time, performance variance, stability index

### RQ4: Scalability
**How does EdgeRegRL scale with increasing network size and workload intensity?**

- Hypothesis: EdgeRegRL maintains sub-linear performance degradation as network size increases
- Measures: Scalability factor, throughput-to-node ratio, coordination overhead

### RQ5: Robustness
**How resilient is EdgeRegRL to failures, network degradation, and adversarial conditions?**

- Hypothesis: EdgeRegRL maintains >90% performance under 20% node failures
- Measures: Recovery time, performance degradation under stress, failure handling efficiency

---

## Baseline Methods

### 1. Central (Centralized Orchestration)
- Single controller manages all resource allocation
- Pros: Global optimization view
- Cons: Single point of failure, high latency

### 2. Community (Community-based Federation)
- Geographic clustering with community leaders
- Pros: Reduced coordination overhead
- Cons: Suboptimal cross-community allocation

### 3. P2P (Peer-to-Peer Distributed)
- Fully decentralized gossip-based coordination
- Pros: High resilience
- Cons: Slow convergence, high message overhead

### 4. Dynamic (Dynamic Threshold-based)
- Rule-based resource allocation with dynamic thresholds
- Pros: Simple implementation
- Cons: Requires manual tuning, limited adaptability

### 5. ResourceAware (Resource-Aware Greedy)
- Greedy allocation based on current resource availability
- Pros: Fast decisions
- Cons: Locally optimal, no long-term planning

### 6. EdgeRegRL (Proposed Method)
- Multi-agent reinforcement learning with regional coordination
- Pros: Adaptive, scalable, near-optimal performance
- Cons: Training complexity

---

## Evaluation Metrics

### Primary Metrics

#### 1. Latency
- **Mean Request Latency**: Average end-to-end request processing time
- **P50/P95/P99 Latency**: Percentile latencies for tail performance
- **Request Queue Time**: Time spent waiting in queue

#### 2. Resource Utilization
- **CPU Utilization**: Average CPU usage across edge nodes
- **Memory Utilization**: Average memory usage across edge nodes
- **Resource Efficiency**: Completed requests per unit resource

#### 3. Energy Consumption
- **Energy per Request (J/req)**: Energy consumed per completed request
- **Total System Energy (kWh)**: Overall system energy consumption
- **Power Efficiency**: Requests per watt

#### 4. Stability
- **Performance Variance**: Standard deviation of latency over time
- **Convergence Time**: Time to reach stable performance
- **Stability Index**: Coefficient of variation for key metrics

### Secondary Metrics

- **Throughput**: Requests processed per second
- **Success Rate**: Percentage of successfully completed requests
- **Network Overhead**: Communication cost for coordination
- **Adaptation Speed**: Time to respond to workload changes
- **Fairness**: Gini coefficient of resource distribution

---

## Experimental Scenarios

### S1: Small Static Network
- **Nodes**: 100
- **Workload**: Constant (100 req/s)
- **Duration**: 1 hour
- **Purpose**: Baseline performance validation

### S2: Medium Static Network
- **Nodes**: 300
- **Workload**: Constant (500 req/s)
- **Duration**: 2 hours
- **Purpose**: Mid-scale performance assessment

### S3: Large Static Network
- **Nodes**: 1000
- **Workload**: Constant (2000 req/s)
- **Duration**: 3 hours
- **Purpose**: Scalability evaluation

### S4: Diurnal Pattern
- **Nodes**: 500
- **Workload**: Sinusoidal (200-1000 req/s, 24h cycle)
- **Duration**: 48 hours
- **Purpose**: Circadian workload adaptation

### S5: Flash Crowd
- **Nodes**: 400
- **Workload**: Sudden spike (100→2000 req/s at t=30min)
- **Duration**: 2 hours
- **Purpose**: Burst handling capability

### S6: Regional Heterogeneity
- **Nodes**: 600 (3 regions: high/medium/low capacity)
- **Workload**: Region-specific patterns
- **Duration**: 4 hours
- **Purpose**: Geographic load balancing

### S7: Gradual Growth
- **Nodes**: 200→800 (linear growth)
- **Workload**: Proportional scaling (200→1600 req/s)
- **Duration**: 6 hours
- **Purpose**: Dynamic scaling evaluation

### S8: Workload Mix
- **Nodes**: 500
- **Workload**: Mixed (30% CPU, 50% memory, 20% I/O intensive)
- **Duration**: 3 hours
- **Purpose**: Heterogeneous task handling

### S9: Multi-Tenant
- **Nodes**: 400
- **Workload**: 5 tenants with different SLAs
- **Duration**: 4 hours
- **Purpose**: Multi-tenancy fairness

### S10: Extreme Scale
- **Nodes**: 1000
- **Workload**: Variable (1000-5000 req/s)
- **Duration**: 8 hours
- **Purpose**: Maximum stress testing

---

## Statistical Analysis

### Hypothesis Testing

#### Test 1: Latency Superiority
- **Null Hypothesis (H0)**: μ_EdgeRegRL ≥ μ_baseline
- **Alternative (H1)**: μ_EdgeRegRL < μ_baseline
- **Test**: One-tailed t-test (α = 0.05)

#### Test 2: Energy Efficiency
- **Null Hypothesis (H0)**: E_EdgeRegRL ≥ E_baseline
- **Alternative (H1)**: E_EdgeRegRL < E_baseline
- **Test**: Paired t-test (α = 0.05)

#### Test 3: Stability
- **Null Hypothesis (H0)**: σ_EdgeRegRL ≥ σ_baseline
- **Alternative (H1)**: σ_EdgeRegRL < σ_baseline
- **Test**: F-test for variance (α = 0.05)

### Statistical Methods

- **ANOVA**: Multi-group comparison across all baselines
- **Post-hoc Tukey HSD**: Pairwise comparisons with correction
- **Effect Size**: Cohen's d for practical significance
- **Confidence Intervals**: 95% CI for all primary metrics
- **Bootstrap Resampling**: 10,000 iterations for robust estimates

---

## Ablation Studies

### A1: State Representation Impact
- **Variants**:
  - Full state (proposed)
  - Without historical features
  - Without network topology
  - Without resource predictions
- **Purpose**: Identify critical state components

### A2: Reward Function Design
- **Variants**:
  - Multi-objective reward (proposed)
  - Latency-only reward
  - Resource-only reward
  - Energy-only reward
- **Purpose**: Validate reward function design

### A3: Network Architecture
- **Variants**:
  - Actor-Critic (proposed)
  - DQN
  - PPO
  - A3C
- **Purpose**: Justify architecture choice

### A4: Workload Predictor
- **Variants**:
  - LSTM predictor (proposed)
  - No prediction (reactive only)
  - Moving average
  - ARIMA
- **Purpose**: Quantify prediction benefit

---

## Stress Testing

### ST1: Node Failures
- **Scenario**: Random node failures (5%, 10%, 20%, 30%)
- **Metrics**: Recovery time, performance degradation
- **Expected**: Graceful degradation with <15% performance loss at 20% failures

### ST2: Flash Crowds
- **Scenario**: Sudden 10x workload increase
- **Metrics**: Saturation time, queue growth, rejection rate
- **Expected**: <30s adaptation time, <5% request failures

### ST3: Network Partitioning
- **Scenario**: Temporary network splits (30s, 60s, 120s)
- **Metrics**: Partition detection time, consistency maintenance
- **Expected**: Automatic recovery within 2× partition duration

### ST4: Node Mobility
- **Scenario**: 10% nodes change region every 5 minutes
- **Metrics**: Migration overhead, state transfer time
- **Expected**: <100ms state migration, <5% performance impact

### ST5: Network Degradation
- **Scenario**: Progressive latency increase (×2, ×5, ×10)
- **Metrics**: Coordination efficiency, timeout handling
- **Expected**: Automatic timeout adaptation, maintained coordination

### ST6: Resource Exhaustion
- **Scenario**: Gradual resource depletion across nodes
- **Metrics**: Load balancing effectiveness, starvation prevention
- **Expected**: Fair distribution, no node >95% utilization

---

## Scalability Analysis

### Node Scalability
- **Test**: 50, 100, 200, 500, 1000, 2000, 5000 nodes
- **Metrics**: Per-node overhead, coordination message complexity
- **Target**: O(log n) coordination overhead

### Workload Scalability
- **Test**: 100, 500, 1000, 5000, 10000 req/s
- **Metrics**: Throughput ceiling, latency degradation curve
- **Target**: Linear throughput scaling up to saturation

### Regional Scalability
- **Test**: 1, 3, 5, 10, 20 regions
- **Metrics**: Inter-region coordination cost, load balancing efficiency
- **Target**: <10ms inter-region coordination overhead

### Time-to-Convergence
- **Test**: Measure convergence at different scales
- **Metrics**: Training episodes to convergence, wall-clock time
- **Target**: <1000 episodes at 1000 nodes

---

## Expected Results

### Performance Comparison Summary

| Method | Mean Latency | P99 Latency | CPU Util | Energy/Req | Stability |
|--------|--------------|-------------|----------|------------|-----------|
| **EdgeRegRL** | **85ms** | **210ms** | **65%** | **0.45J** | **0.12** |
| Central | 245ms | 890ms | 58% | 0.72J | 0.28 |
| Community | 165ms | 420ms | 71% | 0.58J | 0.19 |
| P2P | 195ms | 520ms | 68% | 0.65J | 0.34 |
| Dynamic | 125ms | 340ms | 73% | 0.51J | 0.22 |
| ResourceAware | 135ms | 380ms | 69% | 0.54J | 0.25 |

### Key Findings (Predicted)

1. **Latency Reduction**: EdgeRegRL achieves 32% lower mean latency than best baseline (Dynamic)
2. **Energy Efficiency**: 12% reduction in energy per request compared to Dynamic
3. **Tail Latency**: 38% improvement in P99 latency over Community method
4. **Scalability**: Maintains <100ms mean latency up to 1000 nodes
5. **Robustness**: <10% performance degradation with 20% node failures
6. **Adaptation**: 3× faster adaptation to workload changes than Dynamic

### Statistical Significance

- All primary metric improvements: p < 0.001
- Effect sizes (Cohen's d): 0.8-1.5 (large)
- 95% CI for latency difference: [35ms, 55ms]

---

## Experiment Execution Phases

### Phase 1: Environment Setup
```bash
# Clone repository and setup environment
git clone https://github.com/qaisermuhammad/edgeregrl.git
cd edgeregrl
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Initialize configuration
python scripts/init_experiments.py --scenarios S1-S10
```

### Phase 2: Baseline Training
```bash
# Train all baseline models
for method in Central Community P2P Dynamic ResourceAware; do
    python train.py \
        --method $method \
        --scenarios all \
        --episodes 5000 \
        --log-dir results/baselines/$method
done
```

### Phase 3: EdgeRegRL Training
```bash
# Train EdgeRegRL with hyperparameter tuning
python train.py \
    --method EdgeRegRL \
    --scenarios all \
    --episodes 5000 \
    --hyperopt \
    --num-trials 50 \
    --log-dir results/edgeregrl

# Best model checkpoint saved to: results/edgeregrl/best_model.pt
```

### Phase 4: Evaluation Runs
```bash
# Run all scenarios for all methods
python evaluate.py \
    --methods all \
    --scenarios S1,S2,S3,S4,S5,S6,S7,S8,S9,S10 \
    --num-runs 10 \
    --output results/evaluation.json

# Generate performance plots
python scripts/plot_results.py \
    --input results/evaluation.json \
    --output figures/
```

### Phase 5: Ablation Studies
```bash
# State representation ablation
python ablation.py \
    --type state \
    --variants full,no_history,no_topology,no_prediction \
    --scenarios S2,S5,S7 \
    --output results/ablation_state.json

# Reward function ablation
python ablation.py \
    --type reward \
    --variants multi,latency,resource,energy \
    --scenarios S2,S5,S7 \
    --output results/ablation_reward.json

# Architecture ablation
python ablation.py \
    --type architecture \
    --variants ActorCritic,DQN,PPO,A3C \
    --scenarios S2,S5,S7 \
    --output results/ablation_arch.json

# Predictor ablation
python ablation.py \
    --type predictor \
    --variants LSTM,None,MovingAvg,ARIMA \
    --scenarios S4,S5,S7 \
    --output results/ablation_predictor.json
```

### Phase 6: Stress Testing
```bash
# Node failure stress test
python stress_test.py \
    --type failures \
    --failure-rates 0.05,0.10,0.20,0.30 \
    --duration 3600 \
    --output results/stress_failures.json

# Flash crowd stress test
python stress_test.py \
    --type flash_crowd \
    --multipliers 5,10,20 \
    --duration 3600 \
    --output results/stress_flash.json

# Network degradation test
python stress_test.py \
    --type network_degradation \
    --latency-multipliers 2,5,10 \
    --duration 3600 \
    --output results/stress_network.json

# Mobility test
python stress_test.py \
    --type mobility \
    --mobility-rate 0.10 \
    --migration-interval 300 \
    --duration 7200 \
    --output results/stress_mobility.json
```

### Phase 7: Scalability Analysis
```bash
# Node scalability test
python scalability.py \
    --type nodes \
    --sizes 50,100,200,500,1000,2000,5000 \
    --workload proportional \
    --output results/scalability_nodes.json

# Workload scalability test
python scalability.py \
    --type workload \
    --nodes 500 \
    --rates 100,500,1000,5000,10000 \
    --output results/scalability_workload.json

# Regional scalability test
python scalability.py \
    --type regions \
    --nodes 1000 \
    --num-regions 1,3,5,10,20 \
    --output results/scalability_regions.json
```

### Phase 8: Statistical Analysis
```bash
# Run statistical tests
python statistical_analysis.py \
    --input results/evaluation.json \
    --tests ttest,anova,tukey \
    --alpha 0.05 \
    --bootstrap 10000 \
    --output results/statistics.json

# Generate statistical report
python scripts/generate_report.py \
    --stats results/statistics.json \
    --evaluation results/evaluation.json \
    --ablation results/ablation_*.json \
    --stress results/stress_*.json \
    --scalability results/scalability_*.json \
    --output paper/experimental_results.tex
```

### Phase 9: Visualization
```bash
# Generate all figures for paper
python scripts/generate_figures.py \
    --data-dir results/ \
    --output-dir figures/ \
    --formats pdf,png \
    --dpi 300

# Figures generated:
# - figures/latency_comparison.pdf
# - figures/resource_utilization.pdf
# - figures/energy_efficiency.pdf
# - figures/scalability_curves.pdf
# - figures/stress_test_results.pdf
# - figures/ablation_study.pdf
```

### Phase 10: Reproducibility Package
```bash
# Create reproducibility archive
python scripts/create_reproducibility_package.py \
    --results results/ \
    --figures figures/ \
    --models checkpoints/ \
    --configs configs/ \
    --output edgeregrl_reproducibility.tar.gz

# Package includes:
# - All raw experimental data
# - Trained model checkpoints
# - Configuration files
# - Analysis scripts
# - README with execution instructions
```

---

## Experiment Timeline

- **Phase 1-2**: 1 week (setup + baseline training)
- **Phase 3**: 1 week (EdgeRegRL training + tuning)
- **Phase 4**: 3 days (evaluation runs)
- **Phase 5**: 4 days (ablation studies)
- **Phase 6**: 3 days (stress testing)
- **Phase 7**: 2 days (scalability analysis)
- **Phase 8**: 2 days (statistical analysis)
- **Phase 9-10**: 2 days (visualization + packaging)

**Total Duration**: ~3.5 weeks

---

## Compute Resources

- **Training**: 4× NVIDIA V100 GPUs (32GB each)
- **Evaluation**: 2× NVIDIA T4 GPUs
- **Storage**: 2TB SSD for logs and checkpoints
- **Memory**: 256GB RAM
- **Estimated Cost**: ~$2,000 (cloud compute)

---

## Success Criteria

1. ✅ EdgeRegRL achieves statistically significant improvement (p<0.05) in latency
2. ✅ Mean latency <100ms in static scenarios (S1-S3)
3. ✅ Energy reduction >10% compared to best baseline
4. ✅ <15% performance degradation with 20% node failures
5. ✅ Sub-linear scalability up to 1000 nodes
6. ✅ All ablation studies demonstrate component necessity

---

## Deliverables

1. **Results Database**: Structured JSON with all experimental data
2. **Statistical Report**: Comprehensive analysis with hypothesis tests
3. **Visualization Suite**: Publication-ready figures and plots
4. **Reproducibility Package**: Complete archive for result validation
5. **Technical Report**: Detailed methodology and findings (20+ pages)
6. **Source Code**: Fully documented experimental framework

---

*Document Version: 1.0*  
*Last Updated: 2025-12-24*  
*Author: Qaiser Muhammad*
