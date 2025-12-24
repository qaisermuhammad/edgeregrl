# EdgeRegRL: Learning-Based Registry Orchestration for Edge Computing

EdgeRegRL is a **research framework for learning-based orchestration of container registries in edge computing infrastructures**.

Unlike prior approaches that rely on static placement or reactive heuristics, EdgeRegRL formulates **registry provisioning as a sequential decision-making and control problem** and studies how adaptive policies can jointly optimize latency, provisioning performance, energy usage, and system stability under highly dynamic conditions.

This repository supports **reproducible experimentation**, **baseline comparison**, and **stress-tested evaluation** of registry orchestration strategies at scale.

---

## 1. Background and Motivation

Container-based virtualization is widely adopted in edge computing due to its lightweight execution and fast deployment characteristics. However, **container registries remain a critical bottleneck** in edge environments:

- Image downloads dominate application startup time.
- Over-provisioning registries wastes scarce edge resources.
- Under-provisioning registries increases latency and deployment delays.
- Dynamic conditions (mobility, bursty workloads, failures) invalidate static policies.

Existing strategies for registry provisioning typically fall into one of the following categories:

- **Centralized registries** (low overhead, poor scalability)
- **Fully replicated or community-based registries** (high storage cost)
- **P2P-based registries** (fast provisioning, excessive resource usage)
- **Heuristic dynamic provisioning** (reactive, threshold-driven)

While these approaches improve specific metrics, they **lack adaptive decision-making** and struggle under dynamic, multi-objective constraints.

---

## 2. Key Idea: Registry Orchestration as a Control Problem

EdgeRegRL reframes registry provisioning as a **control and orchestration problem** rather than a placement heuristic.

The system models registry management as a **sequential decision process** in which the controller must decide:

- how many registries to activate,
- where to activate them,
- when to consolidate or deprovision,
- and how aggressively to replicate container images,

while respecting resource constraints and minimizing negative side effects such as instability and energy waste.

This formulation enables the use of **learning-based controllers** (e.g., reinforcement learning) that can adapt policies over time instead of relying on fixed rules.

---

## 3. What This Repository Contains

This repository includes **both baselines and learning-based methods** to ensure fair and transparent evaluation.

### 3.1 Baseline Strategies (Unmodified)

The following strategies are included **as-is**, without improvement, to preserve fairness:

- Centralized registry placement
- Community-based fully replicated registries
- P2P-based registry provisioning
- Heuristic dynamic registry provisioning (e.g., MODyn-style approaches)

> ⚠️ Baseline implementations are intentionally not optimized or enhanced.

---

### 3.2 EdgeRegRL (Learning-Based Controller)

EdgeRegRL introduces a learning-driven registry orchestration mechanism that:

- observes system state over time,
- evaluates trade-offs across multiple objectives,
- and adapts provisioning decisions dynamically.

Key design principles:
- **Explicit stability control** (avoid registry flapping)
- **Energy-aware decision-making**
- **Graceful degradation under stress**
- **Distributional performance awareness (tail latency, variance)**

---

## 4. System Model Overview

The framework assumes an edge computing infrastructure composed of:

- Base stations connected via network links
- Edge servers colocated with base stations
- Mobile users generating application workloads
- Containerized applications requiring image provisioning
- P2P cache-based container registries

Each edge server has limited:
- CPU
- RAM
- Disk
- Power budget

The controller operates over discrete time steps and interacts with a simulated environment.

---

## 5. Control and Decision Model

### 5.1 State Representation (Examples)

The controller observes a compact system state including:

- Per-server CPU, RAM, and disk utilization
- Registry placement indicators
- Cache coverage / image replication statistics
- Application latency statistics
- Provisioning backlog
- Energy or power consumption
- System stability indicators (churn, failures)

### 5.2 Actions (Examples)

Actions may include:

- Activating or deactivating registries on selected servers
- Adjusting registry budget limits
- Modulating replication aggressiveness

The framework supports both:
- flat decision models, and
- hierarchical control (global budget + local placement)

---

### 5.3 Objectives and Trade-offs

EdgeRegRL explicitly studies trade-offs among:

- Application latency
- Image provisioning time
- Registry resource overhead
- Energy / power consumption
- System stability (avoid excessive reconfiguration)
- Fault recovery behavior

Unlike heuristic methods, these trade-offs are **learned and adapted over time**.

---

## 6. Stress Testing and Robustness

A key focus of EdgeRegRL is **robustness**, not average-case performance.

The framework supports stress testing under:

- High user mobility
- Bursty deployment requests
- Infrastructure failures (registry crashes, server outages)
- Network degradation
- Power budget constraints

Evaluation emphasizes:
- tail latency (P95 / P99),
- stability under shock,
- recovery behavior,
- and graceful degradation.

---

## 7. Implementation and Dependencies

The project is implemented in **Python 3.10+** and uses **Poetry** for dependency management.

### 7.1 Install Dependencies

```sh
poetry install
```

### 7.2 Generate Datasets

```sh
sh create_datasets.sh
```

### 7.3 Run Baseline Experiments

```sh
poetry run python run_experiments.py
```

### 7.4 Train the EdgeRegRL Policy

```sh
poetry run python train_edge_reg_rl.py --dataset datasets/p2p\;nodes\=100.json --episodes 2 --max-steps 600 --log-dir logs/edge_regrl --save-path checkpoints/edge_regrl.pt
```

### 7.5 Evaluate a Trained Policy

```sh
poetry run python eval_edge_reg_rl.py --dataset datasets/p2p\;nodes\=100.json --checkpoint checkpoints/edge_regrl.pt --episodes 1
```

### 7.6 Visualize Training Metrics

After running `train_edge_reg_rl.py`, convert the generated CSV logs into latency/energy plots:

```sh
poetry run python analysis/plot_metrics.py --metrics logs/edge_regrl/metrics.csv --output plots/
```

This script emits PNG files for latency, provisioning time, registry count stability, and power usage comparisons.
