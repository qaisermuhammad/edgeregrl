# EdgeRegRL Architecture Documentation

## Overview

EdgeRegRL implements a Hierarchical Proximal Policy Optimization (PPO) algorithm for intelligent edge computing resource allocation. This document provides detailed specifications of the neural network architectures, reward function design, and algorithmic implementation.

---

## Table of Contents

1. [System Architecture](#system-architecture)
2. [Neural Network Specifications](#neural-network-specifications)
3. [Hierarchical PPO Algorithm](#hierarchical-ppo-algorithm)
4. [Reward Function Design](#reward-function-design)
5. [State and Action Spaces](#state-and-action-spaces)
6. [Implementation Details](#implementation-details)

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Edge Computing Environment                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │  Device  │  │  Device  │  │  Device  │              │
│  │    1     │  │    2     │  │    N     │              │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘              │
│       │             │             │                      │
│       └─────────────┼─────────────┘                      │
│                     │                                    │
│              ┌──────▼──────┐                             │
│              │   Edge Node  │                            │
│              │  (Resources) │                            │
│              └──────┬───────┘                            │
└─────────────────────┼────────────────────────────────────┘
                      │
              ┌───────▼────────┐
              │  Hierarchical  │
              │   PPO Agent    │
              │                │
              │  ┌──────────┐  │
              │  │ High-Level│ │
              │  │  Policy  │  │
              │  └─────┬────┘  │
              │        │        │
              │  ┌─────▼────┐  │
              │  │ Low-Level│  │
              │  │  Policy  │  │
              │  └──────────┘  │
              └────────────────┘
```

### Component Interaction

1. **Environment**: Simulates edge computing infrastructure with resource constraints
2. **High-Level Policy**: Makes strategic decisions about resource allocation strategies
3. **Low-Level Policy**: Executes tactical resource allocation for individual requests
4. **Reward System**: Evaluates performance based on multiple objectives

---

## Neural Network Specifications

### High-Level Policy Network

The high-level policy operates on aggregated system state and determines strategic resource allocation policies.

#### Architecture

```python
High-Level Actor Network:
┌───────────────────��─────────────────┐
│ Input Layer: state_dim              │
│   - System utilization metrics      │
│   - Aggregated workload statistics  │
│   - Historical performance          │
├─────────────────────────────────────┤
│ Hidden Layer 1: 512 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
│   - Dropout: 0.1                    │
├─────────────────────────────────────┤
│ Hidden Layer 2: 256 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
│   - Dropout: 0.1                    │
├─────────────────────────────────────┤
│ Hidden Layer 3: 128 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
├─────────────────────────────────────┤
│ Output Layer: action_dim            │
│   - Activation: Tanh                │
│   - Action scaling layer            │
└─────────────────────────────────────┘

High-Level Critic Network:
┌─────────────────────────────────────┐
│ Input Layer: state_dim              │
├─────────────────────────────────────┤
│ Hidden Layer 1: 512 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
├─────────────────────────────────────┤
│ Hidden Layer 2: 256 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
├─────────────────────────────────────┤
│ Hidden Layer 3: 128 units           │
│   - Activation: ReLU                │
├─────────────────────────────────────┤
│ Output Layer: 1 unit                │
│   - Activation: Linear              │
│   - Value estimate                  │
└───────────────────���─────────────────┘
```

### Low-Level Policy Network

The low-level policy handles individual resource allocation decisions for incoming requests.

#### Architecture

```python
Low-Level Actor Network:
┌─────────────────────────────────────┐
│ Input Layer: state_dim + context    │
│   - Request characteristics         │
│   - Current resource availability   │
│   - High-level policy guidance      │
├─────────────────────────────────────┤
│ Hidden Layer 1: 256 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
│   - Dropout: 0.1                    │
├─────────────────────────────────────┤
│ Hidden Layer 2: 128 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
├─────────────────────────────────────┤
│ Hidden Layer 3: 64 units            │
│   - Activation: ReLU                │
├─────────────────────────────────────┤
│ Output Layer: action_dim            │
│   - Activation: Softmax/Tanh        │
│   - Resource allocation vector      │
└─────────────────────────────────────┘

Low-Level Critic Network:
┌─────────────────────────────────────┐
│ Input Layer: state_dim + context    │
├─────────────────────────────────────┤
│ Hidden Layer 1: 256 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
├─────────────────────────────────────┤
│ Hidden Layer 2: 128 units           │
│   - Activation: ReLU                │
│   - Layer Norm                      │
├─────────────────────────────────────┤
│ Hidden Layer 3: 64 units            │
│   - Activation: ReLU                │
├─────────────────────────────────────┤
│ Output Layer: 1 unit                │
│   - Activation: Linear              │
│   - Value estimate                  │
└─────────────────────────────────────┘
```

### Network Hyperparameters

```python
HIGH_LEVEL_PARAMS = {
    'hidden_sizes': [512, 256, 128],
    'activation': 'relu',
    'learning_rate': 3e-4,
    'optimizer': 'Adam',
    'weight_decay': 1e-5,
    'gradient_clip': 0.5
}

LOW_LEVEL_PARAMS = {
    'hidden_sizes': [256, 128, 64],
    'activation': 'relu',
    'learning_rate': 3e-4,
    'optimizer': 'Adam',
    'weight_decay': 1e-5,
    'gradient_clip': 0.5
}
```

---

## Hierarchical PPO Algorithm

### Algorithm Overview

The Hierarchical PPO algorithm consists of two levels of decision-making:

1. **High-Level Policy (π_H)**: Strategic resource management
2. **Low-Level Policy (π_L)**: Tactical resource allocation

### Pseudo-Code

```python
Algorithm: Hierarchical PPO for Edge Resource Allocation

Input: 
    - Environment env
    - High-level policy π_H(a_H | s; θ_H)
    - Low-level policy π_L(a_L | s, a_H; θ_L)
    - Hyperparameters: γ, λ, ε, K_epochs

Output: Trained policies π_H and π_L

Initialize:
    θ_H ← random weights for high-level policy
    θ_L ← random weights for low-level policy
    D_H ← empty replay buffer for high-level
    D_L ← empty replay buffer for low-level

for episode = 1 to N_episodes do:
    s_0 ← env.reset()
    t ← 0
    episode_reward ← 0
    
    // High-level decision phase
    for step_H = 1 to H_horizon do:
        // Sample high-level action
        a_H ← π_H(s_t; θ_H)
        context ← encode(a_H)  // Strategic context
        
        // Low-level execution phase
        for step_L = 1 to L_horizon do:
            // Sample low-level action conditioned on high-level
            a_L ← π_L(s_t, context; θ_L)
            
            // Execute action in environment
            s_{t+1}, r_t, done, info ← env.step(a_L)
            
            // Store transition for low-level
            D_L.store((s_t, a_L, r_t, s_{t+1}, context))
            
            s_t ← s_{t+1}
            episode_reward += r_t
            t += 1
            
            if done:
                break
        
        // Compute high-level reward (aggregated)
        r_H ← aggregate_rewards(D_L, step_H)
        D_H.store((s_t, a_H, r_H, s_{t+1}))
        
        if done:
            break
    
    // Update policies every N episodes
    if episode % update_interval == 0:
        // Update low-level policy
        for epoch in range(K_epochs):
            batch_L ← D_L.sample_batch()
            θ_L ← update_low_level_policy(batch_L, θ_L)
        
        // Update high-level policy
        for epoch in range(K_epochs):
            batch_H ← D_H.sample_batch()
            θ_H ← update_high_level_policy(batch_H, θ_H)
        
        // Clear buffers
        D_H.clear()
        D_L.clear()

return π_H, π_L

# ─────────────────────────────────────────────
# Low-Level Policy Update
# ─────────────────────────────────────────────

function update_low_level_policy(batch, θ_L):
    states, actions, rewards, next_states, contexts = batch
    
    // Compute advantages using GAE
    values ← V_L(states, contexts; θ_L)
    next_values ← V_L(next_states, contexts; θ_L)
    
    advantages ← compute_gae(rewards, values, next_values, γ, λ)
    returns ← advantages + values
    
    // Normalize advantages
    advantages ← (advantages - mean(advantages)) / (std(advantages) + 1e-8)
    
    // Compute old policy log probabilities
    old_log_probs ← log π_L(actions | states, contexts; θ_L_old)
    
    // PPO objective
    for step in range(gradient_steps):
        // Current policy log probabilities
        log_probs ← log π_L(actions | states, contexts; θ_L)
        
        // Importance sampling ratio
        ratio ← exp(log_probs - old_log_probs)
        
        // Clipped surrogate objective
        surr1 ← ratio * advantages
        surr2 ← clip(ratio, 1-ε, 1+ε) * advantages
        policy_loss ← -mean(min(surr1, surr2))
        
        // Value function loss
        value_pred ← V_L(states, contexts; θ_L)
        value_loss ← mean((returns - value_pred)²)
        
        // Entropy bonus for exploration
        entropy ← -mean(π_L * log π_L)
        
        // Total loss
        loss ← policy_loss + c_1 * value_loss - c_2 * entropy
        
        // Gradient descent
        θ_L ← θ_L - α_L * ∇_θ_L loss
    
    return θ_L

# ─────────────────────────────────────────────
# High-Level Policy Update
# ─────────────────────────────────────────────

function update_high_level_policy(batch, θ_H):
    states, actions, rewards, next_states = batch
    
    // Compute advantages using GAE
    values ← V_H(states; θ_H)
    next_values ← V_H(next_states; θ_H)
    
    advantages ← compute_gae(rewards, values, next_values, γ, λ)
    returns ← advantages + values
    
    // Normalize advantages
    advantages ← (advantages - mean(advantages)) / (std(advantages) + 1e-8)
    
    // Compute old policy log probabilities
    old_log_probs ← log π_H(actions | states; θ_H_old)
    
    // PPO objective
    for step in range(gradient_steps):
        log_probs ← log π_H(actions | states; θ_H)
        ratio ← exp(log_probs - old_log_probs)
        
        surr1 ← ratio * advantages
        surr2 ← clip(ratio, 1-ε, 1+ε) * advantages
        policy_loss ← -mean(min(surr1, surr2))
        
        value_pred ← V_H(states; θ_H)
        value_loss ← mean((returns - value_pred)²)
        
        entropy ← -mean(π_H * log π_H)
        
        loss ← policy_loss + c_1 * value_loss - c_2 * entropy
        
        θ_H ← θ_H - α_H * ∇_θ_H loss
    
    return θ_H

# ─────────────────────────────────────────────
# Generalized Advantage Estimation (GAE)
# ─────────────────────────────────────────────

function compute_gae(rewards, values, next_values, γ, λ):
    T ← length(rewards)
    advantages ← zeros(T)
    gae ← 0
    
    for t = T-1 down to 0:
        δ_t ← rewards[t] + γ * next_values[t] - values[t]
        gae ← δ_t + γ * λ * gae
        advantages[t] ← gae
    
    return advantages
```

### PPO Hyperparameters

```python
PPO_CONFIG = {
    'gamma': 0.99,              # Discount factor
    'lambda_gae': 0.95,         # GAE parameter
    'epsilon_clip': 0.2,        # PPO clipping parameter
    'k_epochs': 10,             # Optimization epochs
    'c1_value_loss': 0.5,       # Value loss coefficient
    'c2_entropy': 0.01,         # Entropy coefficient
    'batch_size': 64,           # Mini-batch size
    'buffer_size': 2048,        # Rollout buffer size
    'update_interval': 5,       # Episodes between updates
    'h_horizon': 10,            # High-level horizon
    'l_horizon': 50,            # Low-level horizon
}
```

---

## Reward Function Design

### Multi-Objective Reward Function

The reward function balances multiple objectives for effective edge resource allocation:

```python
R(s, a, s') = w_1 * R_latency + w_2 * R_utilization + 
              w_3 * R_energy + w_4 * R_qos - w_5 * R_penalty
```

### Component Rewards

#### 1. Latency Reward (R_latency)

Encourages minimizing end-to-end latency for task completion.

```python
R_latency = -α * (latency_current / latency_max)

where:
    latency_current = processing_time + queueing_time + transmission_time
    latency_max = deadline or maximum acceptable latency
    α = latency importance factor (default: 1.0)
```

#### 2. Resource Utilization Reward (R_utilization)

Promotes efficient use of edge resources (CPU, memory, bandwidth).

```python
R_utilization = β * (1 - |utilization_target - utilization_actual|)

where:
    utilization_target = 0.75  # Target 75% utilization
    utilization_actual = mean([cpu_util, memory_util, bandwidth_util])
    β = utilization importance factor (default: 0.5)
```

#### 3. Energy Efficiency Reward (R_energy)

Incentivizes energy-efficient resource allocation.

```python
R_energy = -γ * (energy_consumed / energy_budget)

where:
    energy_consumed = Σ(power_i * time_i) for all resources
    energy_budget = maximum acceptable energy consumption
    γ = energy importance factor (default: 0.3)
```

#### 4. Quality of Service Reward (R_qos)

Rewards meeting QoS requirements (SLA compliance).

```python
R_qos = δ * qos_score

where:
    qos_score = Σ(task_meets_sla) / total_tasks
    task_meets_sla = 1 if latency < deadline else 0
    δ = QoS importance factor (default: 1.5)
```

#### 5. Penalty Terms (R_penalty)

Penalizes violations and inefficiencies.

```python
R_penalty = penalty_deadline + penalty_resource + penalty_drop

penalty_deadline = ζ * count(deadline_violations)
penalty_resource = ξ * count(resource_overflows)
penalty_drop = η * count(dropped_tasks)

where:
    ζ = deadline violation penalty (default: 2.0)
    ξ = resource overflow penalty (default: 1.5)
    η = task drop penalty (default: 3.0)
```

### Reward Weights

```python
REWARD_WEIGHTS = {
    'w1_latency': 1.0,
    'w2_utilization': 0.5,
    'w3_energy': 0.3,
    'w4_qos': 1.5,
    'w5_penalty': 1.0
}
```

### Shaped Reward for Training Stability

To improve learning stability, we use reward shaping:

```python
def compute_shaped_reward(state, action, next_state, info):
    # Base reward components
    r_lat = compute_latency_reward(info)
    r_util = compute_utilization_reward(state, next_state)
    r_energy = compute_energy_reward(info)
    r_qos = compute_qos_reward(info)
    r_pen = compute_penalties(info)
    
    # Combine rewards
    raw_reward = (REWARD_WEIGHTS['w1_latency'] * r_lat +
                  REWARD_WEIGHTS['w2_utilization'] * r_util +
                  REWARD_WEIGHTS['w3_energy'] * r_energy +
                  REWARD_WEIGHTS['w4_qos'] * r_qos -
                  REWARD_WEIGHTS['w5_penalty'] * r_pen)
    
    # Potential-based shaping
    phi_s = compute_potential(state)
    phi_s_next = compute_potential(next_state)
    shaping = gamma * phi_s_next - phi_s
    
    # Final shaped reward
    shaped_reward = raw_reward + shaping
    
    return shaped_reward, {
        'r_latency': r_lat,
        'r_utilization': r_util,
        'r_energy': r_energy,
        'r_qos': r_qos,
        'r_penalty': r_pen,
        'raw_reward': raw_reward
    }
```

---

## State and Action Spaces

### State Space

#### High-Level State (s_H)

Aggregated system-level information:

```python
state_high_level = {
    # Resource utilization (dim: 3)
    'cpu_utilization': [0, 1],
    'memory_utilization': [0, 1],
    'bandwidth_utilization': [0, 1],
    
    # Workload statistics (dim: 5)
    'arrival_rate': [0, ∞],
    'avg_task_size': [0, ∞],
    'avg_deadline': [0, ∞],
    'queue_length': [0, ∞],
    'task_priority_dist': [0, 1]^3,  # Low, medium, high
    
    # Performance metrics (dim: 4)
    'avg_latency': [0, ∞],
    'sla_violation_rate': [0, 1],
    'energy_consumption': [0, ∞],
    'throughput': [0, ∞],
    
    # Historical context (dim: 8)
    'utilization_history': [0, 1]^3,  # Last 3 time windows
    'load_trend': [-1, 1],            # Increasing/decreasing
    'time_of_day': [0, 24],
    'day_of_week': [0, 7],
    'seasonal_pattern': [0, 1]
}

Total dimension: 3 + 5 + 4 + 8 = 20
```

#### Low-Level State (s_L)

Task-specific and instantaneous resource state:

```python
state_low_level = {
    # Current task (dim: 6)
    'task_cpu_demand': [0, 1],
    'task_memory_demand': [0, 1],
    'task_data_size': [0, ∞],
    'task_deadline': [0, ∞],
    'task_priority': [0, 1, 2],  # Categorical
    'task_type': [0, 1, 2, 3],   # Categorical
    
    # Available resources (dim: 6)
    'available_cpu': [0, 1]^n_nodes,
    'available_memory': [0, 1]^n_nodes,
    'available_bandwidth': [0, 1]^n_nodes,
    
    # Node states (dim: 3*n_nodes)
    'node_temperature': [0, 100]^n_nodes,
    'node_power_state': [0, 1]^n_nodes,
    'node_queue_length': [0, ∞]^n_nodes,
    
    # High-level context (dim: 4)
    'strategic_policy': [...],  # From high-level
    'resource_allocation_mode': [0, 1, 2],
    
    # Network state (dim: n_nodes^2)
    'link_latency': [0, ∞]^(n_nodes, n_nodes),
    'link_bandwidth': [0, ∞]^(n_nodes, n_nodes)
}
```

### Action Space

#### High-Level Actions (a_H)

Strategic resource management decisions:

```python
action_high_level = {
    # Resource allocation strategy (dim: 1)
    'allocation_mode': {
        0: 'balanced',      # Balance all objectives
        1: 'latency_opt',   # Optimize for latency
        2: 'energy_opt',    # Optimize for energy
        3: 'utilization_opt' # Optimize for utilization
    },
    
    # Admission control (dim: 3)
    'admission_threshold': [0, 1],     # Task acceptance threshold
    'priority_weights': [0, 1]^3,      # Weights for priorities
    
    # Load balancing (dim: 2)
    'load_balance_aggressiveness': [0, 1],
    'migration_enabled': {0, 1},
    
    # Power management (dim: 1)
    'power_mode': {
        0: 'performance',
        1: 'balanced',
        2: 'power_save'
    }
}

Total dimension: 7 (continuous) + 2 (discrete)
```

#### Low-Level Actions (a_L)

Tactical resource allocation for individual tasks:

```python
action_low_level = {
    # Node selection (dim: 1)
    'target_node': [0, n_nodes-1],  # Which edge node
    
    # Resource allocation (dim: 3)
    'cpu_allocation': [0, 1],        # Fraction of CPU
    'memory_allocation': [0, 1],     # Fraction of memory
    'bandwidth_allocation': [0, 1],  # Fraction of bandwidth
    
    # Scheduling (dim: 2)
    'execution_priority': [0, 1],    # Queue priority
    'execution_delay': [0, max_delay], # Intentional delay
    
    # Task splitting (dim: 2)
    'split_task': {0, 1},            # Whether to split
    'split_ratio': [0, 1]            # How to split
}

Total dimension: 8
```

---

## Implementation Details

### Training Configuration

```python
TRAINING_CONFIG = {
    # Environment
    'num_edge_nodes': 5,
    'max_tasks_per_episode': 1000,
    'episode_length': 500,
    
    # Training
    'total_episodes': 10000,
    'eval_interval': 100,
    'save_interval': 500,
    'parallel_envs': 8,
    
    # Experience replay
    'buffer_capacity': 100000,
    'min_buffer_size': 10000,
    'prioritized_replay': True,
    
    # Exploration
    'initial_exploration': 1.0,
    'final_exploration': 0.01,
    'exploration_decay': 0.995,
    
    # Target networks
    'target_update_interval': 1000,
    'soft_update_tau': 0.005
}
```

### Normalization and Preprocessing

```python
class StateNormalizer:
    """Normalize state observations for stable training"""
    
    def __init__(self):
        self.running_mean = None
        self.running_std = None
        self.count = 0
    
    def update(self, state):
        """Update running statistics"""
        if self.running_mean is None:
            self.running_mean = state
            self.running_std = np.ones_like(state)
        else:
            delta = state - self.running_mean
            self.running_mean += delta / (self.count + 1)
            delta2 = state - self.running_mean
            self.running_std = np.sqrt(
                (self.count * self.running_std**2 + delta * delta2) / 
                (self.count + 1)
            )
        self.count += 1
    
    def normalize(self, state):
        """Normalize state using running statistics"""
        return (state - self.running_mean) / (self.running_std + 1e-8)
```

### Curriculum Learning Strategy

```python
CURRICULUM = {
    # Phase 1: Simple scenarios (episodes 0-2000)
    'phase_1': {
        'num_nodes': 3,
        'arrival_rate': 'low',
        'task_complexity': 'simple',
        'reward_weights': {'w4_qos': 2.0}  # Focus on QoS
    },
    
    # Phase 2: Moderate scenarios (episodes 2000-5000)
    'phase_2': {
        'num_nodes': 5,
        'arrival_rate': 'medium',
        'task_complexity': 'moderate',
        'reward_weights': REWARD_WEIGHTS  # Balanced
    },
    
    # Phase 3: Complex scenarios (episodes 5000+)
    'phase_3': {
        'num_nodes': 7,
        'arrival_rate': 'high',
        'task_complexity': 'complex',
        'reward_weights': REWARD_WEIGHTS,
        'add_noise': True,
        'dynamic_topology': True
    }
}
```

### Performance Metrics

```python
METRICS = {
    # Operational metrics
    'avg_latency': 'Mean task completion latency',
    'p95_latency': '95th percentile latency',
    'p99_latency': '99th percentile latency',
    'sla_compliance': 'Percentage of tasks meeting SLA',
    'throughput': 'Tasks completed per time unit',
    
    # Resource metrics
    'avg_cpu_util': 'Average CPU utilization',
    'avg_memory_util': 'Average memory utilization',
    'avg_bandwidth_util': 'Average bandwidth utilization',
    'resource_efficiency': 'Useful work / total resources',
    
    # Energy metrics
    'total_energy': 'Total energy consumed',
    'energy_per_task': 'Average energy per task',
    'power_efficiency': 'Tasks per watt',
    
    # Learning metrics
    'episode_reward': 'Total reward per episode',
    'policy_loss': 'Policy network loss',
    'value_loss': 'Value network loss',
    'entropy': 'Policy entropy'
}
```

---

## Advanced Features

### 1. Attention Mechanism

For handling variable numbers of edge nodes:

```python
class AttentionLayer(nn.Module):
    """Multi-head attention for node selection"""
    
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, query, key, value):
        attn_output, attn_weights = self.attention(query, key, value)
        return self.norm(attn_output + query), attn_weights
```

### 2. Recurrent Policy (LSTM)

For temporal dependencies:

```python
class RecurrentPolicy(nn.Module):
    """LSTM-based policy for temporal patterns"""
    
    def __init__(self, input_dim, hidden_dim, action_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2)
        self.fc_actor = nn.Linear(hidden_dim, action_dim)
        self.fc_critic = nn.Linear(hidden_dim, 1)
    
    def forward(self, state, hidden):
        lstm_out, hidden_new = self.lstm(state, hidden)
        action_logits = self.fc_actor(lstm_out)
        value = self.fc_critic(lstm_out)
        return action_logits, value, hidden_new
```

### 3. Intrinsic Motivation

Random Network Distillation (RND) for exploration:

```python
class RNDModule:
    """Random Network Distillation for exploration bonus"""
    
    def __init__(self, state_dim):
        self.target_net = FixedRandomNetwork(state_dim, 128)
        self.predictor_net = PredictorNetwork(state_dim, 128)
    
    def compute_intrinsic_reward(self, state):
        target_features = self.target_net(state)
        predicted_features = self.predictor_net(state)
        intrinsic_reward = mse_loss(predicted_features, target_features)
        return intrinsic_reward
```

---

## References

1. Schulman, J., et al. (2017). "Proximal Policy Optimization Algorithms"
2. Nachum, O., et al. (2018). "Data-Efficient Hierarchical Reinforcement Learning"
3. Mao, H., et al. (2016). "Resource Management with Deep Reinforcement Learning"
4. Li, Y. (2018). "Deep Reinforcement Learning: An Overview"

---

## Appendix

### A. Mathematical Notation

- `s_t`: State at time t
- `a_t`: Action at time t
- `r_t`: Reward at time t
- `π(a|s)`: Policy (probability of action a given state s)
- `V(s)`: Value function (expected return from state s)
- `A(s,a)`: Advantage function
- `γ`: Discount factor
- `λ`: GAE parameter
- `ε`: PPO clipping parameter
- `θ`: Neural network parameters

### B. Experiment Tracking

```python
# Log key metrics during training
metrics_to_log = {
    'train/episode_reward',
    'train/policy_loss',
    'train/value_loss',
    'train/entropy',
    'eval/avg_latency',
    'eval/sla_compliance',
    'eval/resource_utilization',
    'eval/energy_efficiency'
}
```

---

**Document Version:** 1.0  
**Last Updated:** 2025-12-24  
**Author:** EdgeRegRL Team  
**License:** MIT
