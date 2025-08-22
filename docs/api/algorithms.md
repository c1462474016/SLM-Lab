# Algorithms API

This section documents the core reinforcement learning algorithms provided.

## DQN family (`slm_lab.agent.algorithm.dqn`)

### VanillaDQN
- Minimal single-network DQN implementation.
- Net: `net` only (no target network).

Key methods:
- `init_algorithm_params()`: Sets epsilon-greedy, decay schedule, gamma, training cadence
- `init_nets()`: Builds MLP/CNN from `net_spec`; sets optimizer and schedulers
- `calc_q_loss(batch)`: Bellman regression with max next-Q
- `sample()`, `train()`, `update()`

Spec example snippet:
```json
"algorithm": {
  "name": "VanillaDQN",
  "action_policy": "epsilon_greedy",
  "explore_var_spec": {"name": "linear_decay", "start_val": 1.0, "end_val": 0.1, "end_step": 1000},
  "gamma": 0.99,
  "training_iter": 4,
  "training_batch_iter": 8,
  "training_frequency": 10,
  "training_start_step": 32
}
```

### DQNBase / DQN / DoubleDQN
- Adds `target_net`, with replace/polyak update
- `DoubleDQN`: uses online/eval nets for reduced overestimation

Important extras:
- `update_nets()`: Syncs or polyak-updates target net

## PPO (`slm_lab.agent.algorithm.ppo.PPO`)
- Actor-Critic with clipped surrogate objective
- Supports shared or separate actor/critic networks via net spec
- Requires `OnPolicyBatchReplay` memory

Key methods:
- `init_algorithm_params()`: Sets gamma, lambda, clip_eps, entropy coef, minibatch sizes
- `init_nets()`: Creates `net` (actor/critic) and `old_net` for ratio
- `calc_policy_loss(...)`: PPO clipped loss with entropy bonus
- `train()`: Minibatch loop over time horizon and epochs
- `update()`: Updates schedules (clip_eps, entropy coef, explore var)

Spec snippet:
```json
"algorithm": {
  "name": "PPO",
  "gamma": 0.99,
  "lam": 0.95,
  "clip_eps_spec": {"name": "linear_decay", "start_val": 0.01, "end_val": 0.001, "end_step": 5000},
  "entropy_coef_spec": {"name": "linear_decay", "start_val": 0.01, "end_val": 0.001, "end_step": 5000},
  "minibatch_size": 256,
  "time_horizon": 32,
  "training_epoch": 8
}
```

## Soft Actor-Critic (`slm_lab.agent.algorithm.sac.SoftActorCritic`)
- Off-policy maximum-entropy actor-critic
- Networks: `net` (actor), `q1_net`, `target_q1_net`, `q2_net`, `target_q2_net`
- Learns temperature `alpha` automatically

Key methods:
- `init_nets()`: Builds actor and two Q networks plus targets; optimizers and schedulers
- `act(state)`: Random warmup until `training_start_step`, then policy; scales continuous actions to bounds
- `calc_q_targets(batch)`: Uses target Qs minus `alpha * log_pi`
- `calc_policy_loss(...)`: `alpha * log_pi - Q`
- `train_alpha(alpha_loss)`: Updates temperature
- `update_nets()`: Target updates for both Q nets

Spec snippet:
```json
"algorithm": {
  "name": "SoftActorCritic",
  "gamma": 0.99,
  "training_frequency": 1,
  "training_start_step": 1000
}
```

## Common config fields
- `gamma`: Discount factor
- `training_frequency`: Frames between training phases
- `training_iter`, `training_batch_iter`: Inner-loop training counts
- `training_start_step`: Warmup before training starts
- `explore_var_spec`: Scheduler config for epsilon/tau etc.

## Tips
- For discrete action spaces with SAC, set `action_pdtype: GumbelSoftmax`
- Ensure minibatch size and horizon are multiples of `num_envs` for PPO
- Use PER memory variants to enable prioritized updates in DQN-family and SAC