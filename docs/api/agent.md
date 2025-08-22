# Agent API

## slm_lab.agent.Agent
Abstraction that composes algorithm, memory, and body to interact with an environment.

Constructor:
```python
Agent(spec, body, global_nets=None)
```

Key methods:
- `act(state) -> action`: Delegates to `algorithm.act` (no gradients)
- `update(state, action, reward, next_state, done) -> (loss, explore_var)`: Stores transition, trains algorithm, updates schedules
- `save(ckpt=None)`: Saves algorithm nets (skipped in eval mode)
- `close()`: Saves latest models

## slm_lab.agent.Body
Bridges the agent and environment, infers dims, tracks metrics, and logs.

Constructor:
```python
Body(env, spec, aeb=(0, 0, 0))
```

Important fields:
- `observation_space`, `action_space`
- `observable_dim`, `state_dim`, `action_dim`, `is_discrete`
- `train_df`, `eval_df` (episode-level metrics)
- `total_reward_ma`, `best_total_reward_ma`
- `ActionPD` (action probability distribution class)

Key methods:
- `update(...)`: Tracks TensorBoard data in `dev` mode
- `ckpt(env, df_mode)`: Appends a metrics row and updates moving averages
- `log_summary(df_mode)`, `log_metrics(metrics, df_mode)`
- `get_mean_lr()`, `get_log_prefix()`

## Algorithm base API
All algorithms implement/override methods from:

```python
class Algorithm(ABC):
  def init_algorithm_params(self): ...
  def init_nets(self, global_nets=None): ...
  def end_init_nets(self): ...
  def calc_pdparam(self, x, net=None): ...
  def act(self, state): ...
  def sample(self): ...
  def train(self): ...
  def update(self): ...
  def save(self, ckpt=None): ...
  def load(self): ...
```

See `docs/api/algorithms.md` for specific algorithms (DQN, PPO, SAC) details.