# Spec API

## Spec format
A spec describes an experiment:
- `agent`: list of agent specs `{name, algorithm, memory, net}`
- `env`: list of env specs `{name, max_t, max_frame, ...}`
- `body`: multi-agent/env product `{product, num}`
- `meta`: runtime controls `{max_session, max_trial, log_frequency, eval_frequency, distributed}`
- `name`: spec name (auto-filled at runtime)

Example: see `slm_lab/spec/demo.json`.

## slm_lab.spec.spec_util

### Validation and lifecycle
```python
check(spec) -> bool
check_all() -> bool
save(spec, unit='experiment')
tick(spec, unit) -> spec  # updates indices and creates artifact folders
```

### Loading and parametrization
```python
get(spec_file, spec_name, experiment_ts=None) -> spec
get_param_specs(spec_with_spec_params) -> list[spec]
```

Example:
```python
from slm_lab.spec import spec_util
spec = spec_util.get('demo.json', 'dqn_cartpole')
param_specs = spec_util.get_param_specs({
  **spec,
  'spec_params': {
    'agent.0.algorithm.gamma': [0.9, 0.99]
  }
})
```

### Overrides by lab mode
```python
override_spec(spec, mode) -> spec  # supports 'dev', 'enjoy', 'test'
```

### Paths and prepaths
`tick()` sets `meta.*_prepath` under `graph/`, `info/`, `log/`, `model/` by resolving a run prepath, for example:
```
data/<spec_name>_<ts>/<spec_name>_t<trial>_s<session>
```

### Demo spec
```json
{
  "dqn_cartpole": {
    "agent": [{
      "name": "DQN",
      "algorithm": {"name": "DQN", "gamma": 0.99, ...},
      "memory": {"name": "Replay", "batch_size": 32, ...},
      "net": {"type": "MLPNet", "hid_layers": [64], ...}
    }],
    "env": [{"name": "CartPole-v0", "max_frame": 10000}],
    "body": {"product": "outer", "num": 1},
    "meta": {"max_session": 2, "max_trial": 1}
  }
}
```