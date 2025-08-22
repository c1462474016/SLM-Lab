# Environment API

## slm_lab.env.make_env
Factory exported in `slm_lab/env/__init__.py`:
```python
from slm_lab.env import make_env
env = make_env(spec)
```
Returns an `OpenAIEnv` by default.

## OpenAIEnv (`slm_lab.env.openai.OpenAIEnv`)
Wrapper around Gym environments. Supports vectorized envs via `make_gym_venv`.

Constructor:
```python
OpenAIEnv(spec)
```

Key methods (decorated with `@lab_api`):
- `reset() -> state`
- `step(action) -> (state, reward, done, info)`
- `close()`

Behavior:
- Sets seeds from `spec.meta.random_seed`
- Applies preprocessing: frame ops, normalization, reward scaling via wrappers
- Auto-adjusts `max_t` and `max_frame`; supports Unity vector env reporting

## BaseEnv (`slm_lab.env.base.BaseEnv`)
Base class defining the common environment interface and helpers.

Constructor infers:
- `observation_space`, `action_space`
- `observable_dim`, `action_dim`, `is_discrete`
- Vectorization (`num_envs` and `is_venv`)
- `Clock` for timekeeping (`t`, `frame`, `epi`, `opt_step`)

Important helpers:
- `_infer_frame_attr(spec)`: Detects RNN sequence length and distributed setup
- `_set_clock()`: Initializes a clock with `max_frame` and vectorized tick
- `_update_total_reward(info)`: Extracts total reward from wrapper `info`

## Clock (`slm_lab.env.base.Clock`)
```python
Clock(max_frame=int(1e7), clock_speed=1)
```
- `tick(unit='t'|'epi'|'opt_step')`
- `load(train_df)`: Resume from last saved row
- `set_batch_size(n)`: Track optimizer steps accurately

## Registration and wrappers
- `slm_lab.env.registration.try_register_env(spec)`: Register custom Gym envs by name
- `slm_lab.env.wrapper.make_gym_env(...)` and `make_gym_venv(...)`: Create single or vector envs with preprocessing