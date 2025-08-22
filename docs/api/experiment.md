# Experiment API

## slm_lab.experiment.control

### Session
Runs a single RL session for a spec: constructs agent and env, runs the RL loop, logs, and analyzes metrics.

Constructor:
```python
Session(spec, global_nets=None)
```

Key methods:
- `run() -> dict`: Runs the RL loop until `env.clock.max_frame`; returns metrics
- `run_rl()`: Main loop; calls agent.act, env.step, agent.update, and periodic checkpoints
- `try_ckpt(agent, env)`: Log/eval checkpoints based on frequency
- `close()`: Saves agent, closes envs, frees CUDA

### Trial
Runs repeated sessions for a spec and aggregates results.

Constructor:
```python
Trial(spec)
```

Key methods:
- `run() -> dict`: Runs sessions (concurrent if `meta.max_session > 1` or distributed) and analyzes trial metrics
- `run_sessions() -> list[dict]`: Runs serial sessions
- `parallelize_sessions(global_nets=None) -> list[dict]`: Runs sessions in subprocesses
- `run_distributed_sessions() -> list[dict]`: Initializes shared global nets and runs sessions
- `init_global_nets() -> dict`: Initializes global networks from algorithm
- `close()`

### Experiment
Searches over parametrized specs using Ray and aggregates trial results.

Constructor:
```python
Experiment(spec)
```

Key methods:
- `run() -> pandas.DataFrame`: Runs parameter search, analyzes experiment results
- `close()`

### Helpers
- `make_agent_env(spec, global_nets=None) -> (Agent, Env)`: Factory used by `Session`
- `mp_run_session(spec, global_nets, mp_dict)`: Multiprocessing wrapper used by `Trial`

## slm_lab.run_lab

High-level orchestration helpers:

```python
get_spec(spec_file, spec_name, lab_mode, pre_)
run_spec(spec, lab_mode)
get_spec_and_run(spec_file, spec_name, lab_mode)
main()
```

Usage:
```bash
python run_lab.py slm_lab/spec/demo.json dqn_cartpole train
```