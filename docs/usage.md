# Usage Guide

## CLI entrypoint
Use `run_lab.py`:
```bash
# Single spec
python run_lab.py <spec_file> <spec_name> <lab_mode>

# With scheduler (reads job/experiments.json)
python run_lab.py
```

Arguments:
- `<spec_file>`: Path to a JSON spec under `slm_lab/spec/`
- `<spec_name>`: Spec name inside the JSON
- `<lab_mode>`: One of `train`, `dev`, `search`, `test`, `eval`, `enjoy` (supports suffix `@<path>` or `@latest`)

## Lab modes
- `train`: Train a single trial (may run multiple sessions per spec)
- `dev`: Same as train, with additional TensorBoard logging for debugging
- `search`: Parameter search over a spec template (runs trials via Ray)
- `test`: Short, fast runs for CI/testing
- `eval`: Evaluate a spec deterministically (no updates)
- `enjoy`: Play from a saved session spec file (no updates)

Examples:
```bash
# Train
python run_lab.py slm_lab/spec/demo.json dqn_cartpole train

# Search
python run_lab.py slm_lab/spec/demo.json dqn_cartpole search

# Dev
LOG_LEVEL=DEBUG python run_lab.py slm_lab/spec/demo.json dqn_cartpole dev

# Enjoy from a saved session spec file
python run_lab.py slm_lab/spec/demo.json dqn_cartpole enjoy@data/<exp>/dqn_cartpole_t0_s0_spec.json
```

## Scheduler jobs
Define multiple runs in `job/experiments.json`, then run:
```bash
python run_lab.py
```
Each entry maps a spec file to spec name and mode:
```json
{
  "slm_lab/spec/demo.json": {"dqn_cartpole": "train"}
}
```

## Resuming
- `train@latest`: Resume most recent trial folder for the given spec name
- `train@data/<spec_name>_<ts>`: Resume a specific prior directory

## Outputs and artifacts
For each run, SLM Lab creates folder prefixes (`prepath`) under `data/` and mirrors them into:
- `graph/` plots and visualizations
- `info/` CSVs and metrics
- `log/` logs (TensorBoard in `dev`)
- `model/` saved model checkpoints

## Environment rendering
- Set `RENDER=true` to render in `dev`/`enjoy`, or `RENDER=false` to disable

## Debugging
- Use module-level debug toggling in `run_lab.py` by editing `debug_modules` and `debug_level`
- Or set `LOG_LEVEL` env var (e.g., `LOG_LEVEL=DEBUG`)