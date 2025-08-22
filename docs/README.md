# SLM Lab Documentation

Welcome to the local SLM Lab documentation. This guide covers public APIs, components, and end-to-end usage with runnable examples.

## Overview
SLM Lab is a modular Deep Reinforcement Learning framework built on PyTorch. It provides:
- A simple spec-driven workflow for experiments, trials, and sessions
- Pluggable agents, algorithms, memories, and networks
- Environment wrappers with vectorized execution
- Built-in logging, analysis, and checkpointing

## Install
- Use the provided Conda environment files:
  - `environment.yml` for the default setup
  - `environment-byo.yml` for bring-your-own setup
- Or run via Docker using the `Dockerfile`.

Example with conda:
```bash
conda env create -f environment.yml
conda activate slm-lab
```

## Quickstart
Run a demo experiment:
```bash
python run_lab.py slm_lab/spec/demo.json dqn_cartpole train
```

Or use the job scheduler (runs specs defined in `job/experiments.json`):
```bash
python run_lab.py
```

Resume training from the latest run directory:
```bash
python run_lab.py slm_lab/spec/demo.json dqn_cartpole train@latest
```

Evaluate or enjoy a saved session spec file:
```bash
python run_lab.py slm_lab/spec/demo.json dqn_cartpole enjoy@data/<exp>/dqn_cartpole_t0_s0_spec.json
```

## Project structure
- `run_lab.py` Entry point and CLI
- `slm_lab/experiment/` Experiment orchestration (`Session`, `Trial`, `Experiment`)
- `slm_lab/spec/` Spec files and utilities
- `slm_lab/agent/` Agents, algorithms, memories, and networks
- `slm_lab/env/` Environment wrappers and utilities
- `slm_lab/lib/` Utilities, logging, and helpers
- `job/` Example scheduler job files

## What to read next
- Usage guide: `docs/usage.md`
- API: `docs/api/experiment.md`, `docs/api/spec.md`, `docs/api/agent.md`, `docs/api/algorithms.md`, `docs/api/env.md`, `docs/api/lib.md`
- Examples: `docs/examples/dqn_cartpole.md`