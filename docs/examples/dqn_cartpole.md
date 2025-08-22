# Example: DQN on CartPole

This walkthrough runs the DQN agent on `CartPole-v0` using the provided demo spec.

## Run
```bash
python run_lab.py slm_lab/spec/demo.json dqn_cartpole train
```

- Artifacts will be saved under `data/`, with mirrored folders in `graph/`, `info/`, `log/`, and `model/`.
- Adjust logging verbosity:
```bash
LOG_LEVEL=DEBUG python run_lab.py slm_lab/spec/demo.json dqn_cartpole dev
```

## Inspect outputs
- CSV metrics: `info/<prepath>_session_df_train.csv` and `_eval.csv`
- Logs: `log/<prepath>.log`
- Models: `model/<prepath>_*.pt`

## Enjoy a trained policy
```bash
python run_lab.py slm_lab/spec/demo.json dqn_cartpole enjoy@data/<exp>/dqn_cartpole_t0_s0_spec.json
```

## Programmatic usage
```python
from slm_lab.experiment.control import Session
from slm_lab.spec import spec_util

spec = spec_util.get('demo.json', 'dqn_cartpole')
session = Session(spec)
metrics = session.run()
```