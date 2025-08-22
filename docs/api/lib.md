# Library API

## slm_lab.lib.logger
- Global lab logger with colored console and file outputs
- Environment variables: `LOG_PREPATH`, `LOG_LEVEL`

Functions:
```python
get_logger(__name__)
set_level(level)
info/debug/warning/error/exception/critical(msg)
toggle_debug(modules: list[str], level='DEBUG')
```

## slm_lab.lib.util
Selected public helpers:

- Experiment/runtime
  - `get_prepath(spec, unit='experiment')`
  - `insert_folder(prepath, folder)`
  - `get_lab_mode()`, `in_eval_lab_mode()`, `in_train_lab_mode()`
  - `ctx_lab_mode(lab_mode)` context manager
  - `set_logger(spec, logger, unit=None)`
  - `set_random_seed(spec)`
  - `set_cuda_id(spec)`

- IO
  - `read(path)`, `write(data, path)` with smart format dispatch
  - `smart_path(path, as_dir=False)`
  - `to_json(d, indent=2)`

- Batching and arrays
  - `concat_batches(batches)`, `split_minibatch(batch, mb_size)`
  - `to_torch_batch(batch, device, is_episodic)`
  - `batch_get(arr, idxs)`

- Introspection and sizing
  - `get_class_name(obj, lower=False)`, `get_class_attr(obj)`
  - `sizeof(obj, divisor=1e6)`
  - `self_desc(obj, omit=None)`

- Time and paths
  - `get_ts(pattern)`, `calc_ts_diff(ts2, ts1)`
  - `prepath_split(prepath)`, `prepath_to_idxs(prepath)`

- Image utilities
  - `preprocess_image(im)`, `normalize_image(im)`, `resize_image(im, w_h)`, `grayscale_image(im)`

## slm_lab.lib.math_util
- Vectorized helpers for stacking, packing/unpacking vectorized env tensors
- Generalized Advantage Estimation (used by PPO): `calc_gae_advs_v_targets`

## slm_lab.lib.distribution
- Action probability distribution wrappers compatible with PyTorch
- Exposes discrete and continuous distributions and utilities

## slm_lab.lib.optimizer
- Optimizer and scheduler helpers used by nets

## slm_lab.lib.decorator
- `@lab_api`: Decorator flagging public lab APIs for documentation and compatibility