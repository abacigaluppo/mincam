# Experiment Configuration (.yml) Reference

Experiment configs live in `data/exp_configs/` and are passed to `batch_train.py`:

```
python batch_train.py -f animals10.yml
```

A config file has two parts: `global_options` (shared across all experiments in the file) and numbered sections (`0`, `1`, ...) that each define one group of training runs. Parameters in a numbered section override globals of the same name.

Lists in global_options (e.g. `lrs`, `cam_sizes`, `batch_size`) are swept — one training job is launched per combination.

---

## global_options

### Experiment identity

| Parameter | Type | Example | Description |
|---|---|---|---|
| `exp_prefix` | string | `animals10` | Prefix prepended to every experiment folder name under `data/models/` and `data/logs/`. |
| `dataset_name` | string | `animals10` | Which dataset to load. Must match a key in `processed_dataset_path_from_dname()` in `training/datasets.py`. Supported values: `toy-example`, `mnist`, `animals10`, `cifar10`. |
| `label_select` | string | `animal` | Which label key to read from the `.pt` file's `labels` dict. Must match the key used when the dataset was prepared (e.g. `digit` for MNIST, `animal` for Animals-10, `label` for CIFAR-10). |

### Task network architecture

| Parameter | Type | Example | Description |
|---|---|---|---|
| `hidden_layer_sizes` | list of int | `[128]` | Number of neurons in each hidden layer of the task MLP. A list sweeps over multiple sizes, launching one job per value. |
| `hidden_layer_counts` | list of int | `[2]` | Number of hidden layers in the task MLP. A list sweeps over multiple depths. |

### Loss

| Parameter | Type | Example | Description |
|---|---|---|---|
| `regression_loss` | bool | `False` | If `True`, uses MSE loss (regression task). If `False`, uses cross-entropy (classification task). Also controls which metrics are logged (RMSE vs. accuracy). |

### Training

| Parameter | Type | Example | Description |
|---|---|---|---|
| `train_augmentations` | bool | `True` | If `True`, applies random gain augmentation during training (multiplies each sample by a random factor in [0.8, 1.2]). |
| `batch_size` | list of int | `[128]` | Mini-batch size. A list sweeps over multiple values. |
| `jobs_per_gpu` | int | `1` | Number of training jobs to run in parallel per GPU. Increase if jobs are small enough to share GPU memory. |

### Sensor physics (mincam only)

These parameters model the physical sensor of the miniature camera. They are ignored for `baseline` models.

| Parameter | Type | Example | Description |
|---|---|---|---|
| `mincam_sensor_gain` | float | `0.00122` | Sensor gain — converts scene irradiance (after the mask) to an output signal. Derived from the physical prototype. |
| `mincam_sensor_saturation_val` | float | `3.2` | Signal value at which the sensor saturates (clips). Signals above this are clamped. |
| `mincam_sensor_n_bits` | int | `12` | ADC bit depth. Controls the amplitude of quantization noise added to the sensor output. |
| `mincam_read_noise_std` | float | `0.00025` | Standard deviation of Gaussian read noise added after quantization. |

### Mask properties (mincam only)

The mask is a learnable 2D filter placed in front of the sensor. Each pixel of the mask controls how much light from the corresponding region of the scene reaches the photodiode.

| Parameter | Type | Example | Description |
|---|---|---|---|
| `mask_init_method` | list of string | `[random]` | How to initialize the mask weights before training. `random` initializes with uniform random values. A list sweeps over multiple methods. |
| `mask_min_value` | float | `0.0` | Minimum allowed transmittance value for the mask (0 = fully opaque). The mask output is clipped to `[mask_min_value, mask_max_value]` via a sigmoid transform. |
| `mask_max_value` | float | `1.0` | Maximum allowed transmittance value (1 = fully transparent). |
| `mask_blur_kernel_sigma` | list of int/float | `[0]` | Sigma of a Gaussian blur applied to the mask before computing the sensor measurement. Simulates robustness to physical misalignment between the mask and the sensor. `0` disables blurring. A list sweeps over multiple values. |
| `simulate_pd_area_blur` | bool | `False` | If `True`, convolves the mask with a box filter that models the finite active area of the photodiode. Assumes a 128×128 image. Makes the simulation more physically accurate at the cost of a sharper constraint on the mask. |
| `simulate_directivity` | bool | `False` | If `True`, applies an angular directivity correction to the mask: pixels arriving at steeper angles contribute less, matching the cosine-like sensitivity of a real photodiode. Requires a calibration file at the path in `constants.DIODE_DIRECTIVITY_PATH`. |

### Camera field of view (mincam only)

| Parameter | Type | Example | Description |
|---|---|---|---|
| `model_vert_fov` | float | `70` | Vertical field of view of the camera model in degrees. Used to compute the angular coordinates when applying `simulate_directivity` or `simulate_pd_area_blur`. Should match the physical prototype's optics. |
| `model_horiz_fov` | float | `70` | Horizontal field of view in degrees. |

---

## Per-experiment sections (0, 1, ...)

Each numbered key defines one experiment group. Parameters here are merged with `global_options`, overriding any conflicts.

| Parameter | Type | Example | Description |
|---|---|---|---|
| `model_type` | string | `mincam` | Architecture to train. `mincam` is the miniature camera with a learnable mask. `baseline` is a conventional camera (full downsampled image fed directly to the task network, no learnable mask). |
| `epochs` | int | `6000` | Maximum number of training epochs. Training may stop earlier if `early_stop_epochs` is set. |
| `lrs` | list of float | `[5e-4]` | Learning rate(s). A list sweeps over multiple values, one job per value. |
| `cam_sizes` | list | `[4, 8]` (mincam) or `[[128,128]]` (baseline) | For `mincam`: a list of integers, each the number of learnable photodiodes (pixels). For `baseline`: a list of `[H, W]` pairs giving the camera resolution (must match the prepared dataset size). |
| `img_sizes` | list of [H, W] | `[[128,128], [128,128]]` | Resolution of images fed to the model. Must have one entry per entry in `cam_sizes`. For `mincam`, images are resized to this resolution before the mask is applied. |
| `checkpoint_every_n_epochs` | int | `10` | Save a model checkpoint to `data/models/<exp_name>/checkpoints/` every N epochs. Smaller values use more disk space but let you recover or evaluate at finer granularity. |
| `checkpoint_minibatches_until` | int | `-1` | If `> 0`, also saves a checkpoint after every minibatch for the first N minibatches. Useful for debugging early training dynamics. `-1` disables. |
| `early_stop_epochs` | int | `200` | Stop training if the validation loss has not improved for this many consecutive epochs. The checkpoint at the best epoch is saved. Set to `-1` to disable early stopping and always run for the full `epochs` count. |

---

## How experiment names are built

The folder name for each run is constructed automatically from the parameters:

```
<exp_prefix>-<hidden_layer_size>x<hidden_layer_count>-mblur<blur_sigma>-lr-<lr>-m<cam_size>_<model_type>
```

Example: `animals10-128x2-mblur0-lr-5e-04-m4_mincam`

For `baseline` models, `cam_size` is replaced by the image resolution:

```
<exp_prefix>-<hidden_layer_size>x<hidden_layer_count>-lr-<lr>-<img_H>x<img_W>_baseline
```

Example: `animals10-128x2-lr-1e-04-128x128_baseline`
