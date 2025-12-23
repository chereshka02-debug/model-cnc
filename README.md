# model-cnc

CNN-based predictive maintenance training script for CNC machines.

## Quickstart

1. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Train on the Peng CNC predictive maintenance dataset:

   ```bash
   python cnc_cnn_training.py
   ```

   By default the script downloads `data.csv` from
   <https://github.com/Shengwei-Peng/CNC-Predictive-Maintenance>. To use a
   local copy instead:

   ```bash
   python cnc_cnn_training.py --data-path path/to/data.csv --no-download
   ```

3. Model artifacts (weights, scaler, column selection, metrics, and plots)
   are written to `./artifacts`.

## Training options

- `--window-size` – sliding window length (default: 64)
- `--forecast-horizon` – how far ahead to predict (default: 1 step)
- `--epochs` – number of training epochs (default: 30)
- `--batch-size` – training batch size (default: 32)
- `--learning-rate` – optimizer learning rate (default: 1e-3)
