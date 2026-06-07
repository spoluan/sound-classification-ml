# Descriptions

**Author:** Sevendi Eldrige Rifki Poluan

## Setup
Install the dependencies \
`python -m pip install --user -r requirements.txt` 

## Download & Prepare Dataset
You must download and prepare the dataset before training:

`python -m src.sound_classification.data.dataset_manager --mode all --clean`

Useful modes:
- Download only:
`python -m src.sound_classification.data.dataset_manager --mode download`
- Prepare only (if raw wav files already exist):
`python -m src.sound_classification.data.dataset_manager --mode process --raw-data-dir ./datasets/raw/AudioMNIST/AudioMNIST-master/data --clean`
- Check current status (download/prepare):
`python -m src.sound_classification.data.dataset_manager --mode status`

All operations are logged to `logs/dataset_manager.log` for tracking and debugging.

## Train Model
Train the model on the downloaded dataset

`python -m src.sound_classification.modeling.train`

Select runtime device explicitly (optional):
- `python -m src.sound_classification.modeling.train --device auto`
- `python -m src.sound_classification.modeling.train --device cpu`
- `python -m src.sound_classification.modeling.train --device gpu`
- `python -m src.sound_classification.modeling.train --device mps`

Training progress and metrics are logged to `logs/training.log`.

Apple Silicon GPU note:
- This trainer: supports `--device mps`/`--device gpu`/`--device cpu`.
- GPU acceleration on Apple Silicon requires the Metal plugin (`tensorflow-metal`) to be installed and detected.
- Verify active devices with:

```bash
python - <<'PY'
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
PY
```

**Performance Charts:** After training completes, three charts are automatically generated in `model/figures/`:
- `training_metrics.png` - Metrics dashboard (accuracy, loss, MSE, stats)
- `accuracy_curve.png` - Detailed accuracy with best epoch marked  
- `loss_curve.png` - Loss showing convergence

### Training Figure

#### Training Results

![Training Metrics Dashboard](model/figures/training_metrics.png)

This figure combines the full training story in one view: trend lines for core metrics and a summary block for best/final values.

#### Accuracy Performance

![Accuracy Curve](model/figures/accuracy_curve.png)

This figure shows whether accuracy improved smoothly or plateaued early, and highlights the best epoch.

#### Loss Convergence

![Loss Curve](model/figures/loss_curve.png)

This figure confirms optimization stability. A steady downward curve with no large oscillation usually indicates healthy training.

Three models are saved after training:
- `model/model.h5` - Final model (last epoch)
- `model/model_best.h5` - Best model (highest validation accuracy)
- `model/model_latest.h5` - Latest checkpoint

**Recent Training Results:**
- **Test Accuracy:** 96.03% (2881 / 3000)
- **Best Validation Accuracy:** ~96.22% (Epoch 50)
- **Total Epochs:** 60 (early stopping, patience=10)
- **Final Architecture:** Conv1D + LSTM + Dense layers with softmax activation
- Trained on 24,300 samples, 10 digit classes (0-9)
- Trained on Apple M4 Pro via Metal (MPS) — batch size 256, ~60s total

**Note:** Simple model with 345K parameters that still achieves competitive results (96%+). Good baseline for audio classification experiments.

**Adjusting Epochs:** To change maximum epochs, edit [train.py](src/sound_classification/modeling/train.py#L27):
```python
self.EPOCHS = 100  # Default: 100 epochs
```

**Note:** Model architecture for sound classification:
- Conv1D layers for feature extraction (MFCC, mel-spectrogram)
- LSTM layers for temporal sequence modeling
- Dense layers for classification
- Softmax activation for multiclass output
- 345K parameters, ~1.3MB model size
- Batch size 32, learning rate 0.001
- Dropout 0.35 at multiple layers (prevent overfitting)
- Early stopping with patience=10 on validation loss

## Test Model
Quick test on all files - console output only \
`python -m src.sound_classification.inference.test`

Single file real-world test \
`python -m src.sound_classification.inference.app`

## Custom Dataset
To change your datasets, you can copy them into the `train` folder. The codes will automatically detect that the folder listed under the `train` folder is your class label.

Project structure (recommended):

- `src/sound_classification/data/` for dataset utilities
- `src/sound_classification/modeling/` for training modules
- `src/sound_classification/inference/` for testing and app modules
- `src/sound_classification/common/` for shared utilities
- `datasets/` for audio data files
- `model/` for trained models and analysis
  - `model/figures/` for training analysis charts
  - `model.h5`, `model_best.h5`, `model_latest.h5` - saved models
  - `label.mdl` - label encoding
- `logs/` for execution logs
  - `dataset_manager.log` - data download/processing logs
  - `training.log` - model training logs
  - `testing.log` - model testing logs

# Datasets
You can download the complete dataset <a href="https://github.com/soerenab/AudioMNIST">here</a>. The dataset consists of 30,000 audio samples of spoken digits (0–9) from 60 different speakers.

## Reference

- **AudioMNIST Dataset:** Becker et al., *AudioMNIST: Exploring Explainable Artificial Intelligence for audio analysis on a simple benchmark*, Journal of the Franklin Institute, 2023. [DOI](https://doi.org/10.1016/j.jfranklin.2023.11.038) | [GitHub](https://github.com/soerenab/AudioMNIST)
- **TensorFlow / Keras:** Abadi et al., [tensorflow.org](https://www.tensorflow.org)
- **Librosa:** McFee et al., *librosa: Audio and Music Signal Analysis in Python*, [librosa.org](https://librosa.org)