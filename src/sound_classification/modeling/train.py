# -*- coding: utf-8 -*-
"""
Created on Mon Apr 25 10:03:37 2022

@author: SEVENDI ELDRIGE RIFKI POLUAN
"""

import argparse
import concurrent.futures
import logging
import os
from warnings import simplefilter

import librosa
import numpy as np
import tensorflow as tf
from src.sound_classification.data.datasets import Datasets
from src.sound_classification.modeling.visualization import TrainingVisualizer

simplefilter(action="ignore", category=FutureWarning)

# TensorFlow automatically uses GPU on Apple Silicon (no extra config needed)


class ModelTrain(object):

    def __init__(self, device="auto"):
        self.datasets = Datasets()
        self.PATH = "./datasets/train"
        self.MODEL_SAVED_PATH = "./model/model.h5"
        self.EPOCHS = 100
        self.BATCH_SIZE = 256  # Large batch keeps M-series GPU fully saturated
        self._setup_logging()
        self.requested_device = self._normalize_device_arg(device)
        self.active_device = self._configure_runtime_device(self.requested_device)
    
    class EpochLoggingCallback(tf.keras.callbacks.Callback):
        """Custom callback to log epoch metrics."""
        def __init__(self, logger, total_epochs):
            super().__init__()
            self.logger = logger
            self.total_epochs = total_epochs
            self.history = {'accuracy': [], 'loss': [], 'mse': [], 'val_loss': [], 'val_accuracy': []}
        
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            accuracy = logs.get('accuracy', 0)
            loss = logs.get('loss', 0)
            mse = logs.get('mse', 0)
            val_loss = logs.get('val_loss', 0)
            val_accuracy = logs.get('val_accuracy', 0)
            
            self.history['accuracy'].append(accuracy)
            self.history['loss'].append(loss)
            self.history['mse'].append(mse)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_accuracy)
            
            self.logger.info(f"Epoch {epoch+1}/{self.total_epochs} - accuracy: {accuracy:.4f} - loss: {loss:.4f} - val_accuracy: {val_accuracy:.4f} - val_loss: {val_loss:.4f}")

    def _setup_logging(self):
        """Setup logging to both console and file."""
        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, "training.log")
        
        # Create logger
        self.logger = logging.getLogger("training")
        self.logger.setLevel(logging.DEBUG)
        
        # File handler
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler (INFO only)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        if not self.logger.handlers:
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)

    @staticmethod
    def _normalize_device_arg(device):
        """Normalize incoming device arg and keep backward-compatible aliases."""
        normalized = (device or "auto").strip().lower()
        # Compatibility alias requested by user.
        if normalized == "pu":
            return "cpu"
        return normalized

    def _configure_runtime_device(self, device):
        """Configure TensorFlow runtime device preference.

        Supported values:
        - auto: use GPU when available, otherwise CPU
        - cpu: force CPU by hiding all GPU devices
        - gpu: require GPU if available, else fallback to CPU
        - mps: alias of GPU mode for Apple Silicon users
        """
        gpu_devices = tf.config.list_physical_devices("GPU")

        if device == "cpu":
            try:
                tf.config.set_visible_devices([], "GPU")
            except RuntimeError as err:
                self.logger.warning(f"Could not force CPU mode cleanly: {err}")
            self.logger.info("Runtime device: CPU (forced by --device cpu)")
            return "cpu"

        if device in ("gpu", "mps"):
            if gpu_devices:
                gpu_names = ", ".join(gpu_device.name for gpu_device in gpu_devices)
                for gpu_device in gpu_devices:
                    try:
                        tf.config.experimental.set_memory_growth(gpu_device, True)
                    except Exception:
                        # Memory growth isn't available on all backends.
                        pass
                if device == "mps":
                    self.logger.info(
                        f"Runtime device: Apple Metal (MPS) active via TensorFlow GPU backend ({gpu_names})"
                    )
                else:
                    self.logger.info(
                        f"Runtime device: GPU backend active ({len(gpu_devices)} device(s): {gpu_names}) via --device {device}"
                    )
                return "gpu"

            self.logger.warning(
                f"--device {device} requested but no TensorFlow GPU device detected; falling back to CPU"
            )
            return "cpu"

        if device == "auto":
            if gpu_devices:
                for gpu_device in gpu_devices:
                    try:
                        tf.config.experimental.set_memory_growth(gpu_device, True)
                    except Exception:
                        pass
                self.logger.info(
                    f"Runtime device: GPU backend active ({len(gpu_devices)} device(s)) in auto mode"
                )
                return "gpu"
            self.logger.info("Runtime device: CPU (no TensorFlow GPU device detected)")
            return "cpu"

        self.logger.warning(f"Unknown --device value '{device}', using auto mode")
        return self._configure_runtime_device("auto")

    def define_model(self, classes=2, input_shape=[20, 3]):
        input_layer = tf.keras.layers.Input(shape=input_shape)

        m = tf.keras.layers.Conv1D(32, 3, activation="relu")(input_layer)
        m = tf.keras.layers.Conv1D(64, 3, activation="relu")(m)
        m = tf.keras.layers.MaxPooling1D()(m)
        m = tf.keras.layers.Dropout(0.35)(m)
        m = tf.keras.layers.Dense(128, activation="relu")(m)
        m = tf.keras.layers.Dropout(0.35)(m)
        m = tf.keras.layers.LSTM(128, return_sequences=True)(m)
        m = tf.keras.layers.LSTM(128, return_sequences=False)(m)
        m = tf.keras.layers.Dropout(0.35)(m)
        m = tf.keras.layers.Dense(256, activation="relu")(m)
        m = tf.keras.layers.Dropout(0.35)(m)
        m = tf.keras.layers.Flatten()(m)
        m = tf.keras.layers.Dense(128, activation="relu")(m)
        m = tf.keras.layers.Dropout(0.35)(m)
        m = tf.keras.layers.Dense(classes, activation="softmax")(m)

        model = tf.keras.Model(input_layer, m)

        model.summary(print_fn=self.logger.info)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=tf.keras.losses.CategoricalCrossentropy(),
            metrics=["mse", "accuracy"],
        )

        return model

    @staticmethod
    def _load_one(path):
        """Load a single WAV file and extract features. Runs on CPU threads."""
        time_series_x, sampling_rate = librosa.load(path, sr=32000, mono=True)
        mfccs = librosa.feature.mfcc(y=time_series_x, sr=sampling_rate, n_mfcc=20)
        mel = librosa.feature.melspectrogram(
            y=time_series_x, sr=sampling_rate,
            n_mels=20, fmax=8000, win_length=1024, hop_length=320,
        )
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        mel_scaled = np.mean(mel.T, axis=0)
        multiply = np.multiply(mel_scaled, mfccs_scaled)
        return np.stack([mfccs_scaled, multiply, mel_scaled], axis=1)  # (20, 3)

    def _precompute_features(self, paths, desc):
        """Pre-compute all audio features in parallel using CPU threads.

        By loading all features upfront we eliminate the per-batch I/O cost that
        was starving the GPU between steps.
        """
        self.logger.info(f"Pre-computing features for {len(paths)} {desc} files (parallel)...")
        features = [None] * len(paths)
        n_workers = min(os.cpu_count() or 4, 8)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            future_to_idx = {pool.submit(self._load_one, p): i for i, p in enumerate(paths)}
            done = 0
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                features[idx] = future.result()
                done += 1
                if done % 1000 == 0 or done == len(paths):
                    self.logger.info(f"  {desc}: {done}/{len(paths)} files processed")
        return np.array(features, dtype=np.float32)  # (N, 20, 3)

    @staticmethod
    def _make_tf_dataset(x, y, batch_size, shuffle):
        """Build a tf.data pipeline with prefetching so GPU is always fed."""
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(x), reshuffle_each_iteration=True)
        ds = ds.batch(batch_size, drop_remainder=False)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def train(self):
        # Get all the train data paths
        self.logger.info("Loading training data paths...")
        x_paths, x_label = self.datasets.get_data_paths(self.PATH)
        self.logger.info(f"Found {len(x_paths)} training samples")

        # Apply one hot encoder to the data labels
        x_label = self.datasets.one_hot_encoder(x_label=x_label)

        # Split into train/val (90/10) with shuffle for balanced distribution
        indices = np.arange(len(x_paths))
        np.random.seed(42)
        np.random.shuffle(indices)
        x_paths = [x_paths[i] for i in indices]
        x_label = x_label[indices]
        val_split = int(len(x_paths) * 0.9)
        x_paths_train, x_paths_val = x_paths[:val_split], x_paths[val_split:]
        x_label_train, x_label_val = x_label[:val_split], x_label[val_split:]

        # Pre-compute features on CPU (parallel) — eliminates per-step I/O stall
        x_train = self._precompute_features(x_paths_train, "train")
        x_val   = self._precompute_features(x_paths_val,   "val")

        # Get the total class and set the data input shape
        input_shape = list(x_train.shape[1:])  # [20, 3]
        classes = x_label.shape[1]
        self.logger.info(f"Classes: {classes}, Input shape: {input_shape}")
        self.logger.info(f"Train samples: {len(x_train)}, Val samples: {len(x_val)}")
        self.logger.info(f"Batch size: {self.BATCH_SIZE}")

        # Build tf.data pipelines with AUTOTUNE prefetch — GPU stays fed every step
        ds_train = self._make_tf_dataset(x_train, x_label_train, self.BATCH_SIZE, shuffle=True)
        ds_val   = self._make_tf_dataset(x_val,   x_label_val,   self.BATCH_SIZE, shuffle=False)

        # Prepare the model
        self.logger.info("Defining model...")
        model = self.define_model(classes=classes, input_shape=input_shape)

        # Train the model with callbacks
        self.logger.info(f"Starting training for {self.EPOCHS} epochs...")

        best_model_path  = "./model/model_best.h5"
        latest_model_path = "./model/model_latest.h5"

        epoch_callback = self.EpochLoggingCallback(self.logger, self.EPOCHS)

        callbacks: list = [
            tf.keras.callbacks.ModelCheckpoint(
                best_model_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=0,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                latest_model_path,
                save_freq="epoch",
                verbose=0,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
                verbose=1,
            ),
            epoch_callback,
        ]

        model.fit(
            ds_train,
            epochs=self.EPOCHS,
            validation_data=ds_val,
            callbacks=callbacks,
        )

        # Save the final model
        self.logger.info(f"Saving final model to {self.MODEL_SAVED_PATH}")
        model.save(self.MODEL_SAVED_PATH)
        self.logger.info(f"Best model saved to: {best_model_path}")
        self.logger.info(f"Latest model saved to: {latest_model_path}")
        
        # Generate performance visualizations
        self.logger.info("Generating performance visualizations...")
        visualizer = TrainingVisualizer()
        
        best_accuracy = max(epoch_callback.history['accuracy'])
        best_epoch = epoch_callback.history['accuracy'].index(best_accuracy) + 1
        
        chart1 = visualizer.plot_training_metrics(
            epoch_callback.history,
            self.EPOCHS,
            best_epoch,
            best_accuracy
        )
        self.logger.info(f"Training metrics chart saved: {chart1}")
        
        chart2 = visualizer.plot_accuracy_curve(
            epoch_callback.history,
            best_epoch,
            best_accuracy
        )
        self.logger.info(f"Accuracy curve saved: {chart2}")
        
        chart3 = visualizer.plot_loss_curve(epoch_callback.history)
        self.logger.info(f"Loss curve saved: {chart3}")
        
        self.logger.info("Training complete!")


def _build_arg_parser():
    parser = argparse.ArgumentParser(description="Train sound classification model")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "gpu", "mps"],
        help="Runtime device preference: auto, cpu, gpu, mps",
    )
    return parser


def main():
    args = _build_arg_parser().parse_args()

    app = ModelTrain(device=args.device)
    app.logger.info("="*50)
    app.logger.info("Sound Classification Training Started")
    app.logger.info("="*50)
    app.logger.info(f"Requested device: {args.device} | Active device: {app.active_device}")
    try:
        app.train()
    except Exception as e:
        app.logger.error(f"Training failed: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
