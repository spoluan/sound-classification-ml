# -*- coding: utf-8 -*-
"""
Created on Tue Apr 26 20:48:49 2022

@author: SEVENDI ELDRIGE RIFKI POLUAN
"""

import os
import logging
from warnings import simplefilter

import librosa
import numpy as np
import tensorflow as tf
from src.sound_classification.common.pickledump import PickleDumpLoad

simplefilter(action="ignore", category=FutureWarning)


class ModelTest(object):

    def __init__(self):
        # Test path
        self.TEST_PATH = "./datasets/test"
        self.LOG_PATH = "./logs/testing.log"
        self._setup_logging()

        # Load the saved model (uses best model if available, otherwise falls back to final model)
        best_model_path = "./model/model_best.h5"
        default_model_path = "./model/model.h5"
        
        model_saved_path = best_model_path if os.path.exists(best_model_path) else default_model_path
        self.model = tf.keras.models.load_model(model_saved_path)
        self.logger.info(f"Loaded model: {model_saved_path}")

        # Load the label model
        pickledump = PickleDumpLoad()
        self.label_model = pickledump.load_config("label.mdl")

    def _setup_logging(self):
        """Setup logging to both console and logs/testing.log."""
        log_dir = os.path.dirname(self.LOG_PATH)
        os.makedirs(log_dir, exist_ok=True)

        self.logger = logging.getLogger("testing_cli")
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False

        # Clear previous handlers to avoid duplicate logs on repeated runs in same process.
        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)
            handler.close()

        # Overwrite testing log on each run so results are always fresh.
        file_handler = logging.FileHandler(self.LOG_PATH, mode="w")
        file_handler.setLevel(logging.DEBUG)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

    @staticmethod
    def _to_int(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _true_label_from_filename(filename):
        try:
            return int(filename.split("_")[0])
        except (ValueError, IndexError):
            return None

    def load_sound(self, path):

        time_series_x, sampling_rate = librosa.load(path, sr=32000, mono=True)

        # Extract mfcc
        mfccs = librosa.feature.mfcc(y=time_series_x, sr=sampling_rate, n_mfcc=20)

        # Extract melspectogram
        mel = librosa.feature.melspectrogram(
            y=time_series_x,
            sr=sampling_rate,
            n_mels=20,
            fmax=8000,
            win_length=1024,
            hop_length=320,
        )

        mfccs_scaled = np.mean(mfccs.T, axis=0)
        mel_scaled = np.mean(mel.T, axis=0)

        # Combine mfcc, product, and mel as 3 features per timestep: shape (20, 3)
        # Each row is one MFCC bin with [mfcc, mfcc*mel, mel] — must match training layout.
        multiply = np.multiply(mel_scaled, mfccs_scaled)
        features = np.stack([mfccs_scaled, multiply, mel_scaled], axis=1).astype(np.float32)

        return tf.constant(features[np.newaxis])  # shape (1, 20, 3)

    def check_prediction(self, pred):
        # Get the based label
        label_model = self.label_model

        # Get the prediction
        predicted = tf.argmax(pred, axis=1)

        # Decode the label
        result = None
        try:
            result = label_model[predicted.numpy()[0]]
        except Exception:
            pass

        return result

    def predict(self, path):

        # Load sound
        x_test = self.load_sound(path)

        # Make a prediction
        pred = self.model.predict(x_test, verbose=0)

        # Check the prediction
        result = self.check_prediction(pred)

        return result

    def main(self):
        if not os.path.isdir(self.TEST_PATH):
            self.logger.error(f"Test directory not found: {self.TEST_PATH}")
            return

        test_paths = sorted(
            [item for item in os.listdir(self.TEST_PATH) if item.lower().endswith(".wav")]
        )

        self.logger.info("=" * 60)
        self.logger.info("Sound Classification Model Testing Started")
        self.logger.info("=" * 60)
        self.logger.info(f"Found {len(test_paths)} test files")

        if len(test_paths) == 0:
            self.logger.error("No test files found")
            return

        correct = 0
        total_labeled = 0
        total_predictions = 0

        for index, item in enumerate(test_paths, start=1):
            path = os.path.join(self.TEST_PATH, item)

            # Make a prediction
            result = self.predict(path)
            total_predictions += 1

            true_label = self._true_label_from_filename(item)
            pred_label = self._to_int(result)

            if true_label is not None and pred_label is not None:
                total_labeled += 1
                is_match = pred_label == true_label
                if is_match:
                    correct += 1
                status = "OK" if is_match else "MISS"
                self.logger.debug(
                    f"[{index}/{len(test_paths)}] {item}: true={true_label}, pred={pred_label} {status}"
                )
            else:
                self.logger.debug(
                    f"[{index}/{len(test_paths)}] {item}: pred={result} (label check skipped)"
                )

            if index % 100 == 0 or index == len(test_paths):
                self.logger.info(f"Processed {index}/{len(test_paths)} files")

        incorrect = total_labeled - correct
        accuracy = (correct / total_labeled * 100.0) if total_labeled > 0 else 0.0

        self.logger.info("=" * 60)
        self.logger.info(f"TEST ACCURACY: {accuracy:.2f}% ({correct}/{total_labeled})")
        self.logger.info("=" * 60)
        self.logger.info(f"Correct: {correct}")
        self.logger.info(f"Incorrect: {incorrect}")
        self.logger.info(f"Error Rate: {(100.0 - accuracy):.2f}%")
        self.logger.info(f"Predictions logged: {total_predictions}")

        return {
            "accuracy": accuracy,
            "correct": correct,
            "incorrect": incorrect,
            "total": total_labeled,
            "predictions_logged": total_predictions,
        }


def main():
    app = ModelTest()
    app.main()


if __name__ == "__main__":
    main()
