# -*- coding: utf-8 -*-
"""
Dataset download and processing utility for AudioMNIST.

@author: SEVENDI ELDRIGE RIFKI POLUAN
"""

import argparse
import logging
import os
import shutil
import time
import urllib.request
import zipfile


class DatasetManager(object):

    def __init__(self):
        self.default_url = "https://github.com/soerenab/AudioMNIST/archive/refs/heads/master.zip"
        self._setup_logging()

    def _setup_logging(self):
        """Setup logging to both console and file."""
        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, "dataset_manager.log")
        
        # Create logger
        self.logger = logging.getLogger("dataset_manager")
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

    def _format_size(self, bytes_size):
        """Format bytes to human-readable MB or GB."""
        mb = bytes_size / (1024 * 1024)
        if mb >= 1024:
            return f"{mb / 1024:.1f}GB"
        return f"{int(mb)}MB"

    def _download_with_progress(self, url, target_path):
        chunk_size = 1024 * 256
        start_time = time.time()
        last_update_time = 0.0

        def _print_progress_line(message):
            print(f"\r{message}", end="", flush=True)

        with urllib.request.urlopen(url) as response, open(target_path, "wb") as f_out:
            total_size = response.headers.get("Content-Length")
            total_size = int(total_size) if total_size and total_size.isdigit() else None

            downloaded = 0

            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break

                f_out.write(chunk)
                downloaded += len(chunk)

                now = time.time()
                # Limit redraw frequency so terminal remains responsive.
                if now - last_update_time < 0.2:
                    continue
                last_update_time = now

                if total_size:
                    percent = int(downloaded * 100 / total_size)
                    downloaded_str = self._format_size(downloaded)
                    total_str = self._format_size(total_size)
                    _print_progress_line(
                        f"[dataset] Download progress: {percent}% "
                        f"({downloaded_str} / {total_str})"
                    )
                else:
                    downloaded_str = self._format_size(downloaded)
                    _print_progress_line(f"[dataset] Downloaded: {downloaded_str} (size unknown)")

        elapsed = max(time.time() - start_time, 1e-6)
        speed_mbps = (downloaded / (1024 * 1024)) / elapsed
        total_str = self._format_size(downloaded)
        print()
        self.logger.info(f"Download complete: {total_str} total in {elapsed:.1f}s ({speed_mbps:.2f} MB/s)")

    def download_and_extract(self, url, download_dir):
        os.makedirs(download_dir, exist_ok=True)

        zip_path = os.path.join(download_dir, "audiomnist.zip")
        self.logger.info(f"Downloading from: {url}")
        self._download_with_progress(url, zip_path)
        self.logger.info(f"Saved archive: {zip_path}")

        extract_dir = os.path.join(download_dir, "AudioMNIST")
        if os.path.isdir(extract_dir):
            shutil.rmtree(extract_dir)
        os.makedirs(extract_dir, exist_ok=True)

        self.logger.info("Extracting archive...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_dir)

        raw_data_dir = self.find_wav_root(extract_dir)
        self.logger.info(f"Extracted raw wav directory: {raw_data_dir}")

        return raw_data_dir

    def count_wav_files(self, root_dir):
        if not root_dir or not os.path.isdir(root_dir):
            return 0
        count = 0
        for root, _, files in os.walk(root_dir):
            count += sum(1 for item in files if item.lower().endswith(".wav"))
        return count

    def print_status(self, download_dir, train_dir, test_dir, raw_data_dir=None):
        zip_path = os.path.join(download_dir, "audiomnist.zip")
        extract_dir = os.path.join(download_dir, "AudioMNIST")

        self.logger.info("Dataset pipeline status")
        self.logger.info(f"download_dir: {download_dir}")
        self.logger.info(f"archive_exists: {'yes' if os.path.isfile(zip_path) else 'no'}")
        self.logger.info(f"extract_dir_exists: {'yes' if os.path.isdir(extract_dir) else 'no'}")

        detected_raw = raw_data_dir
        if detected_raw is None:
            try:
                detected_raw = self.find_wav_root(extract_dir)
            except FileNotFoundError:
                detected_raw = None

        raw_count = self.count_wav_files(detected_raw) if detected_raw else 0
        self.logger.info(f"raw_data_dir: {detected_raw if detected_raw else 'not found'}")
        self.logger.info(f"raw_wav_count: {raw_count}")

        train_count = self.count_wav_files(train_dir)
        test_count = self.count_wav_files(test_dir)
        self.logger.info(f"train_dir: {train_dir}")
        self.logger.info(f"train_wav_count: {train_count}")
        self.logger.info(f"test_dir: {test_dir}")
        self.logger.info(f"test_wav_count: {test_count}")

    def find_wav_root(self, root_dir):
        """Find the directory containing speaker folders with wav files."""
        # Look for directories that contain subdirectories with wav files
        # This will be the 'data' folder in AudioMNIST structure
        for root, dirs, files in os.walk(root_dir):
            # Check if this directory has subdirectories with wav files
            for subdir in dirs:
                subdir_path = os.path.join(root, subdir)
                if any(f.lower().endswith(".wav") for f in os.listdir(subdir_path) if os.path.isfile(os.path.join(subdir_path, f))):
                    # Found a directory with wav files - return parent if it has multiple speaker dirs
                    wav_dirs = [d for d in dirs if any(f.lower().endswith(".wav") for f in os.listdir(os.path.join(root, d)) if os.path.isfile(os.path.join(root, d, f)))]
                    if len(wav_dirs) > 1:
                        # This is the data directory with multiple speakers
                        return root
                    # Otherwise return the subdirectory
                    return subdir_path
        raise FileNotFoundError(f"No .wav files found under: {root_dir}")

    def _speaker_from_filename(self, file_name):
        # Expected AudioMNIST pattern: digit_speaker_index.wav
        base_name = os.path.basename(file_name)
        name_without_ext = os.path.splitext(base_name)[0]
        parts = name_without_ext.split("_")
        if len(parts) < 3:
            return None

        speaker = parts[1]
        if not speaker.isdigit():
            return None

        return speaker.zfill(2)

    def process_raw_dataset(self, raw_data_dir, train_dir, test_dir, test_ratio=0.1, clean=False):
        if not os.path.isdir(raw_data_dir):
            raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_data_dir}")

        if clean:
            if os.path.isdir(train_dir):
                shutil.rmtree(train_dir)
            if os.path.isdir(test_dir):
                shutil.rmtree(test_dir)

        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)

        grouped_by_speaker = {}

        for root, _, files in os.walk(raw_data_dir):
            for file_name in files:
                if not file_name.lower().endswith(".wav"):
                    continue
                speaker = self._speaker_from_filename(file_name)
                if speaker is None:
                    continue

                full_path = os.path.join(root, file_name)
                grouped_by_speaker.setdefault(speaker, []).append(full_path)

        if len(grouped_by_speaker) == 0:
            raise RuntimeError(f"No AudioMNIST wav files found in: {raw_data_dir}")

        total_train = 0
        total_test = 0

        for speaker, files in sorted(grouped_by_speaker.items()):
            files = sorted(files)
            
            # Group files by digit for balanced split
            grouped_by_digit = {}
            for f in files:
                digit = os.path.basename(f).split('_')[0]
                grouped_by_digit.setdefault(digit, []).append(f)
            
            train_files = []
            test_files = []
            
            # Split each digit's files independently 90/10
            for digit, digit_files in sorted(grouped_by_digit.items()):
                digit_files = sorted(digit_files)
                n_digit = len(digit_files)
                split_idx = int(round(n_digit * (1.0 - test_ratio)))
                split_idx = max(1, min(split_idx, n_digit - 1)) if n_digit > 1 else 1
                train_files.extend(digit_files[:split_idx])
                test_files.extend(digit_files[split_idx:])

            for src in train_files:
                digit = os.path.basename(src).split('_')[0]
                digit_train_dir = os.path.join(train_dir, digit)
                os.makedirs(digit_train_dir, exist_ok=True)
                dst = os.path.join(digit_train_dir, os.path.basename(src))
                shutil.copy2(src, dst)
                total_train += 1

            for src in test_files:
                dst = os.path.join(test_dir, os.path.basename(src))
                shutil.copy2(src, dst)
                total_test += 1

        self.logger.info(f"Processing complete. speakers={len(grouped_by_speaker)} train={total_train} test={total_test}")


def _build_arg_parser():
    parser = argparse.ArgumentParser(description="Dataset utility for download/process AudioMNIST")
    parser.add_argument(
        "--mode",
        choices=["download", "process", "all", "status"],
        default="all",
        help="download: fetch dataset, process: build train/test folders, all: do both, status: show current state",
    )
    parser.add_argument(
        "--url",
        default="https://github.com/soerenab/AudioMNIST/archive/refs/heads/master.zip",
        help="AudioMNIST archive URL",
    )
    parser.add_argument(
        "--download-dir",
        default="./datasets/raw",
        help="Directory to store downloaded archive and extraction",
    )
    parser.add_argument(
        "--raw-data-dir",
        default=None,
        help="Directory containing raw .wav files (used for process mode)",
    )
    parser.add_argument("--train-dir", default="./datasets/train", help="Output training directory")
    parser.add_argument("--test-dir", default="./datasets/test", help="Output test directory")
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Fraction of each speaker files moved to test set",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete output train/test directories before processing",
    )
    return parser


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()

    manager = DatasetManager()
    raw_data_dir = args.raw_data_dir

    if args.mode == "status":
        manager.print_status(
            download_dir=args.download_dir,
            train_dir=args.train_dir,
            test_dir=args.test_dir,
            raw_data_dir=raw_data_dir,
        )
        return

    if args.mode in ["download", "all"]:
        raw_data_dir = manager.download_and_extract(args.url, args.download_dir)

    if args.mode in ["process", "all"]:
        print("[dataset] Processing dataset into train/test folders...", flush=True)
        if raw_data_dir is None:
            raw_data_dir = manager.find_wav_root(args.download_dir)
        manager.process_raw_dataset(
            raw_data_dir=raw_data_dir,
            train_dir=args.train_dir,
            test_dir=args.test_dir,
            test_ratio=args.test_ratio,
            clean=args.clean,
        )


if __name__ == "__main__":
    main()
