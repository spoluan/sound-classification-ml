# -*- coding: utf-8 -*-
"""
Created on Tue Apr 26 09:58:17 2022

@author: SEVENDI ELDRIGE RIFKI POLUAN
"""

import os
from src.sound_classification.common.pickledump import PickleDumpLoad


class Datasets(object):

    def __init__(self):
        self.pickledump = PickleDumpLoad()

    def get_data_paths(self, path):
        x_label, x_path = [], []
        for label in sorted(os.listdir(path)):
            label_path = os.path.join(path, label)
            if not os.path.isdir(label_path) or ".txt" in label:
                continue
            for item in sorted(os.listdir(label_path)):
                if item.lower().endswith('.wav'):
                    x_path.append(os.path.join(label_path, item))
                    x_label.append(label)

        # Make a model for the label
        self.save_label_as_model(x_label)

        # Prepare the label for training (digit folders are already 0-9)
        x_label = [list(map(lambda x: int(x), x_label))]

        return x_path, x_label

    def save_label_as_model(self, x_label):
        import numpy as np

        # Generate a model for the label
        label_model = list(map(lambda x: dict({x[0]: x[1]}), enumerate(np.sort(np.unique(np.squeeze(x_label))))))
        label_model_as_dict = {}

        for item in label_model:
            label_model_as_dict[list(item.keys())[0]] = list(item.values())[0]

        # Save the label model
        self.pickledump.save_config(label_model_as_dict, "label.mdl")

    def one_hot_encoder(self, x_label=[0, 1]):
        import numpy as np
        import tensorflow as tf

        cats = tf.keras.utils.to_categorical(np.sort(np.squeeze(x_label)))
        return cats
