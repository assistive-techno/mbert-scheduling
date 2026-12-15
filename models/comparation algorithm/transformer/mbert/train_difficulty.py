# -*- coding: utf-8 -*-
"""
Pipeline Fine-Tuning mBERT (Difficulty Classification)
Model: bert-base-multilingual-cased
Diselaraskan dengan Alur Pemrosesan Data_V10 (8 TAHAP RINCI)
"""

import os
import re
import json
import unicodedata
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
from torch import nn
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight

from transformers import (
    BertTokenizerFast, BertForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback
)
import evaluate

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =====================================================================
# KONFIGURASI GLOBAL (CONFIG)
# =====================================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

possible_csv_paths = [
    os.path.abspath(os.path.join(BASE_DIR, '..', '..', '..', 'Data_V10', 'data_skripsi_final - data_skripsi_final.csv')),
    '/content/drive/MyDrive/skripsi/testing_ai/Data_V10/data_skripsi_final - data_skripsi_final.csv',
    '/content/drive/My Drive/skripsi/testing_ai/Data_V10/data_skripsi_final - data_skripsi_final.csv',
    'Data_V10/data_skripsi_final - data_skripsi_final.csv',
    'data_skripsi_final - data_skripsi_final.csv'
]
CSV_PATH = possible_csv_paths[0]
for p in possible_csv_paths:
    if os.path.exists(p):
        CSV_PATH = p
        break

CONFIG = {
    'MODEL_NAME': 'bert-base-multilingual-cased',
    'COL_DESCRIPTION': 'Description',
    'COL_COMPLEXITY': 'Complexity',
    'COL_DIFFICULTY': 'Difficulty',
    'COL_TARGET': 'Difficulty',

    'VALID_LABELS': ['Low', 'Medium', 'High'],
    'LABEL2ID': {'Low': 0, 'Medium': 1, 'High': 2},
    'ID2LABEL': {0: 'Low', 1: 'Medium', 2: 'High'},

    'MAX_LENGTH': 128,  # Akan di-override di TAHAP 2

    'LEARNING_RATE': 3e-5,
    'NUM_EPOCHS': 8,
    'BATCH_SIZE': 16,
    'WEIGHT_DECAY': 0.01,
    'WARMUP_RATIO': 0.06,
    'EARLY_STOPPING_PATIENCE': 3,
    'LABEL_SMOOTHING': 0.1,
    'METRIC_FOR_BEST': 'f1_macro',
    'FP16': True if torch.cuda.is_available() else False,

    'TEST_SIZE': 0.1,
    'VAL_SIZE': 0.1,
    'RANDOM_STATE': 42,
    'OUTPUT_MODEL_PATH': os.path.join(BASE_DIR, 'model_output'),
    'OUTPUT_RESULTS_PATH': os.path.join(BASE_DIR, 'results'),
}

def setup_directories():
    print(f'[TAHAP 0] Device: {device}')
    print('[TAHAP 0] Persiapan Direktori Output...')
    os.makedirs(CONFIG['OUTPUT_MODEL_PATH'], exist_ok=True)
    os.makedirs(CONFIG['OUTPUT_RESULTS_PATH'], exist_ok=True)
    os.makedirs(os.path.join(CONFIG['OUTPUT_RESULTS_PATH'], 'logs'), exist_ok=True)

if __name__ == '__main__':
    setup_directories()
    print("Script train_difficulty.py mBERT siap dieksekusi.")
