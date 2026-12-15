# -*- coding: utf-8 -*-
"""
Master Runner & Comparison Report Generator untuk Algoritma Pembanding.

Penggunaan:
    python run_all_comparisons.py --group klasik
    python run_all_comparisons.py --group deep_learn_tradisional
    python run_all_comparisons.py --group transformer
    python run_all_comparisons.py --all
    python run_all_comparisons.py --compare
"""

import os
import sys
import json
import subprocess
import argparse
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder hasil di Google Drive. Bisa dioverride lewat environment variable.
DRIVE_RESULTS_ROOT = os.environ.get(
    "COMPARISON_RESULTS_ROOT",
    "/content/drive/MyDrive/mbert-scheduling/results/comparation-algorithm",
)
if "COMPARISON_RESULTS_ROOT" not in os.environ and not os.path.isdir("/content/drive/MyDrive"):
    # Fallback saat dijalankan di luar Colab.
    DRIVE_RESULTS_ROOT = os.path.join(BASE_DIR, "results", "comparation-algorithm")

MODEL_DIRS = [
    ('Naïve Bayes', 'naive_bayes'),
    ('SVM', 'svm'),
    ('BiLSTM', 'bilstm'),
    ('TextCNN', 'textcnn'),
    ('IndoBERT', 'indobert'),
    ('XLM-RoBERTa', 'xlm_roberta'),
    ('mBERT', 'mbert'),
]

SCRIPTS = {
    'klasik': [
        os.path.join(BASE_DIR, 'klasik', 'naive_bayes', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'klasik', 'naive_bayes', 'train_difficulty.ipynb'),
        os.path.join(BASE_DIR, 'klasik', 'svm', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'klasik', 'svm', 'train_difficulty.ipynb'),
    ],
    'deep_learn_tradisional': [
        os.path.join(BASE_DIR, 'deep_learn_tradisional', 'bilstm', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'deep_learn_tradisional', 'bilstm', 'train_difficulty.ipynb'),
        os.path.join(BASE_DIR, 'deep_learn_tradisional', 'textcnn', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'deep_learn_tradisional', 'textcnn', 'train_difficulty.ipynb'),
    ],
    'transformer': [
        os.path.join(BASE_DIR, 'transformer', 'indobert', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'transformer', 'indobert', 'train_difficulty.ipynb'),
        os.path.join(BASE_DIR, 'transformer', 'xlm_roberta', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'transformer', 'xlm_roberta', 'train_difficulty.ipynb'),
        os.path.join(BASE_DIR, 'transformer', 'mbert', 'train_complexity.ipynb'),
        os.path.join(BASE_DIR, 'transformer', 'mbert', 'train_difficulty.ipynb'),
    ]
}


def check_dependencies():
    missing = []
    for pkg in ['sklearn', 'torch', 'transformers', 'pandas', 'numpy', 'matplotlib', 'seaborn']:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[ERROR] Library berikut belum terinstall di environment Python Anda: {', '.join(missing)}")
        print("Silakan jalankan perintah berikut terlebih dahulu di terminal Anda:")
        print("    pip install scikit-learn torch transformers evaluate pandas numpy matplotlib seaborn accelerate\n")
        return False
    return True


def run_script(script_path):
    print(f"\n=======================================================")
    print(f"RUNNING: {os.path.relpath(script_path, BASE_DIR)}")
    print(f"=======================================================")
    notebook_dir = os.path.dirname(script_path)
    notebook_name = os.path.basename(script_path)
    res = subprocess.run(
        [
            sys.executable, '-m', 'nbconvert',
            '--to', 'notebook',
            '--execute',
            '--ExecutePreprocessor.timeout=86400',
            '--stdout',
            notebook_name,
        ],
        cwd=notebook_dir,
        stdout=subprocess.DEVNULL,
    )
    if res.returncode != 0:
        print(f"FAILED: {script_path}")
    else:
        print(f"SUCCESS: {script_path}")


def generate_comparison_report():
    print("\n=======================================================")
    print("GENERATING CROSS-MODEL COMPARISON REPORT & CHARTS")
    print("=======================================================")
    print(f"Reading metrics from: {DRIVE_RESULTS_ROOT}")

    records = []
    for model_name, model_dir in MODEL_DIRS:
        for target in ['complexity', 'difficulty']:
            json_file = os.path.join(
                DRIVE_RESULTS_ROOT, target, model_dir, f'metrics_{target}.json'
            )
            if os.path.exists(json_file):
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                records.append({
                    'Model': model_name,
                    'Target': data.get('target', target.capitalize()),
                    'Accuracy': data.get('accuracy', 0.0),
                    'Macro_F1': data.get('f1_macro', 0.0),
                    'Weighted_F1': data.get('f1_weighted', 0.0),
                    'Precision_Weighted': data.get('precision_weighted', 0.0),
                    'Recall_Weighted': data.get('recall_weighted', 0.0)
                })
            else:
                print(f"[WARN] Metrik tidak ditemukan: {json_file}")

    if not records:
        print("[ERROR] Belum ada file metrik hasil pelatihan. Jalankan training terlebih dahulu!")
        return

    df_comp = pd.DataFrame(records)
    os.makedirs(DRIVE_RESULTS_ROOT, exist_ok=True)

    # Save CSV & JSON summary
    csv_out = os.path.join(DRIVE_RESULTS_ROOT, 'comparison_summary.csv')
    json_out = os.path.join(DRIVE_RESULTS_ROOT, 'comparison_summary.json')
    df_comp.to_csv(csv_out, index=False)
    df_comp.to_json(json_out, orient='records', indent=2)

    print(f"\nRingkasan Perbandingan Performa Algoritma:")
    print(df_comp.to_string(index=False))
    print(f"\nData disimpan di:\n  - CSV : {csv_out}\n  - JSON: {json_out}")

    # Plot Bar Chart Comparisons
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_comp, x='Model', y='Macro_F1', hue='Target', palette='viridis')
    plt.title('Perbandingan Macro F1-Score Antar Algoritma (Bab IV)', fontsize=12, fontweight='bold')
    plt.ylabel('Macro F1-Score')
    plt.ylim(0, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for p in plt.gca().patches:
        height = p.get_height()
        if height > 0:
            plt.gca().annotate(f'{height:.3f}',
                               (p.get_x() + p.get_width() / 2., height),
                               ha='center', va='bottom', fontsize=9, xytext=(0, 3),
                               textcoords='offset points')
    plt.tight_layout()
    chart_f1_path = os.path.join(DRIVE_RESULTS_ROOT, 'comparison_macro_f1.png')
    plt.savefig(chart_f1_path, dpi=300)
    plt.close()
    print(f"Grafik Perbandingan Macro F1 disimpan di: {chart_f1_path}")

    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_comp, x='Model', y='Accuracy', hue='Target', palette='magma')
    plt.title('Perbandingan Accuracy Antar Algoritma (Bab IV)', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for p in plt.gca().patches:
        height = p.get_height()
        if height > 0:
            plt.gca().annotate(f'{height:.3f}',
                               (p.get_x() + p.get_width() / 2., height),
                               ha='center', va='bottom', fontsize=9, xytext=(0, 3),
                               textcoords='offset points')
    plt.tight_layout()
    chart_acc_path = os.path.join(DRIVE_RESULTS_ROOT, 'comparison_accuracy.png')
    plt.savefig(chart_acc_path, dpi=300)
    plt.close()
    print(f"Grafik Perbandingan Accuracy disimpan di: {chart_acc_path}")


def main():
    if not check_dependencies():
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Master Runner & Comparison Report Generator")
    parser.add_argument('--group', choices=['klasik', 'deep_learn_tradisional', 'transformer'], help="Menjalankan kelompok algoritma tertentu")
    parser.add_argument('--all', action='store_true', help="Menjalankan SELURUH 14 notebook pembanding")
    parser.add_argument('--compare', action='store_true', help="Mengumpulkan metrik & membuat grafik perbandingan")
    args = parser.parse_args()

    if args.all:
        for grp, scripts in SCRIPTS.items():
            for script in scripts:
                run_script(script)
        generate_comparison_report()
    elif args.group:
        for script in SCRIPTS[args.group]:
            run_script(script)
        generate_comparison_report()
    elif args.compare:
        generate_comparison_report()
    else:
        print("Pilih opsi runner:")
        print("  python run_all_comparisons.py --group klasik")
        print("  python run_all_comparisons.py --group deep_learn_tradisional")
        print("  python run_all_comparisons.py --group transformer")
        print("  python run_all_comparisons.py --all")
        print("  python run_all_comparisons.py --compare")


if __name__ == '__main__':
    main()
