"""
Forecast Extraction Pipeline
=====================================

This script handles the B-MTGNN forecasting with the new 2025 dataset.
It loads a trained model and the unsmoothed data, runs 10 Monte Carlo 
passes to approximate Bayesian inference, and calculates the mean forecast 
and 95% confidence intervals.

Note: it bypasses the legacy plotting functions and intercepts the raw 
tensors, exporting them as structured NumPy arrays (.npy) into the 
Processed_Data folder. These arrays are formatted to match the 
shapes expected by the master Visualise_Results.py pipeline.

Usage:
    Run from the B-MTGNN directory:
    $ python forecast_export.py
"""

import os
import sys
import csv
import torch
import numpy as np
import pandas as pd
from matplotlib import pyplot
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List
import sys

# --- Path Configuration ---
# from config.Paths import *
from config.Paths import (
    BMTGNN_WORKING_TXT, BMTGNN_DIR, BMTGNN_SM_DATA_CSV,
    BMTGNN_PREDICTIONS, BMTGNN_CONFIDENCE, BMTGNN_HISTORY, BMTGNN_NAMES,
    BMTGNN_EXPLAINABILITY_DIR
    )

# Ensure Python can find the Config folder
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Inherit paths directly from Config
DATA_FILE = BMTGNN_WORKING_TXT 
MODEL_FILE = BMTGNN_DIR / 'model' / 'Bayesian' / 'o_model.pt'
TARGET_HEADER_FILE = BMTGNN_SM_DATA_CSV

# --- The Fix: Inject B-MTGNN into the Python Path ---
B_MTGNN_DIR = PROJECT_ROOT / 'B-MTGNN'
if str(B_MTGNN_DIR) not in sys.path:
    sys.path.append(str(B_MTGNN_DIR))
    print(f"Injected {B_MTGNN_DIR} into system path so PyTorch can find 'net.py'")


def consistent_name(name: str) -> str:
    """
    Normalize names of technologies or threats to a consistent format:
    - Removes suffixes/prefixes such as `-ALL`, `Mentions-`, ` ALL`, 
    `Solution_`, and `_Mentions`.
    - Maps any name containing `HIDDEN MARKOV MODEL` to `SHMM`.
    - Preserves `CAPTCHA`, `DNSSEC`, and `RRAM` unchanged.
    - Title-cases mixed-case names while keeping short words such as `of` 
    lowercase.
    - For uppercase names, converts longer words to title case while 
    preserving:
        - Words of three characters or fewer
        - Words containing `/`
        - `MITM` and `SIEM`

    :param name: Input name
    :return: Normalized name
    """
    name = name \
        .replace('-ALL', '') \
        .replace('Mentions-', '') \
        .replace(' ALL', '') \
        .replace('Solution_', '') \
        .replace('_Mentions', '')
    
    # special cases
    if 'HIDDEN MARKOV MODEL' in name:
        return 'SHMM'

    if name in {'CAPTCHA', 'DNSSEC', 'RRAM'}:
        return name

    # e.g., University of london
    if not name.isupper():
        words = name.split(' ')
        result = ''

        for i, word in enumerate(words):
            if len(word) <= 2:  # e.g., "of"
                result += word
            else:
                result += word[0].upper() + word[1:]
            
            if i < len(words) - 1:
                result += ' '
        return result

    words = name.split(' ')
    result = ''
    for i, word in enumerate(words):
        if len(word) <= 3 or '/' in word or word in {'MITM', 'SIEM'}:
            result += word
        else:
            result += word[0] + (word[1:].lower())
        if i < len(words) - 1:
            result += ' '
    return result


def create_columns(target_header_path):
    """
    Reads target feature names in the same order used to prepare sm_data.txt.
    """
    target_df = pd.read_csv(target_header_path, nrows=0)
    col_names = [
        column for column in target_df.columns
        if 'date' not in column.lower() and 'month' not in column.lower()
    ]
    col_index = {column: index for index, column in enumerate(col_names)}
    return col_names, col_index


def visualize_saliency_map(
        saliency_map: torch.Tensor,
        node_name: str
        ) -> None:
    """
    Normalize, plot, and save a forecast saliency map.

    :param saliency_map: Saliency values shaped as forecast steps by input
        timesteps.
    :param node_name: Name of the forecast node being explained.
    """
    if saliency_map.ndim != 2:
        raise ValueError(
            'saliency_map must have shape [forecast_steps, input_timesteps].'
        )

    saliency_map = saliency_map.detach().cpu()
    saliency_min = saliency_map.min()
    saliency_range = saliency_map.max() - saliency_min
    if saliency_range > 0:
        saliency_map = (saliency_map - saliency_min) / saliency_range
    else:
        saliency_map = torch.zeros_like(saliency_map)

    saliency_array = saliency_map.numpy()
    forecast_steps, input_timesteps = saliency_array.shape

    pyplot.figure(figsize=(8, 8))
    pyplot.imshow(
        saliency_array, cmap='YlGnBu', interpolation='nearest',
        aspect='auto', vmin=0.0, vmax=1.0
    )
    pyplot.colorbar()
    pyplot.title(consistent_name(node_name), fontsize=20)
    pyplot.xlabel('Past timesteps', fontsize=20)
    pyplot.ylabel('Future timesteps', fontsize=20)
    pyplot.xticks(
        range(input_timesteps),
        [f'N-{step}' for step in range(input_timesteps, 0, -1)]
    )
    pyplot.yticks(
        range(forecast_steps),
        [f'N+{step}' for step in range(1, forecast_steps + 1)]
    )

    file_name = consistent_name(node_name).replace(' ', '_')
    output_path = BMTGNN_EXPLAINABILITY_DIR / f'{file_name}_SM.pdf'
    BMTGNN_EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)
    pyplot.savefig(output_path, format='pdf', bbox_inches='tight')
    pyplot.show()


def save_attention_scores(scores: torch.Tensor, names: List[str]) -> None:
    """
    Save the torch tensor with attention scores.

    :param scores: Torch tensor with attention scores.
    :param names: List of node names.
    """
    BMTGNN_EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'attention_scores': scores.detach().cpu(),
            'names': names,
            'rows': list(range(len(names))),
            'columns': list(range(len(names))),
            'title': 'Attention Scores'

        },
        BMTGNN_EXPLAINABILITY_DIR / 'attention_scores.pt'
    )


def load_attention_scores(file_path: str) -> Dict[str, Any]:
    """
    Load the torch tensor with attention scores.

    :param file_path: The file path where the tensor is stored.
    :return: Dictionary with attention scores and tensor metadata.
    """
    return torch.load(file_path, map_location='cpu', weights_only=True)


def extract_forecast():
    """Executes the Bayesian forecast and exports the NumPy arrays."""
    print("=" * 60)
    print("--- Initiating Phase 4: Forecast Extraction ---")
    print("=" * 60)

    # 1. Verify Model Exists
    if not MODEL_FILE.exists():
        print(f"CRITICAL ERROR: Trained model not found at {MODEL_FILE}")
        print("Please ensure Phase 3 (train.py) completed successfully.")
        sys.exit(1)

    # 2. Load Data and Metadata
    print(f"Loading data from: {DATA_FILE.relative_to(PROJECT_ROOT)}")
    try:
        rawdat = np.loadtxt(DATA_FILE, delimiter='\t')
        n, m = rawdat.shape
        print(f"Data shape loaded: {rawdat.shape} (Months x Nodes)")
    except Exception as e:
        print(f"Failed to load sm_data.txt: {e}")
        sys.exit(1)

    col_names, col_index = create_columns(TARGET_HEADER_FILE)
    if len(col_index) != len(col_names):
        raise ValueError('Target feature headers must be unique.')
    if len(col_names) != m:
        raise ValueError(
            f'Feature/header mismatch: sm_data.txt has {m} columns, '
            f'but {TARGET_HEADER_FILE.name} has {len(col_names)} features.'
        )

    saliency_targets = ('Malware-ALL', 'Password Attack-ALL')
    missing_targets = [
        target for target in saliency_targets if target not in col_index
    ]
    if missing_targets:
        raise KeyError(
            f'Saliency targets are missing from target headers: '
            f'{missing_targets}.'
        )

    comparison_pairs = (
        (
            'Malware-ALL',
            'Password Attack-ALL',
            'Malware',
            'Password Attack'
        ),
        (
            'Mentions-Adversarial Attack',
            'Solution_ADVERSARIAL TRAINING_Mentions',
            'Adversarial Attack',
            'Adversarial Training'
        ),
        (
            'Mentions-Dropper',
            'Solution_STATIC ANALYSIS_Mentions',
            'Dropper',
            'Static Analysis'
        )
    )
    comparison_features = {
        feature
        for feature_1, feature_2, _, _ in comparison_pairs
        for feature in (feature_1, feature_2)
    }
    missing_comparison_features = sorted(
        feature for feature in comparison_features if feature not in col_index
    )
    if missing_comparison_features:
        raise KeyError(
            'Data-comparison features are missing from target headers: '
            f'{missing_comparison_features}.'
        )

    # 3. Normalise Data (Required by the model architecture)
    scale = np.ones(m)
    dat = np.zeros(rawdat.shape)
    for i in range(m):
        max_val = np.max(np.abs(rawdat[:, i]))
        scale[i] = max_val if max_val > 0 else 1.0
        dat[:, i] = rawdat[:, i] / scale[i]

    # FIX: Initialise Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 4. Prepare the final input window (P=10 lookback)
    P = 10 
    X = torch.from_numpy(dat[-P:, :]) 
    X = torch.unsqueeze(X, dim=0)
    X = torch.unsqueeze(X, dim=1)
    # FIX: Push X to the GPU
    X = X.transpose(2, 3).to(torch.float).to(device)
    if X.shape[2] != len(col_names):
        raise ValueError(
            f'Input tensor has {X.shape[2]} nodes, but the target headers '
            f'have {len(col_names)} features.'
        )

    # 5. Load Model
    print(f"Loading model weights from: {MODEL_FILE.relative_to(PROJECT_ROOT)}")
    with open(MODEL_FILE, 'rb') as f:
        # weights_only=False required for legacy .pt files
        model = torch.load(f, map_location='cpu')
    
    # FIX: Ensure model is explicitly on the GPU
    model.to(device)
    if model.num_nodes != len(col_names):
        raise ValueError(
            f'Model expects {model.num_nodes} nodes, but the target headers '
            f'have {len(col_names)} features.'
        )
    if model.seq_length != X.shape[3]:
        raise ValueError(
            f'Model expects {model.seq_length} input timesteps, but the input '
            f'window has {X.shape[3]}.'
        )

    # 6. Bayesian Estimation (Monte Carlo Runs)
    num_runs = 30
    outputs = []
    print(f"Executing {num_runs} Monte Carlo inference passes...")
    
    # We turn ON dropout during inference to calculate variance
    model.train() 

    for _ in range(num_runs):
        with torch.no_grad():
            output = model(X)  
            y_pred = output[-1, :, :, -1].clone() # Shape: 36 x 123
        outputs.append(y_pred)

    outputs = torch.stack(outputs)

    # 7. Calculate Mean and Confidence Intervals
    print("Calculating Bayesian Mean and 95% Confidence Intervals...")
    Y = torch.mean(outputs, dim=0)
    std_dev = torch.std(outputs, dim=0)
    if Y.ndim != 2 or Y.shape[1] != len(col_names):
        raise ValueError(
            f'Forecast output must have shape [forecast_steps, '
            f'{len(col_names)} nodes]; received {tuple(Y.shape)}.'
        )
    if Y.shape[0] == 0:
        raise ValueError('Forecast output contains no forecast steps.')
    
    z = 1.96 # Z-score for 95% confidence
    # FIX: Use np.sqrt to avoid CPU tensor initialisation crash
    confidence = z * std_dev / np.sqrt(num_runs)
    Y_unscaled = Y.cpu().numpy() * scale

    # Extract attention scores
    model.eval()
    _, attention_scores = model(X, return_attention=True)
    save_attention_scores(attention_scores, col_names)

    # Clean column names
    names = col_names[:]
    names = [consistent_name(c) for c in names]

    # Column name indexes for plotting attention scores
    attacks = list(range(0, 16))
    solutions_papers = list(range(44, 142))
    attacks_papers = list(range(16, 42))
    wars = list(range(42, 43))
    holidays = list(range(43, 44))

    # Plot attention scores
    model.visualize_attention_scores(names, attacks, solutions_papers,
                                     'Attacks_PATs', 'PATs', 'Attacks')
    model.visualize_attention_scores(names, attacks, attacks_papers,
                                     'Attacks_&_Papers', 'Papers', 'Attacks')
    model.visualize_attention_scores(names, attacks, wars,
                                     'Attacks_Wars', 'Wars', 'Attacks')

    model.visualize_attention_scores(names, attacks, holidays,
                                    'Attacks_Holidays', 'Holidays', 'Attacks')
    model.visualize_attention_scores(names, attacks, attacks,
                                     'Attacks_Attacks', 'Attacks', 'Attacks')
    model.visualize_attention_scores(names, solutions_papers, solutions_papers,
                                     'PATs_PATs', 'PATs', 'PATs')

    for feature_1, feature_2, label_1, label_2 in comparison_pairs:
        series = [
            torch.from_numpy(
                np.concatenate((
                    rawdat[-P:, col_index[feature]],
                    Y_unscaled[:, col_index[feature]]
                ))
            )
            for feature in (feature_1, feature_2)
        ]
        model.visualize_data(
            series[0],
            series[1],
            label_1,
            label_2,
            history_length=P
        )

    for target_node in saliency_targets:
        target_node_idx = col_index[target_node]
        saliency_by_step = [
            model.compute_saliency(
                X, forecast_step, target_node_idx, time=True
            )[0, 0]
            for forecast_step in range(Y.shape[0])
        ]
        visualize_saliency_map(torch.stack(saliency_by_step), target_node)

    # 8. Inverse Transform (Scale back to real counts)
    # FIX: Pull GPU tensors to CPU and convert to numpy BEFORE multiplying by the numpy scale array
    dat_unscaled = dat * scale
    confidence_unscaled = confidence.cpu().numpy() * scale

    # 9. Format Tensors to NumPy Arrays 
    # Add a dummy batch dimension (1, 36, 123) to match Vision/PDFormer outputs exactly
    preds_array = np.expand_dims(Y_unscaled, axis=0)
    conf_array = np.expand_dims(confidence_unscaled, axis=0)
    hist_array = dat_unscaled
    names_array = np.array(col_names)

# 10. Save to Processed Data
    print("\n--- Saving Arrays for Phase 5 ---")
    np.save(BMTGNN_PREDICTIONS, preds_array)
    np.save(BMTGNN_CONFIDENCE, conf_array)
    np.save(BMTGNN_HISTORY, hist_array)
    np.save(BMTGNN_NAMES, names_array)

    print(f"Saved: {BMTGNN_PREDICTIONS.name} Shape: {preds_array.shape}")
    print(f"Saved: {BMTGNN_CONFIDENCE.name} Shape: {conf_array.shape}")
    print(f"Saved: {BMTGNN_HISTORY.name} Shape: {hist_array.shape}")
    print(f"Saved: {BMTGNN_NAMES.name} Count: {len(names_array)}")
    print("=" * 60)
    print("SUCCESS: Phase 4 complete. Data is ready for final visualisation.")


if __name__ == "__main__":
    extract_forecast()
