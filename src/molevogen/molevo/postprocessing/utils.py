"""
molevogen.molevo.postprocessing.utils

Shared utilities for postprocessing EA results: loading, filtering, scoring, and
plotting. Import in notebooks and scripts as:

    from molevogen.molevo.postprocessing import utils as ppu
"""

import os
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# --- Config Loading ---
def load_postprocessing_config(config_path, root_dir=None):
    """
    Load a postprocessing YAML config and return a dict with all settings.

    Relative paths in the config are resolved against *root_dir*.
    If root_dir is None it defaults to the current working directory,
    which is typically the project root when running from a notebook.
    """
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    if root_dir is None:
        root_dir = os.getcwd()
    root_dir = os.path.abspath(root_dir)

    def _resolve(path):
        if path and not os.path.isabs(path):
            return os.path.normpath(os.path.join(root_dir, path))
        return path

    # Resolve file/directory paths
    for key in ('input_csv', 'base_path', 'csv_dir', 'plots_dir'):
        if key in cfg and cfg[key]:
            cfg[key] = _resolve(cfg[key])

    if 'reference_datasets' in cfg and cfg['reference_datasets']:
        cfg['reference_datasets'] = {
            name: _resolve(path)
            for name, path in cfg['reference_datasets'].items()
        }

    return cfg


# --- Data Loading ---
def load_results_csv(path, index_col=None):
    """Load a CSV file as a DataFrame, with optional index column."""
    return pd.read_csv(path, index_col=index_col)

def load_multiple_results(paths, index_col=None):
    """Load multiple CSVs and concatenate into a single DataFrame."""
    dfs = [load_results_csv(p, index_col=index_col) for p in paths]
    return pd.concat(dfs, ignore_index=True)

# --- Filtering ---
def filter_by_score(df, score_column, threshold, mode='greater'):
    """Filter DataFrame rows by a score threshold.
    mode: 'greater' (default) or 'less' for threshold direction.
    """
    if mode == 'greater':
        return df[df[score_column] > threshold]
    else:
        return df[df[score_column] < threshold]

# --- Scoring ---
def add_composite_score(df, columns, weights=None, new_col='composite_score'):
    """Add a composite score column as a weighted sum of specified columns."""
    arr = df[columns].values
    if weights is None:
        weights = np.ones(len(columns))
    df[new_col] = np.dot(arr, weights)
    return df

# --- Plotting ---
def plot_score_distribution(df, score_column, bins=50, title=None, ax=None):
    """Plot a histogram of a score column."""
    if ax is None:
        fig, ax = plt.subplots()
    ax.hist(df[score_column], bins=bins, alpha=0.7)
    ax.set_xlabel(score_column)
    ax.set_ylabel('Count')
    if title:
        ax.set_title(title)
    return ax

# --- Utility ---
def save_filtered_results(df, out_path):
    """Save a DataFrame to CSV."""
    df.to_csv(out_path, index=False)

# --- EA run loader: generic, works for any molevo experiment ---
def load_ea_results(
    base_path='.',
    csv_pattern='*_COMPLETE_*.csv',
    recursive=True,
):
    """
    Load EA result CSVs from a results directory.

    Handles two layouts:
      - Flat: base_path/{model}_COMPLETE_{time}.csv  (default savePop output)
      - Nested: base_path/**/*_COMPLETE_*.csv  (when recursive=True)

    Parameters
    ----------
    base_path : str
        Root directory to search for CSV files.
    csv_pattern : str
        Glob pattern for CSV files (default: '*_COMPLETE_*.csv').
    recursive : bool
        If True, search subdirectories recursively (default: True).

    Returns
    -------
    pd.DataFrame with a 'source_file' metadata column.
    Automatically handles semicolon-separated CSVs saved by the molevo EA.
    """
    from pathlib import Path
    base = Path(base_path)

    if recursive:
        csv_files = list(base.rglob(csv_pattern))
    else:
        csv_files = list(base.glob(csv_pattern))

    all_data = []
    for csv_file in csv_files:
        try:
            df = _load_semicolon_csv(str(csv_file))
            df['source_file'] = str(csv_file)
            all_data.append(df)
        except Exception as e:
            print(f"  Warning: could not load {csv_file}: {e}")

    if not all_data:
        print(f"No CSV files matching '{csv_pattern}' found under '{base_path}'.")
        return pd.DataFrame()
    return pd.concat(all_data, ignore_index=True)



def _load_semicolon_csv(path):
    """
    Load a semicolon-separated CSV as saved by the molevo EA.
    Detects format automatically using the header row written by savePop.
    Works for any case study (columns are read from the file header).
    """
    # Peek at first line to detect separator
    with open(path, 'r') as f:
        first_line = f.readline()
    if ';' in first_line:
        df = pd.read_csv(path, sep=';')
    else:
        df = pd.read_csv(path)
    return df



