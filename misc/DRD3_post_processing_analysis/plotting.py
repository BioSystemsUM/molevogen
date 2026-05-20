import os
import pickle
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset 

def extract_run_data(pkl_path):
    """
    Extracts the generation number and best docking score from a .pkl file.

    Expected structure:
        data['generation_metadata'] -> list of dicts containing:
            - 'generation'
            - 'objectives_min' (list where index 0 is the best score)
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    rows = []

    # Iterate through generation metadata and collect valid entries
    for item in data.get('generation_metadata', []):
        try:
            best_score = float(item['objectives_min'][0])
            rows.append({
                'generation': int(item['generation']),
                'best_score': best_score
            })
        except (KeyError, IndexError, TypeError, ValueError):
            # Skip malformed or incomplete entries
            continue

    return pd.DataFrame(rows)

def plot_evolution(runs_dict, palette=None):
    """
    Plots the evolution of docking scores across generations for multiple runs.

    Each configuration is plotted as:
        - Mean best score per generation (line)
        - Standard deviation (shaded region)

    Also includes an inset plot zooming into the first N generations.
    """
    if palette is None:
        palette = [
            "#1f4e79", "#7fb3ff",  # 100: SMILES, SELFIES
            "#0f766e", "#5eea9d",  # 500: SMILES, SELFIES
            "#b45309", "#fdba74",  # 1000: SMILES, SELFIES
            "#9f1239", "#f9a8d4",  # 5000: SMILES, SELFIES
        ]

    fig, ax_main = plt.subplots(figsize=(12, 7))
    ax_ins = inset_axes(ax_main, width="60%", height="60%", loc='lower right', borderpad=3)

    for (name, run_obj), color in zip(runs_dict.items(), palette):
        pkl_files = run_obj.pkl_evolution

        if not pkl_files: continue

        config_runs = []

        for p in pkl_files:
            run_df = extract_run_data(p)
            if not run_df.empty:config_runs.append(run_df)

        if config_runs:
            all_data = pd.concat(config_runs, ignore_index=True)
            stats = all_data.groupby('generation')['best_score'].agg(['mean', 'std']).reset_index()

            ax_main.plot(
                stats['generation'],
                stats['mean'],
                label=name,
                color=color,
                linewidth=2,
                marker='o',
                markersize=4
            )

            ax_main.fill_between(
                stats['generation'],
                stats['mean'] - stats['std'].fillna(0),
                stats['mean'] + stats['std'].fillna(0),
                color=color,
                alpha=0.15
            )

            ax_ins.plot(stats['generation'], stats['mean'], color=color, linewidth=1.5, marker='o', markersize=3)
            ax_ins.fill_between(stats['generation'], stats['mean'] - stats['std'].fillna(0), stats['mean'] + stats['std'].fillna(0), color=color, alpha=0.15)

    # Main plot formatting
    ax_main.set_title('Mean best Docking score per generation across replicates', fontsize=14, fontweight='bold', pad=20)
    ax_main.set_xlabel('Generation', fontsize=12)
    ax_main.set_ylabel('Mean best Docking score across replicates', fontsize=12)
    ax_main.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=True, fontsize=10)
    ax_main.grid(True, linestyle='--', alpha=0.6)


    #Zoomed inset formatting
    ax_ins.set_xlim(0, 11)
    ax_ins.set_ylim(-10.5, -13.5) 

    ax_ins.grid(True, linestyle='--', alpha=0.4)
    ax_ins.tick_params(labelsize=8)

    # 1. Cria o retângulo e esconde as linhas automáticas que cruzam o gráfico
    _, l1, l2 = mark_inset(ax_main, ax_ins, loc1=1, loc2=4, fc="none", ec="0.5", ls="--", alpha=0.7)
    l1.set_visible(False); l2.set_visible(False)

    # 2. Conecta os cantos certos direto na lateral esquerda do zoom
    from matplotlib.patches import ConnectionPatch
    ax_main.add_artist(ConnectionPatch((11, -13.5), (0, 1), "data", "axes fraction", axesA=ax_main, axesB=ax_ins, color="0.5", linestyle="--", alpha=0.7))
    ax_main.add_artist(ConnectionPatch((11, -10.5), (0, 0), "data", "axes fraction", axesA=ax_main, axesB=ax_ins, color="0.5", linestyle="--", alpha=0.7))

    # Docking scores are typically negative: lower values are better
    ax_main.set_ylim(0, -16)
    if ax_main.get_ylim()[0] < ax_main.get_ylim()[1]:
        ax_main.invert_yaxis()


    plt.tight_layout()
    plt.show()