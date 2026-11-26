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

def aggregate_best_score(run_obj):
    """
    Mean and std of the best score per generation across the replicates of a run.
    Returns None if the run has no usable .pkl files.
    """
    config_runs = [df for df in (extract_run_data(p) for p in run_obj.pkl_evolution) if not df.empty]
    if not config_runs:
        return None
    all_data = pd.concat(config_runs, ignore_index=True)
    return all_data.groupby('generation')['best_score'].agg(['mean', 'std']).reset_index()

def fit_ylim(ax, stats_list, margin=0.05, min_generation=None, reserve_bottom=0.0):
    """
    Limits the (inverted) y axis to the range spanned by mean ± std of the given
    stats, plus a relative margin. Lower docking scores are better and go on top.
    If min_generation is set, only generations >= min_generation define the range.
    reserve_bottom is a fraction of the axes height kept free below the data (e.g. for a legend).
    """
    lows, highs = [], []
    for stats in stats_list:
        if min_generation is not None:
            stats = stats[stats['generation'] >= min_generation]
        std = stats['std'].fillna(0)
        lows.append((stats['mean'] - std).min())
        highs.append((stats['mean'] + std).max())
    lo, hi = min(lows), max(highs)
    pad = margin * (hi - lo)
    span = (hi - lo + 2 * pad) / (1 - reserve_bottom)
    ax.set_ylim(lo - pad + span, lo - pad)

def plot_convergence_panel(runs_dict, styles, save_path=None, figsize=(3.3, 2.5),
                           fontsize=8, legend_loc='lower right', min_generation=None,
                           marker_step=None):
    """
    Single-panel convergence plot sized for half the text width of a 2x2 LaTeX figure.

    styles maps a key of runs_dict to a dict with 'label', 'color' and 'linestyle';
    only the runs listed in styles are plotted, in that order.
    Aggregation is the same as plot_evolution (mean ± std across replicates).
    """
    rc = {
        'font.size': fontsize, 'axes.labelsize': fontsize, 'axes.titlesize': fontsize,
        'xtick.labelsize': fontsize, 'ytick.labelsize': fontsize, 'legend.fontsize': fontsize,
        'axes.grid': True, 'grid.linestyle': '--', 'grid.alpha': 0.5, 'grid.linewidth': 0.5,
        'axes.edgecolor': '0.3', 'axes.linewidth': 0.6, 'axes.facecolor': 'white',
        'figure.facecolor': 'white', 'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.bottom': True, 'ytick.left': True,
        'pdf.fonttype': 42,
    }
    series = [(style, aggregate_best_score(runs_dict[name])) for name, style in styles.items()]
    series = [(style, stats) for style, stats in series if stats is not None]
    all_stats = [stats for _, stats in series]
    # Long runs get a marker every few generations (same step for the whole panel) to stay legible
    max_gen = max(len(stats) for stats in all_stats)
    step = marker_step or (1 if max_gen <= 20 else round(max_gen / 20))
    markevery = None if step == 1 else (step - 1, step)

    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=figsize)

        for style, stats in series:
            std = stats['std'].fillna(0)

            ax.plot(stats['generation'], stats['mean'], label=style['label'],
                    color=style['color'], linestyle=style.get('linestyle', '-'),
                    linewidth=1.2, marker='o', markersize=2.5, markevery=markevery)
            ax.fill_between(stats['generation'], stats['mean'] - std, stats['mean'] + std,
                            color=style['color'], alpha=0.15, linewidth=0)

        ax.set_xlabel('Generation')
        ax.set_ylabel('Mean best docking score')
        # Round tick steps (…, 5, 10, 20, …) so ticks line up with the markers
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
        # Same tick-label width in every panel, so the exported PDFs share one width
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}'.replace('-', '−')))
        # Use the whole figure width for the axes, so the legend fits and the PDF keeps ~figsize
        fig.tight_layout(pad=0.2)
        legend = ax.legend(loc=legend_loc, ncol=2, frameon=True, framealpha=0.9, edgecolor='0.8',
                           handlelength=1.6, handletextpad=0.3, columnspacing=0.6,
                           labelspacing=0.3, borderpad=0.3, borderaxespad=0.3)

        # The two-column legend spans most of the panel width, so keep a band of the
        # legend's height (plus a small gap) free below the data instead of covering curves
        fig.canvas.draw()
        legend_frac = legend.get_window_extent().transformed(ax.transAxes.inverted()).height
        fit_ylim(ax, all_stats, min_generation=min_generation, reserve_bottom=legend_frac + 0.03)

        # save_path may be a single path or a list of paths (e.g. the same panel as .pdf and .png)
        save_paths = [save_path] if isinstance(save_path, str) else (save_path or [])
        for path in save_paths:
            fig.savefig(path, bbox_inches='tight', pad_inches=0.02, dpi=300)
        plt.show()
    return fig, ax

def plot_evolution(runs_dict, palette=None, save_path=None):
    """
    Plots the evolution of docking scores across generations for multiple runs.

    Each configuration is plotted as:
        - Mean best score per generation (line)
        - Standard deviation (shaded region)

    Also includes an inset plot zooming into the first N generations.
    save_path may be a single path or a list of paths (e.g. .pdf and .png) to export the figure.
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
    save_paths = [save_path] if isinstance(save_path, str) else (save_path or [])
    for path in save_paths:
        fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.show()
