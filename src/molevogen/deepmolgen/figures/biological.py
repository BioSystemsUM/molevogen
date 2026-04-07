import os
import numpy as np
import matplotlib.pyplot as plt


def plot_mtb_activity_evolution(results_dict, save_path=None):
    """
    Plot MTB antimicrobial activity evolution showing each task in a separate subplot:
    H37Rv, Resistant, and MDR-TB with individual evolution tracking
    """
    # Parse MTB activity data
    mtb_data = []
    epochs = []

    for key, metrics in results_dict.items():
        if not isinstance(metrics, dict):
            continue
        if "mtb_eval" in metrics:
            try:
                epoch = int(key) if isinstance(key, (int, float)) else int(str(key).split('_')[-1])
                if metrics["mtb_eval"] is None:
                    continue
                epochs.append(epoch)
                mtb_data.append(metrics["mtb_eval"])
            except (ValueError, IndexError, AttributeError):
                continue

    if not mtb_data:
        print("No MTB evaluation data found")
        return None

    # Sort by epoch
    sorted_data = sorted(zip(epochs, mtb_data))
    epochs, mtb_data = zip(*sorted_data)

    # Extract activity rates for each task
    h37rv_rates = []
    resistant_rates = []
    mdr_rates = []

    for data in mtb_data:
        h37rv_rates.append(data.get('h37rv_active_rate', 0))
        resistant_rates.append(data.get('resistant_active_rate', 0))
        mdr_rates.append(data.get('mdr_active_rate', 0))

    # Create subplots - one per task
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))

    # Colors for each MTB task
    colors = {
        'h37rv': '#2E8B57',      # Sea Green
        'resistant': '#FF6347',   # Tomato Red
        'mdr': '#4169E1'         # Royal Blue
    }

    # Task data and labels
    tasks = [
        ('h37rv', h37rv_rates, 'H37Rv (Drug-sensitive TB)', 'o'),
        ('resistant', resistant_rates, 'Resistant TB', 's'),
        ('mdr', mdr_rates, 'MDR-TB (Multi-drug resistant)', '^')
    ]

    # Plot each task in its own subplot
    for i, (task_key, rates, label, marker) in enumerate(tasks):
        ax = axes[i]

        # Plot evolution line
        ax.plot(epochs, rates, marker + '-', color=colors[task_key],
                linewidth=2, markersize=6, label=label)

        # Formatting
        ax.set_ylabel('Active Molecules (%)', fontsize=11)
        ax.set_title(f'{label} Activity Evolution',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)

        # Add final rate annotation
        if len(epochs) > 0:
            final_rate = rates[-1]
            ax.text(0.02, 0.95, f'Final: {final_rate:.1f}%',
                    transform=ax.transAxes, fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

        # Only add x-label to bottom plot
        if i == 2:
            ax.set_xlabel('Epoch', fontsize=12)

    # Add overall title
    fig.suptitle('MTB Antimicrobial Activity Evolution During Training',
                 fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.subplots_adjust(top=0.94)  # Make room for suptitle

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"MTB activity evolution plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_mtb_activity_distribution(results_dict, epoch=None, save_path=None):
    """
    Plot MTB activity distribution at a specific epoch showing probability distributions
    for all three tasks
    """
    # Find the specific epoch data or use the latest
    target_data = None
    if epoch is not None:
        # Try both integer key and string key
        for candidate_key in [epoch, f"mtb_eval_{epoch}"]:
            if candidate_key in results_dict and isinstance(results_dict[candidate_key], dict):
                if "mtb_eval" in results_dict[candidate_key]:
                    target_data = results_dict[candidate_key]["mtb_eval"]
                    break

    if target_data is None:
        # Use the latest epoch
        mtb_keys = [k for k in results_dict.keys()
                    if isinstance(results_dict.get(k), dict) and "mtb_eval" in results_dict.get(k, {})]
        if mtb_keys:
            latest_key = max(mtb_keys, key=lambda x: int(x) if isinstance(x, (int, float)) else 0)
            target_data = results_dict[latest_key]["mtb_eval"]
            epoch = int(latest_key) if isinstance(latest_key, (int, float)) else "Latest"

    if not target_data:
        print("No MTB evaluation data found for distribution plotting")
        return None

    # Extract probability data
    h37rv_probs = target_data.get('h37rv_probabilities', [])
    resistant_probs = target_data.get('resistant_probabilities', [])
    mdr_probs = target_data.get('mdr_probabilities', [])

    if not h37rv_probs:
        print("No MTB probability data available for distribution plotting")
        return None

    # Create subplot for each task
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    tasks = ['H37Rv (Drug-sensitive TB)', 'Resistant TB',
             'MDR-TB (Multi-drug resistant)']
    probs = [h37rv_probs, resistant_probs, mdr_probs]
    colors = ['#2E8B57', '#FF6347', '#4169E1']

    for i, (task, prob_data, color) in enumerate(zip(tasks, probs, colors)):
        ax = axes[i]

        # Create histogram of probabilities
        ax.hist(prob_data, bins=30, alpha=0.7, color=color,
                edgecolor='black', linewidth=0.5)

        # Add vertical line at 0.5 threshold
        ax.axvline(x=0.5, color='red', linestyle='--',
                   linewidth=2, label='Activity threshold (0.5)')

        # Calculate statistics
        mean_prob = np.mean(prob_data)
        active_count = sum(1 for p in prob_data if p > 0.5)
        active_rate = (active_count / len(prob_data)) * 100

        # Add statistics text
        stats_text = f'Mean prob: {mean_prob:.3f}\nActive: {active_count}/{len(prob_data)} ({active_rate:.1f}%)'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_xlabel('Prediction Probability', fontsize=10)
        ax.set_ylabel('Number of Molecules', fontsize=10)
        ax.set_title(f'{task} - Probability Distribution (Epoch {epoch})',
                     fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_xlim(0, 1)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"MTB activity distribution plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_h37rv_evolution(results_dict, save_path=None):
    """
    Plot H37Rv regression metric evolution over training epochs.

    Shows two panels:
      - Top:    % active molecules (MIC < 10 μM) per epoch
      - Bottom: mean mic_log per epoch (higher = more potent)
    """
    epochs = []
    active_rates = []
    mean_mic_logs = []

    for key, metrics in results_dict.items():
        if not isinstance(metrics, dict):
            continue
        if "h37rv_eval" in metrics:
            data = metrics["h37rv_eval"]
            if data is None:
                continue
            try:
                epoch = int(key) if isinstance(key, (int, float)) else int(str(key).split('_')[-1])
            except (ValueError, IndexError, AttributeError):
                continue
            epochs.append(epoch)
            active_rates.append(data.get('active_rate', 0.0))
            mean_mic_logs.append(data.get('mean_mic_log'))

    if not epochs:
        print("No H37Rv evaluation data found")
        return None

    sorted_data = sorted(zip(epochs, active_rates, mean_mic_logs))
    epochs, active_rates, mean_mic_logs = zip(*sorted_data)

    color = '#2E8B57'  # Sea Green

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    # --- Top: active rate ---
    ax1 = axes[0]
    ax1.plot(epochs, active_rates, 'o-', color=color, linewidth=2, markersize=6)
    ax1.set_ylabel('Active Molecules (%)', fontsize=11)
    ax1.set_title('H37Rv Active Rate (MIC < 10 μM)', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3)
    if active_rates:
        ax1.text(0.02, 0.95, f'Final: {active_rates[-1]:.1f}%',
                 transform=ax1.transAxes, fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

    # --- Bottom: mean mic_log ---
    ax2 = axes[1]
    valid_mic = [(e, v) for e, v in zip(epochs, mean_mic_logs) if v is not None]
    if valid_mic:
        ep_mic, mic_vals = zip(*valid_mic)
        ax2.plot(ep_mic, mic_vals, 's-', color='#4169E1', linewidth=2, markersize=6)
        ax2.axhline(y=-1.0, color='red', linestyle='--', linewidth=1.5,
                    label='Active threshold (mic_log = −1, MIC = 10 μM)')
        ax2.legend(fontsize=9)
        if mic_vals:
            ax2.text(0.02, 0.95, f'Final: {mic_vals[-1]:.3f}',
                     transform=ax2.transAxes, fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))
    ax2.set_ylabel('Mean mic_log (−log₁₀ MIC/μM)', fontsize=11)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_title('H37Rv Mean mic_log Evolution', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    fig.suptitle('H37Rv Regression Metric During Training',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"H37Rv evolution plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_h37rv_mic_distribution(results_dict, epoch=None, save_path=None):
    """
    Plot the MIC (mic_log) distribution of generated molecules at a specific epoch
    (defaults to the latest epoch with h37rv_eval data).
    """
    target_data = None
    target_epoch = epoch

    if epoch is not None:
        # Try both integer key and string key
        for candidate_key in [epoch, f"epoch_{epoch}"]:
            if candidate_key in results_dict and isinstance(results_dict[candidate_key], dict):
                if "h37rv_eval" in results_dict[candidate_key]:
                    target_data = results_dict[candidate_key]["h37rv_eval"]
                    break

    if target_data is None:
        h37rv_keys = [k for k in results_dict
                      if isinstance(results_dict.get(k), dict) and "h37rv_eval" in results_dict.get(k, {})]
        if not h37rv_keys:
            print("No H37Rv evaluation data found for MIC distribution plotting")
            return None
        latest_key = max(h37rv_keys,
                         key=lambda x: int(x) if isinstance(x, (int, float)) else 0)
        target_data = results_dict[latest_key]["h37rv_eval"]
        target_epoch = int(latest_key) if isinstance(latest_key, (int, float)) else "Latest"

    mic_log_values = target_data.get('mic_log', [])
    if not mic_log_values:
        print("No mic_log values available for distribution plotting")
        return None

    mic_uM_values = target_data.get('mic_uM', [])
    active_rate   = target_data.get('active_rate', 0.0)
    valid_count   = target_data.get('valid_count', len(mic_log_values))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- mic_log histogram ---
    ax1 = axes[0]
    ax1.hist(mic_log_values, bins=30, alpha=0.7, color='#2E8B57',
             edgecolor='black', linewidth=0.5)
    ax1.axvline(x=-1.0, color='red', linestyle='--', linewidth=2,
                label='Active threshold (−1)')
    active_count = sum(1 for v in mic_log_values if v > -1.0)
    stats = (f'n = {valid_count}\n'
             f'Mean mic_log: {np.mean(mic_log_values):.3f}\n'
             f'Active: {active_count}/{len(mic_log_values)} ({active_rate:.1f}%)')
    ax1.text(0.02, 0.98, stats, transform=ax1.transAxes, fontsize=10,
             va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax1.set_xlabel('mic_log (−log₁₀ MIC/μM)', fontsize=11)
    ax1.set_ylabel('Number of Molecules', fontsize=11)
    ax1.set_title(f'mic_log Distribution (Epoch {target_epoch})',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    # --- MIC (μM) histogram on log scale ---
    ax2 = axes[1]
    if mic_uM_values:
        positive_mic = [v for v in mic_uM_values if v > 0]
        if positive_mic:
            ax2.hist(positive_mic, bins=30, alpha=0.7, color='#4169E1',
                     edgecolor='black', linewidth=0.5)
            ax2.axvline(x=10.0, color='red', linestyle='--', linewidth=2,
                        label='Active threshold (10 μM)')
            ax2.set_xscale('log')
            ax2.set_xlabel('MIC (μM) — log scale', fontsize=11)
            ax2.set_ylabel('Number of Molecules', fontsize=11)
            ax2.set_title(f'MIC Distribution (Epoch {target_epoch})',
                          fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=9)

    plt.suptitle(f'H37Rv Predicted Activity — Epoch {target_epoch}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"H37Rv MIC distribution plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_sweetness_evolution(results_dict, save_path=None):
    """
    Plot sweetness score evolution over training epochs.

    Shows two panels:
      - Top:    % sweet molecules (score > 0.5) per epoch
      - Bottom: mean sweetness score per epoch
    """
    epochs = []
    mean_scores = []
    active_rates = []

    for key, metrics in results_dict.items():
        if not isinstance(metrics, dict):
            continue
        if "sweetness_eval" in metrics and metrics["sweetness_eval"] is not None:
            data = metrics["sweetness_eval"]
            try:
                epoch = int(key) if isinstance(key, (int, float)) else int(str(key).split('_')[-1])
            except (ValueError, IndexError, AttributeError):
                continue
            scores = np.array(data, dtype=float).flatten()
            if len(scores) == 0:
                continue
            epochs.append(epoch)
            mean_scores.append(float(scores.mean()))
            active_rates.append(float((scores > 0.5).mean() * 100))

    if not epochs:
        print("No sweetness evaluation data found")
        return None

    sorted_data = sorted(zip(epochs, mean_scores, active_rates))
    epochs, mean_scores, active_rates = zip(*sorted_data)

    color_active = '#FF69B4'   # Hot Pink
    color_mean   = '#C71585'   # Medium Violet Red

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax1 = axes[0]
    ax1.plot(epochs, active_rates, 'o-', color=color_active, linewidth=2, markersize=6)
    ax1.set_ylabel('Sweet Molecules (%)', fontsize=11)
    ax1.set_title('Sweetness Active Rate (score > 0.5)', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3)
    if active_rates:
        ax1.text(0.02, 0.95, f'Final: {active_rates[-1]:.1f}%',
                 transform=ax1.transAxes, fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

    ax2 = axes[1]
    ax2.plot(epochs, mean_scores, 's-', color=color_mean, linewidth=2, markersize=6)
    ax2.axhline(y=0.5, color='red', linestyle='--', linewidth=1.5,
                label='Activity threshold (0.5)')
    ax2.legend(fontsize=9)
    if mean_scores:
        ax2.text(0.02, 0.95, f'Final: {mean_scores[-1]:.3f}',
                 transform=ax2.transAxes, fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))
    ax2.set_ylabel('Mean Sweetness Score', fontsize=11)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_title('Mean Sweetness Score Evolution', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Sweetness Metric During Training',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sweetness evolution plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_generic_metric_evolution(results_dict, metric_key, label=None, save_path=None):
    """
    Generic evolution plot for any biological metric not in BIOLOGICAL_METRIC_PLOTS.

    Handles two shapes of stored data:
      - numpy array / list of floats  → plots mean score + active rate (> 0.5)
      - dict of scalar fields         → plots each numeric field on its own axes
    """
    if label is None:
        label = metric_key.replace('_eval', '').replace('_', ' ').title()

    epochs = []
    data_points = []

    for key, metrics in results_dict.items():
        if not isinstance(metrics, dict):
            continue
        if metric_key in metrics and metrics[metric_key] is not None:
            try:
                epoch = int(key) if isinstance(key, (int, float)) else int(str(key).split('_')[-1])
            except (ValueError, IndexError, AttributeError):
                continue
            epochs.append(epoch)
            data_points.append(metrics[metric_key])

    if not epochs:
        print(f"No data found for metric '{metric_key}'")
        return None

    sorted_pairs = sorted(zip(epochs, data_points))
    epochs, data_points = zip(*sorted_pairs)

    # Determine data shape from first point
    first = data_points[0]
    if isinstance(first, dict):
        # One subplot per numeric scalar field
        scalar_keys = [k for k, v in first.items() if isinstance(v, (int, float))]
        if not scalar_keys:
            print(f"No numeric scalar fields found in '{metric_key}' dict results")
            return None
        fig, axes = plt.subplots(len(scalar_keys), 1, figsize=(11, 4 * len(scalar_keys)),
                                 sharex=True, squeeze=False)
        for i, field in enumerate(scalar_keys):
            vals = [d.get(field) for d in data_points if isinstance(d, dict)]
            valid = [(e, v) for e, v in zip(epochs, vals) if v is not None]
            if valid:
                ep_v, val_v = zip(*valid)
                axes[i][0].plot(ep_v, val_v, 'o-', linewidth=2, markersize=6)
            axes[i][0].set_ylabel(field.replace('_', ' ').title(), fontsize=10)
            axes[i][0].grid(True, alpha=0.3)
            axes[i][0].set_title(field.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        axes[-1][0].set_xlabel('Epoch', fontsize=12)
    else:
        # Array / list → mean + active rate
        mean_vals  = [float(np.array(d, dtype=float).mean()) for d in data_points]
        active_vals = [float((np.array(d, dtype=float) > 0.5).mean() * 100) for d in data_points]

        fig, axes_raw = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
        axes_raw[0].plot(epochs, active_vals, 'o-', linewidth=2, markersize=6)
        axes_raw[0].set_ylabel('Active Molecules (%)', fontsize=11)
        axes_raw[0].set_title(f'{label} Active Rate (score > 0.5)', fontsize=12, fontweight='bold')
        axes_raw[0].set_ylim(0, 100)
        axes_raw[0].grid(True, alpha=0.3)

        axes_raw[1].plot(epochs, mean_vals, 's-', linewidth=2, markersize=6)
        axes_raw[1].axhline(y=0.5, color='red', linestyle='--', linewidth=1.5, label='Threshold (0.5)')
        axes_raw[1].legend(fontsize=9)
        axes_raw[1].set_ylabel('Mean Score', fontsize=11)
        axes_raw[1].set_xlabel('Epoch', fontsize=12)
        axes_raw[1].set_title(f'Mean {label} Score Evolution', fontsize=12, fontweight='bold')
        axes_raw[1].grid(True, alpha=0.3)

    fig.suptitle(f'{label} Evolution During Training',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"{label} evolution plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


# ---------------------------------------------------------------------------
# Registry: maps metric name() → evolution plot function.
# Add an entry here whenever a new biological metric is created.
# The TFL template auto-discovers this — no template edits needed.
# ---------------------------------------------------------------------------
BIOLOGICAL_METRIC_PLOTS = {
    'mtb_eval':       plot_mtb_activity_evolution,
    'h37rv_eval':     plot_h37rv_evolution,
    'sweetness_eval': plot_sweetness_evolution,
}
