import numpy as np
import matplotlib.pyplot as plt


def plot_generation_quality_metrics(results_dict, save_path=None):
    """
    Create comprehensive visualization of generation quality metrics

    Args:
        results_dict: Dictionary containing training results
        save_path: Path to save the plot

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    if 'generatedMetrics' not in results_dict:
        print("No generation metrics available")
        return None

    metrics = results_dict['generatedMetrics']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Molecular Generation Quality Assessment',
                 fontsize=16, fontweight='bold')

    # Quality metrics bar chart
    quality_metrics = []
    quality_values = []
    quality_colors = []

    if 'valid' in metrics:
        quality_metrics.append('Valid')
        quality_values.append(metrics['valid'])
        quality_colors.append(
            'green' if metrics['valid'] > 90 else 'orange' if metrics['valid'] > 80 else 'red')

    if 'unique' in metrics:
        quality_metrics.append('Unique')
        quality_values.append(metrics['unique'])
        quality_colors.append(
            'blue' if metrics['unique'] > 80 else 'orange' if metrics['unique'] > 60 else 'red')

    if 'novel' in metrics:
        quality_metrics.append('Novel')
        quality_values.append(metrics['novel'])
        quality_colors.append('purple')

    if quality_metrics:
        bars = ax1.bar(quality_metrics, quality_values,
                       color=quality_colors, alpha=0.7, edgecolor='black')
        ax1.set_title('Generation Quality Metrics', pad=25)
        ax1.set_ylabel('Percentage (%)')
        ax1.set_ylim(0, 100)
        ax1.grid(True, alpha=0.3)

        # Add value labels on bars
        for bar, value in zip(bars, quality_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')

    # Quality interpretation
    interpretation_text = "Quality Assessment:\n\n"

    if 'valid' in metrics:
        if metrics['valid'] > 90:
            interpretation_text += "✓ Excellent validity (>90%)\n"
        elif metrics['valid'] > 80:
            interpretation_text += "○ Good validity (80-90%)\n"
        else:
            interpretation_text += "✗ Low validity (<80%)\n"

    if 'unique' in metrics:
        if metrics['unique'] > 80:
            interpretation_text += "✓ Good uniqueness (>80%)\n"
        elif metrics['unique'] > 60:
            interpretation_text += "○ Moderate uniqueness (60-80%)\n"
        else:
            interpretation_text += "✗ Low uniqueness (<60%)\n"

    if 'novel' in metrics:
        interpretation_text += f"• Novelty: {metrics['novel']:.1f}%\n"

    interpretation_text += f"\nTotal Generated: {metrics.get('total_generated', 'N/A')}"

    ax2.text(0.05, 0.95, interpretation_text, transform=ax2.transAxes,
             verticalalignment='top', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    ax2.set_title('Interpretation Guide')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Generation quality plot saved to: {save_path}")

    return fig


def plot_generation_quality_evolution(results_dict, save_path=None):
    """
    Plot generation quality metrics (valid, unique, novel) evolution over training epochs.

    Args:
        results_dict: Dictionary with structure results['dicEvals']['generation_quality'][epoch] = metrics
        save_path: Optional path to save the plot

    Returns:
        matplotlib figure object or None if no data
    """
    try:
        # Extract generation quality data from dicEvals[epoch]['generation_quality']
        gen_quality_data = {}
        for epoch_key, epoch_val in results_dict.get('dicEvals', {}).items():
            if isinstance(epoch_val, dict) and 'generation_quality' in epoch_val and epoch_val['generation_quality'] is not None:
                gen_quality_data[epoch_key] = epoch_val['generation_quality']

        if not gen_quality_data:
            print("No generation quality data found for plotting")
            return None

        # Parse epochs and metrics
        epochs = []
        valid_scores = []
        unique_scores = []
        novel_scores = []

        for epoch_str, data in gen_quality_data.items():
            if isinstance(data, dict) and 'valid' in data:
                epochs.append(int(epoch_str))
                valid_scores.append(data.get('valid', 0))
                unique_scores.append(data.get('unique', 0))
                novel_scores.append(data.get('novel', 0))

        if not epochs:
            print("No valid generation quality epochs found")
            return None

        # Sort by epoch
        sorted_data = sorted(
            zip(epochs, valid_scores, unique_scores, novel_scores))
        epochs, valid_scores, unique_scores, novel_scores = zip(*sorted_data)

        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))

        # Plot lines with different styles
        ax.plot(epochs, valid_scores, 'o-', label='Valid (%)',
                color='green', linewidth=2, markersize=6)
        ax.plot(epochs, unique_scores, 's-', label='Unique (%)',
                color='blue', linewidth=2, markersize=6)
        ax.plot(epochs, novel_scores, '^-', label='Novel (%)',
                color='purple', linewidth=2, markersize=6)

        # Styling
        ax.set_xlabel('Training Epoch', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Generation Quality Evolution During Training',
                     fontsize=14, fontweight='bold')
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)

        # Add quality indicators
        ax.axhline(y=80, color='green', linestyle='--',
                   alpha=0.5, label='Good validity (80%+)')
        ax.axhline(y=90, color='blue', linestyle='--',
                   alpha=0.5, label='Good uniqueness (90%+)')
        ax.axhline(y=70, color='purple', linestyle='--',
                   alpha=0.5, label='Good novelty (70%+)')

        # Add final values as text
        if epochs:
            final_epoch = epochs[-1]
            final_valid = valid_scores[-1]
            final_unique = unique_scores[-1]
            final_novel = novel_scores[-1]

            ax.text(0.02, 0.98,
                    f'Final Quality (Epoch {final_epoch}):\n'
                    f'Valid: {final_valid:.1f}%\n'
                    f'Unique: {final_unique:.1f}%\n'
                    f'Novel: {final_novel:.1f}%',
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        plt.tight_layout()

        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Generation quality evolution plot saved to: {save_path}")

        return fig

    except Exception as e:
        print(f"Error creating generation quality evolution plot: {e}")
        return None


def plot_latent_space_analysis(results_dict, save_path=None):
    """
    Plot latent space analysis results

    Args:
        results_dict: Dictionary containing training results with latent_space_analysis data
        save_path: Path to save the plot

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    if 'dicEvals' not in results_dict:
        print("No latent space analysis data found")
        return None

    # Build {epoch: data} from dicEvals[epoch]['latent_space_analysis']
    latent_data = {}
    for epoch_key, epoch_val in results_dict['dicEvals'].items():
        if isinstance(epoch_val, dict) and 'latent_space_analysis' in epoch_val and epoch_val['latent_space_analysis'] is not None:
            latent_data[epoch_key] = epoch_val['latent_space_analysis']

    if not latent_data:
        print("No latent space analysis data found")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Latent Space Analysis During Training',
                 fontsize=16, fontweight='bold')

    epochs = []
    metrics = {
        'norm_mean': [], 'norm_std': [],
        'sparsity': [], 'dim_mean': [], 'dim_std': []
    }

    # Extract data
    for epoch, data in latent_data.items():
        if 'error' not in data and 'message' not in data:
            epochs.append(int(epoch))
            metrics['norm_mean'].append(data.get('latent_norm_mean', 0))
            metrics['norm_std'].append(data.get('latent_norm_std', 0))
            metrics['sparsity'].append(data.get('latent_sparsity', 0) * 100)
            metrics['dim_mean'].append(data.get('latent_dim_mean', 0))
            metrics['dim_std'].append(data.get('latent_dim_std', 0))

    if not epochs:
        print("No valid latent space data found")
        return None

    # Sort by epoch
    sorted_indices = np.argsort(epochs)
    epochs = [epochs[i] for i in sorted_indices]
    for key in metrics:
        metrics[key] = [metrics[key][i] for i in sorted_indices]

    # Plot latent vector norms
    axes[0].errorbar(epochs, metrics['norm_mean'], yerr=metrics['norm_std'],
                     fmt='o-', capsize=5, capthick=2, linewidth=2, color='blue', alpha=0.8)
    axes[0].set_title('Latent Vector Norms', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('L2 Norm')
    axes[0].grid(True, alpha=0.3)

    # Plot sparsity
    axes[1].plot(epochs, metrics['sparsity'], 'g-o',
                 linewidth=2, markersize=4, alpha=0.8)
    axes[1].set_title('Latent Space Sparsity', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Sparsity (%)')
    axes[1].grid(True, alpha=0.3)

    # Plot dimension statistics
    axes[2].errorbar(epochs, metrics['dim_mean'], yerr=metrics['dim_std'],
                     fmt='o-', capsize=5, capthick=2, linewidth=2, color='purple', alpha=0.8)
    axes[2].set_title('Latent Dimensions Statistics', fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Mean Activation')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Latent space analysis plot saved to: {save_path}")

    return fig


def plot_temperature_sweep(sweep_data, save_path=None):
    """
    Plot generation quality metrics across different sampling temperatures.

    Args:
        sweep_data: dict with 'sweep' key containing list of per-temperature results.
        save_path: Path to save the plot.

    Returns:
        matplotlib.figure.Figure
    """
    if not sweep_data or 'sweep' not in sweep_data:
        print("No temperature sweep data available")
        return None

    rows = [r for r in sweep_data['sweep'] if 'error' not in r]
    if not rows:
        print("All temperature sweep entries have errors")
        return None

    temps = [r['temperature'] for r in rows]
    valid = [r['valid'] for r in rows]
    unique = [r['unique'] for r in rows]
    novel = [r['novel'] for r in rows]
    scaff = [r['scaffold_diversity'] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Generation Quality vs Sampling Temperature',
                 fontsize=14, fontweight='bold')

    # Left panel: validity, uniqueness, novelty
    ax1.plot(temps, valid, 'o-', label='Valid %', color='green', linewidth=2, markersize=7)
    ax1.plot(temps, unique, 's-', label='Unique %', color='blue', linewidth=2, markersize=7)
    ax1.plot(temps, novel, '^-', label='Novel %', color='purple', linewidth=2, markersize=7)
    ax1.set_xlabel('Temperature')
    ax1.set_ylabel('Percentage (%)')
    ax1.set_ylim(0, 105)
    ax1.set_title('Validity · Uniqueness · Novelty')
    ax1.legend(loc='lower left')
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='T=1.0')

    # Right panel: scaffold diversity
    ax2.plot(temps, scaff, 'D-', color='darkorange', linewidth=2, markersize=7)
    ax2.set_xlabel('Temperature')
    ax2.set_ylabel('Scaffold Diversity')
    ax2.set_ylim(0, 1.05)
    ax2.set_title('Scaffold Diversity')
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Temperature sweep plot saved to: {save_path}")

    return fig
