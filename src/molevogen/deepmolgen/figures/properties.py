import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps


def plot_molecular_properties_evolution(results_dict, save_path=None):
    """
    Plot evolution of molecular properties during training

    Args:
        results_dict: Dictionary containing training results with molecular_properties data
        save_path: Path to save the plot (optional)

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    if 'dicEvals' not in results_dict:
        print("No molecular properties data found in results")
        return None

    # Build {epoch: data} from dicEvals[epoch]['molecular_properties']
    prop_data = {}
    for epoch_key, epoch_val in results_dict['dicEvals'].items():
        if isinstance(epoch_val, dict) and 'molecular_properties' in epoch_val and epoch_val['molecular_properties'] is not None:
            prop_data[epoch_key] = epoch_val['molecular_properties']

    if not prop_data:
        print("No molecular properties data found in results")
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Molecular Properties Evolution During Training',
                 fontsize=16, fontweight='bold')

    epochs = []
    properties = {
        'mw_gen': [], 'mw_train': [],
        'logp_gen': [], 'logp_train': [],
        'qed_gen': [], 'qed_train': [],
        'lipinski_gen': [], 'lipinski_train': []
    }

    # Extract data
    for epoch, data in prop_data.items():
        if 'error' not in data:  # Skip epochs with errors
            epochs.append(int(epoch))
            properties['mw_gen'].append(data.get('generated_mw_mean', -1000))
            properties['mw_train'].append(data.get('train_mw_mean', -1000))
            properties['logp_gen'].append(
                data.get('generated_logp_mean', -1000))
            properties['logp_train'].append(data.get('train_logp_mean', -1000))
            properties['qed_gen'].append(data.get('generated_qed_mean', -1000))
            properties['qed_train'].append(data.get('train_qed_mean', -1000))
            properties['lipinski_gen'].append(
                data.get('generated_lipinski_violations', -1000))
            properties['lipinski_train'].append(
                data.get('train_lipinski_violations', -1000))

    if not epochs:
        print("No valid molecular properties data found")
        return None

    # Sort by epoch
    sorted_indices = np.argsort(epochs)
    epochs = [epochs[i] for i in sorted_indices]
    for key in properties:
        properties[key] = [properties[key][i] for i in sorted_indices]

    # Plot Molecular Weight
    axes[0, 0].plot(epochs, properties['mw_gen'], 'r-o', label='Generated',
                    markersize=4, linewidth=2, alpha=0.8)
    axes[0, 0].axhline(y=np.mean(properties['mw_train']) if properties['mw_train'] else 0,
                       color='blue', linestyle='--', linewidth=2, label='Training Mean', alpha=0.7)
    axes[0, 0].set_title('Molecular Weight Distribution',
                         fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MW (Da)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot LogP
    axes[0, 1].plot(epochs, properties['logp_gen'], 'r-o', label='Generated',
                    markersize=4, linewidth=2, alpha=0.8)
    axes[0, 1].axhline(y=np.mean(properties['logp_train']) if properties['logp_train'] else 0,
                       color='blue', linestyle='--', linewidth=2, label='Training Mean', alpha=0.7)
    axes[0, 1].set_title('Lipophilicity (LogP)',
                         fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('LogP')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot QED
    axes[1, 0].plot(epochs, properties['qed_gen'], 'r-o', label='Generated',
                    markersize=4, linewidth=2, alpha=0.8)
    axes[1, 0].axhline(y=np.mean(properties['qed_train']) if properties['qed_train'] else 0,
                       color='blue', linestyle='--', linewidth=2, label='Training Mean', alpha=0.7)
    axes[1, 0].set_title('Drug-likeness (QED)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('QED Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot Lipinski Violations
    axes[1, 1].plot(epochs, properties['lipinski_gen'], 'r-o', label='Generated',
                    markersize=4, linewidth=2, alpha=0.8)
    axes[1, 1].axhline(y=np.mean(properties['lipinski_train']) if properties['lipinski_train'] else 0,
                       color='blue', linestyle='--', linewidth=2, label='Training Mean', alpha=0.7)
    axes[1, 1].set_title('Lipinski Rule Violations',
                         fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Violations (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Molecular properties plot saved to: {save_path}")

    return fig


def create_molecular_properties_summary_table(results_dict, save_path=None):
    """
    Create a comprehensive summary table of molecular properties and training results

    Args:
        results_dict: Dictionary containing training results
        save_path: Path to save the table visualization

    Returns:
        pandas.DataFrame: Summary table
    """
    import pandas as pd

    summary_data = []

    # Basic generation metrics
    if 'generatedMetrics' in results_dict:
        gen_metrics = results_dict['generatedMetrics']
        summary_data.extend([
            ['Generation Quality', ''],
            ['Total Generated', gen_metrics.get('total_generated', 'N/A')],
            ['Valid SMILES (%)', f"{gen_metrics.get('valid', 'N/A'):.1f}" if isinstance(
                gen_metrics.get('valid'), (int, float)) else 'N/A'],
            ['Unique Molecules (%)', f"{gen_metrics.get('unique', 'N/A'):.1f}" if isinstance(
                gen_metrics.get('unique'), (int, float)) else 'N/A'],
            ['Novel Molecules (%)', f"{gen_metrics.get('novel', 'N/A'):.1f}" if isinstance(
                gen_metrics.get('novel'), (int, float)) else 'N/A'],
        ])

    # Final molecular properties (if available)
    if 'dicEvals' in results_dict:
        prop_data = {}
        for epoch_key, epoch_val in results_dict['dicEvals'].items():
            if isinstance(epoch_val, dict) and 'molecular_properties' in epoch_val and epoch_val['molecular_properties'] is not None:
                prop_data[epoch_key] = epoch_val['molecular_properties']
        if prop_data:
            # Get the last epoch's data
            last_epoch = max(prop_data.keys(), key=int)
            final_props = prop_data[last_epoch]

            if 'error' not in final_props:
                summary_data.extend([
                    ['', ''],  # Separator
                    ['Molecular Properties', ''],
                    ['Mean Molecular Weight (Da)',
                     f"{final_props.get('generated_mw_mean', 0):.1f}"],
                    ['Mean LogP',
                        f"{final_props.get('generated_logp_mean', 0):.2f}"],
                    ['Mean QED Score',
                        f"{final_props.get('generated_qed_mean', 0):.3f}"],
                    ['Lipinski Violations (%)',
                     f"{final_props.get('generated_lipinski_violations', 0):.1f}"],
                    ['Training Set Size', final_props.get(
                        'explanation', {}).get('training_set_size', 'N/A')],
                ])

    # Model configuration
    if 'configs' in results_dict:
        config = results_dict['configs']
        train_config = config.get('trainConfigs', {})

        summary_data.extend([
            ['', ''],  # Separator
            ['Model Configuration', ''],
            ['Architecture', config.get('model', 'N/A')],
            ['Molecular Notation', config.get('notation', 'N/A')],
            ['Dataset', config.get('dataset', 'N/A')],
            ['Training Epochs', train_config.get('epochs', 'N/A')],
            ['Batch Size', train_config.get('batchSize', 'N/A')],
            ['Metrics Used', ', '.join(
                [str(m) for m in train_config.get('metrics', [])])],
        ])

    # Training performance
    if 'dicTrain' in results_dict:
        train_data = results_dict['dicTrain']
        if 'loss' in train_data and train_data['loss']:
            final_loss = train_data['loss'][-1]
            summary_data.extend([
                ['', ''],
                ['Training Performance', ''],
                ['Final Loss', f"{final_loss:.6f}"],
                ['Total Epochs Trained', len(train_data['loss'])],
            ])

    # Create DataFrame
    df = pd.DataFrame(summary_data, columns=['Metric', 'Value'])

    if save_path:
        # Save as CSV
        csv_path = save_path.replace('.png', '.csv') if save_path.endswith(
            '.png') else save_path + '.csv'
        df.to_csv(csv_path, index=False)

        # Create visual table
        fig, ax = plt.subplots(
            figsize=(12, max(len(summary_data) * 0.4 + 2, 8)))
        ax.axis('tight')
        ax.axis('off')

        # Create table
        table = ax.table(cellText=df.values.tolist(), colLabels=df.columns.tolist(),
                         cellLoc='left', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.8)

        # Style the table
        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#2E86AB')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # Highlight section headers
        section_headers = ['Generation Quality', 'Molecular Properties',
                           'Model Configuration', 'Training Performance']
        for i, (metric, value) in enumerate(df.values):
            if metric in section_headers:
                table[(i+1, 0)].set_facecolor('#A23B72')
                table[(i+1, 0)].set_text_props(weight='bold', color='white')
                table[(i+1, 1)].set_facecolor('#A23B72')
            elif value == '' and metric == '':  # Separator rows
                table[(i+1, 0)].set_facecolor('#f0f0f0')
                table[(i+1, 1)].set_facecolor('#f0f0f0')

        plt.title('Training Results Summary',
                  fontsize=16, fontweight='bold', pad=20)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Summary table saved to: {save_path}")
        print(f"Summary data saved to: {csv_path}")

    return df


def plot_dual_molecular_properties(results_dict, save_path=None):
    """
    Plot dual molecular properties comparison showing generated molecules
    vs both pre-training (GuacaMol) and transfer learning (MTB) datasets
    """
    # Parse dual molecular properties data
    dual_data = []
    epochs = []

    for key, metrics in results_dict.items():
        if "molecular_properties_dual" in metrics:
            try:
                epoch = int(key.split('_')[-1])
                epochs.append(epoch)
                dual_data.append(metrics["molecular_properties_dual"])
            except ValueError:
                continue

    if not dual_data:
        print("No dual molecular properties data found")
        return None

    # Sort by epoch
    sorted_data = sorted(zip(epochs, dual_data))
    epochs, dual_data = zip(*sorted_data)

    # Extract properties for plotting
    properties = ['mw', 'logp', 'qed']
    property_names = ['Molecular Weight', 'LogP', 'QED']

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()

    colors = {
        'generated': '#2E8B57',  # Sea Green
        'pretraining': '#1E90FF',  # Dodger Blue
        'tfl': '#FF6347'  # Tomato Red
    }

    for i, (prop, prop_name) in enumerate(zip(properties, property_names)):
        if i >= len(axes) - 1:  # Save last subplot for Lipinski violations
            break

        ax = axes[i]

        # Extract values for this property
        gen_values = [data.get(f'generated_{prop}_mean', 0)
                      for data in dual_data]
        pre_values = [
            data.get(f'pre-training_{prop}_mean', 0) for data in dual_data]
        tfl_values = [data.get(f'tfl_{prop}_mean', 0) for data in dual_data]

        # Plot lines
        ax.plot(epochs, gen_values, 'o-', color=colors['generated'],
                linewidth=2, markersize=6, label='Generated')
        ax.plot(epochs, pre_values, 's-', color=colors['pretraining'],
                linewidth=2, markersize=6, label='Pre-training (GuacaMol)')
        ax.plot(epochs, tfl_values, '^-', color=colors['tfl'],
                linewidth=2, markersize=6, label='TFL Dataset (MTB)')

        ax.set_xlabel('Epoch')
        ax.set_ylabel(f'{prop_name} (Mean)')
        ax.set_title(f'{prop_name} Evolution During Transfer Learning')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Lipinski violations subplot
    ax = axes[3]
    gen_lipinski = [data.get('generated_lipinski_violations', 0)
                    for data in dual_data]
    pre_lipinski = [data.get('pre-training_lipinski_violations', 0)
                    for data in dual_data]
    tfl_lipinski = [data.get('tfl_lipinski_violations', 0)
                    for data in dual_data]

    ax.plot(epochs, gen_lipinski, 'o-', color=colors['generated'],
            linewidth=2, markersize=6, label='Generated')
    ax.plot(epochs, pre_lipinski, 's-', color=colors['pretraining'],
            linewidth=2, markersize=6, label='Pre-training (GuacaMol)')
    ax.plot(epochs, tfl_lipinski, '^-', color=colors['tfl'],
            linewidth=2, markersize=6, label='TFL Dataset (MTB)')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Lipinski Violations (%)')
    ax.set_title('Lipinski Violations During Transfer Learning')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Dual molecular properties plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_dual_property_distributions(results_dict, epoch=None, save_path=None):
    """
    Plot distribution comparisons at a specific epoch showing generated vs
    pre-training and TFL datasets
    """
    # Find the specific epoch data or use the latest
    target_data = None
    if epoch is not None:
        key = f"molecular_properties_dual_{epoch}"
        if key in results_dict:
            target_data = results_dict[key]["molecular_properties_dual"]

    if target_data is None:
        # Use the latest epoch
        dual_keys = [k for k in results_dict.keys(
        ) if "molecular_properties_dual" in results_dict.get(k, {})]
        if dual_keys:
            latest_key = max(dual_keys, key=lambda x: int(
                x.split('_')[-1]) if x.split('_')[-1].isdigit() else 0)
            target_data = results_dict[latest_key]["molecular_properties_dual"]
            epoch = int(latest_key.split(
                '_')[-1]) if latest_key.split('_')[-1].isdigit() else "Latest"

    if not target_data:
        print("No dual molecular properties data found for plotting")
        return None

    # Create comparison bar plots
    properties = ['mw', 'logp', 'qed', 'lipinski_violations']
    property_names = ['Molecular Weight',
                      'LogP', 'QED', 'Lipinski Violations (%)']

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()

    colors = ['#2E8B57', '#1E90FF', '#FF6347']  # Generated, Pre-training, TFL
    labels = ['Generated', 'Pre-training\n(GuacaMol)', 'TFL Dataset\n(MTB)']

    for i, (prop, prop_name) in enumerate(zip(properties, property_names)):
        ax = axes[i]

        # Get mean values for each dataset
        if prop == 'lipinski_violations':
            generated = target_data.get(f'generated_{prop}', 0)
            pretraining = target_data.get(f'pre-training_{prop}', 0)
            tfl = target_data.get(f'tfl_{prop}', 0)
        else:
            generated = target_data.get(f'generated_{prop}_mean', 0)
            pretraining = target_data.get(f'pre-training_{prop}_mean', 0)
            tfl = target_data.get(f'tfl_{prop}_mean', 0)

        values = [generated, pretraining, tfl]
        bars = ax.bar(range(len(values)), values, color=colors, alpha=0.8)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.2f}', ha='center', va='bottom', fontsize=10)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=0, ha='center')
        ax.set_ylabel(prop_name)
        ax.set_title(f'{prop_name} Comparison (Epoch {epoch})')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'Molecular Properties: Generated vs Training Datasets (Epoch {epoch})',
                 fontsize=16, y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Dual property distributions plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_raincloud_molecular_distributions(results_dict, epoch=None, save_path=None):
    """
    Create raincloud plots showing full distributions of molecular properties
    comparing TFL training dataset vs generated molecules (with SAScore)
    """
    from scipy import stats

    # Find the specific epoch data or use the latest
    target_data = None
    if epoch is not None:
        key = f"molecular_properties_dual_{epoch}"
        if key in results_dict:
            target_data = results_dict[key]["molecular_properties_dual"]

    if target_data is None:
        # Use the latest epoch
        dual_keys = [k for k in results_dict.keys(
        ) if "molecular_properties_dual" in results_dict.get(k, {})]
        if dual_keys:
            latest_key = max(dual_keys, key=lambda x: int(
                x.split('_')[-1]) if x.split('_')[-1].isdigit() else 0)
            target_data = results_dict[latest_key]["molecular_properties_dual"]
            epoch = int(latest_key.split(
                '_')[-1]) if latest_key.split('_')[-1].isdigit() else "Latest"

    if not target_data:
        print("No dual molecular properties data found for raincloud plotting")
        return None

    # Check if we have the detailed distribution data (not just means)
    if 'tfl_molecules_data' not in target_data or 'generated_molecules_data' not in target_data:
        print("Detailed molecular data not available for raincloud plots")
        print("This requires raw molecular data, not just summary statistics")
        return None

    # Extract the raw data
    tfl_data = target_data['tfl_molecules_data']
    gen_data = target_data['generated_molecules_data']

    properties = ['mw', 'logp', 'qed', 'sascore']
    property_names = ['Molecular Weight (Da)', 'LogP', 'QED', 'SAScore']

    # Set up the plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    colors = ['#FF6347', '#2E8B57']  # TFL (Tomato), Generated (Sea Green)
    labels = ['TFL Dataset\n(MTB)', 'Generated']

    for i, (prop, prop_name) in enumerate(zip(properties, property_names)):
        ax = axes[i]

        # Get property values
        tfl_values = np.array(tfl_data.get(prop, []))
        gen_values = np.array(gen_data.get(prop, []))

        if len(tfl_values) == 0 or len(gen_values) == 0:
            ax.text(0.5, 0.5, f'No data available\nfor {prop_name}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title(f'{prop_name} Distribution')
            continue

        # Create raincloud plot
        positions = [1, 2]
        data = [tfl_values, gen_values]

        # Violin plots (cloud part)
        parts = ax.violinplot(data, positions=positions, widths=0.6, showmeans=False,
                              showextrema=False, showmedians=False)

        for i_part, (part, color) in enumerate(zip(parts['bodies'], colors)):
            part.set_facecolor(color)
            part.set_alpha(0.6)

        # Box plots (rain part - showing quartiles)
        bp = ax.boxplot(data, positions=positions, widths=0.3, patch_artist=True,
                        boxprops=dict(alpha=0.8), medianprops=dict(color='black', linewidth=2))

        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)

        # Scatter plots (individual points - jittered)
        for pos, values, color, label in zip(positions, data, colors, labels):
            # Sample if too many points
            if len(values) > 500:
                sample_idx = np.random.choice(len(values), 500, replace=False)
                values = values[sample_idx]

            jitter = np.random.normal(0, 0.05, len(values))
            ax.scatter(pos + jitter, values, alpha=0.4, s=20, color=color,
                       edgecolors='white', linewidth=0.5)

        # Calculate statistics
        tfl_mean = np.mean(tfl_values)
        gen_mean = np.mean(gen_values)
        tfl_std = np.std(tfl_values)
        gen_std = np.std(gen_values)

        # Statistical test (Mann-Whitney U for non-parametric comparison)
        try:
            _, p_value = stats.mannwhitneyu(
                tfl_values, gen_values, alternative='two-sided')
            p_text = f'p={p_value:.2e}' if p_value < 0.001 else f'p={p_value:.3f}'
        except Exception:
            p_text = 'p=N/A'

        # Add statistics text
        stats_text = f'TFL: μ={tfl_mean:.2f}±{tfl_std:.2f}\nGen: μ={gen_mean:.2f}±{gen_std:.2f}\n{p_text}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # Formatting
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_ylabel(prop_name)
        ax.set_title(f'{prop_name} Distribution (Epoch {epoch})')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'Molecular Property Distributions: TFL vs Generated (Epoch {epoch})',
                 fontsize=16, y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Raincloud distributions plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_multi_epoch_raincloud_distributions(results_dict, save_path=None):
    """
    Create raincloud plots showing TFL dataset vs multiple epochs of generated molecules
    TFL distribution is shown once, generated distributions from all available epochs are overlaid
    """

    # Find all epochs with molecular_properties_dual data containing detailed distributions
    epoch_data = {}
    tfl_data = None

    for key, data in results_dict.items():
        if isinstance(data, dict) and "molecular_properties_dual" in data:
            dual_data = data["molecular_properties_dual"]
            if (dual_data and isinstance(dual_data, dict) and
                    'generated_molecules_data' in dual_data and 'tfl_molecules_data' in dual_data):

                # Extract epoch number from key
                try:
                    epoch = int(key.split('_')[-1])
                    epoch_data[epoch] = dual_data['generated_molecules_data']

                    # Store TFL data (same across all epochs)
                    if tfl_data is None:
                        tfl_data = dual_data['tfl_molecules_data']
                except ValueError:
                    continue

    if not epoch_data or tfl_data is None:
        print("No multi-epoch molecular properties data found for raincloud plotting")
        return None

    available_epochs = sorted(epoch_data.keys())
    print(
        f"Creating multi-epoch raincloud plots for epochs: {available_epochs}")

    properties = ['mw', 'logp', 'qed', 'sascore']
    property_names = ['Molecular Weight (Da)', 'LogP', 'QED', 'SAScore']

    # Set up the plot
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    # Color scheme: TFL is red, generated epochs use a color gradient
    tfl_color = '#FF6347'  # Tomato for TFL
    gen_colors = colormaps['viridis'](np.linspace(0.2, 0.8, len(available_epochs)))

    for i, (prop, prop_name) in enumerate(zip(properties, property_names)):
        ax = axes[i]

        # Get TFL property values
        tfl_values = np.array(tfl_data.get(prop, []))

        if len(tfl_values) == 0:
            ax.text(0.5, 0.5, f'No TFL data available\nfor {prop_name}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title(f'{prop_name} Distribution')
            continue

        # Plot TFL distribution (violin + box + scatter)
        tfl_position = 1

        # TFL Violin plot
        tfl_violin = ax.violinplot([tfl_values], positions=[tfl_position], widths=0.8,
                                   showmeans=False, showextrema=False, showmedians=False)
        tfl_violin['bodies'][0].set_facecolor(tfl_color)
        tfl_violin['bodies'][0].set_alpha(0.7)

        # TFL Box plot
        tfl_box = ax.boxplot([tfl_values], positions=[tfl_position], widths=0.4,
                             patch_artist=True, boxprops=dict(alpha=0.8),
                             medianprops=dict(color='black', linewidth=2))
        tfl_box['boxes'][0].set_facecolor(tfl_color)

        # TFL Scatter (sample if too many points)
        tfl_sample = tfl_values
        if len(tfl_values) > 300:
            sample_idx = np.random.choice(len(tfl_values), 300, replace=False)
            tfl_sample = tfl_values[sample_idx]

        jitter = np.random.normal(0, 0.06, len(tfl_sample))
        ax.scatter(tfl_position + jitter, tfl_sample, alpha=0.5, s=15,
                   color=tfl_color, edgecolors='white', linewidth=0.3, label='TFL Dataset')

        # Plot Generated distributions for each epoch
        gen_positions = np.linspace(
            2.5, 2.5 + (len(available_epochs)-1)*0.8, len(available_epochs))

        for j, (epoch, gen_color) in enumerate(zip(available_epochs, gen_colors)):
            gen_values = np.array(epoch_data[epoch].get(prop, []))

            if len(gen_values) == 0:
                continue

            pos = gen_positions[j]

            # Generated Violin plot (smaller width for multiple epochs)
            gen_violin = ax.violinplot([gen_values], positions=[pos], widths=0.6,
                                       showmeans=False, showextrema=False, showmedians=False)
            gen_violin['bodies'][0].set_facecolor(gen_color)
            gen_violin['bodies'][0].set_alpha(0.6)

            # Generated Box plot
            gen_box = ax.boxplot([gen_values], positions=[pos], widths=0.3,
                                 patch_artist=True, boxprops=dict(alpha=0.7),
                                 medianprops=dict(color='black', linewidth=1.5))
            gen_box['boxes'][0].set_facecolor(gen_color)

            # Generated Scatter (sample if too many points)
            gen_sample = gen_values
            if len(gen_values) > 200:
                sample_idx = np.random.choice(
                    len(gen_values), 200, replace=False)
                gen_sample = gen_values[sample_idx]

            jitter = np.random.normal(0, 0.04, len(gen_sample))
            ax.scatter(pos + jitter, gen_sample, alpha=0.4, s=12,
                       color=gen_color, edgecolors='white', linewidth=0.2,
                       label=f'Gen Epoch {epoch}' if i == 0 else "")  # Only label once

        # Statistics text for TFL
        tfl_mean = np.mean(tfl_values)
        tfl_std = np.std(tfl_values)
        stats_text = f'TFL: μ={tfl_mean:.2f}±{tfl_std:.2f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10, fontweight='bold',
                va='top', bbox=dict(boxstyle='round', facecolor=tfl_color, alpha=0.3))

        # Formatting
        all_positions = [tfl_position] + list(gen_positions)
        epoch_labels = ['TFL Dataset'] + \
            [f'Epoch {e}' for e in available_epochs]

        ax.set_xticks(all_positions)
        ax.set_xticklabels(epoch_labels, rotation=45, ha='right')
        ax.set_ylabel(prop_name)
        ax.set_title(f'{prop_name} Distribution Evolution', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # Add legend only to first subplot
        if i == 0:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)

    plt.suptitle('Molecular Property Distributions: TFL Dataset vs Generated Molecules Across Epochs',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.94, right=0.85)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(
            f"Multi-epoch raincloud distributions plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig
