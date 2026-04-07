import os
import numpy as np
import matplotlib.pyplot as plt


def create_chemical_space_tsne(generated_smiles, train_smiles, save_path=None,
                               title="Chemical Space Analysis", max_samples=2000):
    """
    Create t-SNE visualization of chemical space

    Args:
        generated_smiles: List of generated SMILES
        train_smiles: List of training SMILES
        save_path: Path to save the plot
        title: Plot title
        max_samples: Maximum number of molecules per dataset for t-SNE

    Returns:
        matplotlib.figure.Figure: The created figure
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdFingerprintGenerator
    from sklearn.manifold import TSNE
    from scipy.spatial.distance import cdist

    def smiles_to_fingerprints(smiles_list, max_samples=max_samples):
        """Convert SMILES to Morgan fingerprints"""
        _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
        fps = []
        valid_smiles = []

        # Sample if too many molecules
        if len(smiles_list) > max_samples:
            np.random.seed(42)  # For reproducibility
            indices = np.random.choice(
                len(smiles_list), max_samples, replace=False)
            smiles_list = [smiles_list[i] for i in indices]

        for smi in smiles_list:
            try:
                if smi is not None and smi.strip():  # Check for valid SMILES
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        fp = _morgan_gen.GetFingerprintAsBitVect(mol)
                        fps.append(list(fp))
                        valid_smiles.append(smi)
            except:
                continue
        return fps, valid_smiles

    print("Computing fingerprints for generated molecules...")
    gen_fps, valid_gen_smiles = smiles_to_fingerprints(generated_smiles)
    print("Computing fingerprints for training molecules...")
    train_fps, valid_train_smiles = smiles_to_fingerprints(train_smiles)

    if len(gen_fps) < 10 or len(train_fps) < 10:
        print(
            f"Insufficient valid molecules for t-SNE analysis: Generated={len(gen_fps)}, Training={len(train_fps)}")
        return None

    print(
        f"Performing t-SNE on {len(gen_fps)} generated and {len(train_fps)} training molecules...")

    # Combine data
    all_fps = np.array(gen_fps + train_fps)
    labels = ['Generated'] * len(gen_fps) + ['Training'] * len(train_fps)

    # Perform t-SNE
    perplexity = min(30, len(all_fps) // 4)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity,
                max_iter=1000, verbose=0)

    try:
        tsne_results = tsne.fit_transform(all_fps)
    except Exception as e:
        print(f"t-SNE failed: {e}")
        return None

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot training data first (so generated appears on top)
    train_mask = np.array(labels) == 'Training'
    gen_mask = np.array(labels) == 'Generated'

    scatter1 = ax.scatter(tsne_results[train_mask, 0], tsne_results[train_mask, 1],
                          c='lightblue', label='Training Set', alpha=0.6, s=20,
                          edgecolors='navy', linewidth=0.5)
    scatter2 = ax.scatter(tsne_results[gen_mask, 0], tsne_results[gen_mask, 1],
                          c='red', label='Generated', alpha=0.7, s=25,
                          edgecolors='darkred', linewidth=0.5)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    # Add statistics text box
    overlap_analysis = calculate_chemical_space_overlap(
        tsne_results[gen_mask], tsne_results[train_mask])
    stats_text = (f"Generated: {len(gen_fps)} molecules\n"
                  f"Training: {len(train_fps)} molecules\n"
                  f"Space Overlap: {overlap_analysis['overlap_percentage']:.1f}%")
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE plot saved to: {save_path}")

    return fig


def calculate_chemical_space_overlap(gen_points, train_points, threshold=2.0):
    """
    Calculate overlap between generated and training chemical spaces

    Args:
        gen_points: Generated molecules' t-SNE coordinates
        train_points: Training molecules' t-SNE coordinates
        threshold: Distance threshold for considering overlap

    Returns:
        dict: Overlap statistics
    """
    from scipy.spatial.distance import cdist

    if len(gen_points) == 0 or len(train_points) == 0:
        return {'overlap_percentage': 0, 'mean_distance_to_training': np.inf}

    # Calculate minimum distances from each generated point to training points
    distances = cdist(gen_points, train_points)
    min_distances = np.min(distances, axis=1)

    # Count points within threshold
    overlap_count = np.sum(min_distances < threshold)
    overlap_percentage = (overlap_count / len(gen_points)) * 100

    return {
        'overlap_count': overlap_count,
        'total_generated': len(gen_points),
        'overlap_percentage': overlap_percentage,
        'mean_distance_to_training': np.mean(min_distances)
    }


def plot_umap_scatter(Y_landmarks, Y_gen, out_path: str, epoch: int,
                      landmark_label="Training (landmarks)",
                      gen_label="Generated",
                      stats_text: str = ""):
    """
    Save a two-layer scatter plot:
      - landmarks (faint blue)
      - generated (red, on top)
    Attach a small stats box in the corner if provided.
    Point size and alpha scale down automatically for large backgrounds
    so the plot looks consistent whether 30k (intermediate) or 200k (final) points are passed.
    """
    n_bg = Y_landmarks.shape[0]
    if n_bg > 100_000:
        s_bg, alpha_bg = 3, 0.10
    elif n_bg > 30_000:
        s_bg, alpha_bg = 6, 0.15
    else:
        s_bg, alpha_bg = 10, 0.25

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(Y_landmarks[:, 0], Y_landmarks[:, 1],
               c='lightblue', alpha=alpha_bg, s=s_bg, edgecolors='none', label=landmark_label)
    ax.scatter(Y_gen[:, 0], Y_gen[:, 1],
               c='red', alpha=0.85, s=25, edgecolors='darkred', linewidth=0.5, label=gen_label)
    ax.set_title(
        f'Chemical Space (UMAP, stable frame) - Epoch {epoch}', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    if stats_text:
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_tsne_scatter(X_train_tsne, X_gen_tsne, out_path: str, epoch: int,
                      training_label="Training",
                      gen_label="Generated",
                      stats_text: str = ""):
    """
    Save a two-layer t-SNE scatter plot:
      - training data (blue)
      - generated molecules (red, on top)
    Attach a small stats box in the corner if provided.
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot training data first (background)
    ax.scatter(X_train_tsne[:, 0], X_train_tsne[:, 1],
               c='lightblue', alpha=0.6, s=15, edgecolors='navy',
               linewidth=0.3, label=training_label)

    # Plot generated molecules on top
    ax.scatter(X_gen_tsne[:, 0], X_gen_tsne[:, 1],
               c='red', alpha=0.8, s=25, edgecolors='darkred',
               linewidth=0.5, label=gen_label)

    ax.set_title(
        f'Chemical Space (t-SNE) - Epoch {epoch}', fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    if stats_text:
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
