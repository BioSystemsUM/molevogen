from pathlib import Path
from typing import Optional, Tuple
import glob


def _state_and_meta_paths(pth: Path) -> Tuple[Path, Path]:
    base = pth.with_suffix('')
    return base.with_suffix('.state.pt'), base.with_suffix('.meta.json')


def resolve_deepmolgen_results(results_dir: str, epoch: Optional[int] = None) -> Tuple[str, str, str]:
    """Resolve generative model files from a deepmolgen results directory.

    Args:
        results_dir: Absolute path to a deepmolgen results folder
                     (e.g. '.../results/2026-03-27_11-04-12_guacamol_mosesVAE_SMILES')
        epoch: Specific epoch to load. If None, uses the latest available.

    Returns:
        (modelConfigs_path, encoder_path, decoder_path)
    """
    rd = Path(results_dir)
    if not rd.exists():
        raise FileNotFoundError(f"Deepmolgen results directory not found: {rd}")

    # 1. modelConfigs.pkl
    configs_pkl = rd / "modelConfigs.pkl"
    if not configs_pkl.exists():
        raise FileNotFoundError(f"modelConfigs.pkl not found in {rd}")

    # 2. Find epoch checkpoint directory
    ckpt_parent = rd / "epoch_checkpoints"
    if not ckpt_parent.exists():
        raise FileNotFoundError(f"epoch_checkpoints/ not found in {rd}")

    if epoch is not None:
        epoch_dir = ckpt_parent / f"epoch_{epoch}"
        if not epoch_dir.exists():
            raise FileNotFoundError(
                f"epoch_{epoch}/ not found in {ckpt_parent}. "
                f"Available: {sorted(d.name for d in ckpt_parent.iterdir() if d.is_dir())}"
            )
    else:
        epoch_dirs = [d for d in ckpt_parent.iterdir()
                      if d.is_dir() and d.name.startswith('epoch_')]
        if not epoch_dirs:
            raise FileNotFoundError(f"No epoch_N directories in {ckpt_parent}")
        epoch_dir = max(epoch_dirs, key=lambda d: int(d.name.split('_', 1)[1]))

    # 3. Find encoder and decoder .state.pt files
    enc_files = sorted(epoch_dir.glob("*TORCH_enc_*.state.pt"))
    dec_files = sorted(epoch_dir.glob("*TORCH_dec_*.state.pt"))

    if not enc_files or not dec_files:
        raise FileNotFoundError(
            f"Could not find encoder/decoder .state.pt files in {epoch_dir}. "
            f"Contents: {[f.name for f in epoch_dir.iterdir()]}"
        )

    return str(configs_pkl), str(enc_files[0]), str(dec_files[0])


def find_epoch_checkpoint(model_path: str, epoch: Optional[int] = None) -> Tuple[str, str]:
    """Given a model_path, return encoder and decoder paths.

    Resolution order:
    1. epoch_checkpoints/epoch_N/ subfolder (.state.pt + .meta.json)
    2. Top-level .state.pt + .meta.json next to the given path
    3. The raw given path (legacy full-pickle fallback)

    Returns a tuple (encoder_path, decoder_path) as strings.
    """
    p = Path(model_path)
    parent = p.parent
    name = p.name

    # Determine encoder/decoder base names
    if 'TORCH_dec' in name:
        enc_name = name.replace('TORCH_dec', 'TORCH_enc')
        dec_name = name
    elif 'TORCH_enc' in name:
        enc_name = name
        dec_name = name.replace('TORCH_enc', 'TORCH_dec')
    else:
        enc_name = name
        dec_name = name

    def _try_state_meta(directory: Path) -> Optional[Tuple[str, str]]:
        """Check if state+meta files exist for enc/dec in the given dir."""
        enc_state, enc_meta = _state_and_meta_paths(directory / enc_name)
        dec_state, dec_meta = _state_and_meta_paths(directory / dec_name)
        if enc_state.exists() and enc_meta.exists() and dec_state.exists() and dec_meta.exists():
            return str(enc_state), str(dec_state)
        return None

    # 1. Try epoch_checkpoints/epoch_N/
    ckpt_parent = parent / 'epoch_checkpoints'
    if epoch is not None:
        epoch_dir = ckpt_parent / f'epoch_{epoch}'
        if epoch_dir.exists():
            result = _try_state_meta(epoch_dir)
            if result:
                return result
    else:
        if ckpt_parent.exists():
            epoch_dirs = [d for d in ckpt_parent.iterdir()
                         if d.is_dir() and d.name.startswith('epoch_')]
            if epoch_dirs:
                try:
                    latest = max(epoch_dirs, key=lambda d: int(d.name.split('_', 1)[1]))
                    result = _try_state_meta(latest)
                    if result:
                        return result
                except (ValueError, IndexError):
                    pass

    # 2. Try top-level state+meta files next to the given path
    result = _try_state_meta(parent)
    if result:
        return result

    # 3. Fallback: return raw paths (legacy pickle format)
    return str(parent / enc_name), str(parent / dec_name)
