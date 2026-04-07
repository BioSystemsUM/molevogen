from pathlib import Path
import json
from typing import Optional, Tuple


def _state_and_meta_paths(pth: Path) -> Tuple[Path, Path]:
    base = pth.with_suffix('')
    return base.with_suffix('.state.pt'), base.with_suffix('.meta.json')


def find_epoch_checkpoint(model_path: str, epoch: Optional[int] = None) -> Tuple[str, str]:
    """Given a model_path (legacy filename or base), return encoder and decoder paths.

    Behavior:
    - If epoch is provided, prefer files inside `epoch_{epoch}/` subfolder.
    - If epoch is None, try to find the latest epoch_N subfolder and prefer that.
    - If no epoch subfolder or state/meta found, fall back to the legacy top-level names.

    Returns a tuple (encoder_path, decoder_path) — these are strings suitable to pass
    to model.createModel(modelDir=...)
    """
    p = Path(model_path)
    parent = p.parent

    def legacy_names() -> Tuple[str, str]:
        # keep original naming conventions used elsewhere: replace TORCH in name
        name = p.name
        enc = str(parent / name.replace('TORCH_dec', 'TORCH_enc')) if 'TORCH_dec' in name else str(p)
        dec = str(parent / name.replace('TORCH_enc', 'TORCH_dec')) if 'TORCH_enc' in name else str(p)
        return enc, dec

    # search for epoch directories (checkpoints saved under epoch_checkpoints/epoch_N/)
    ckpt_parent = parent / 'epoch_checkpoints'
    if epoch is not None:
        epoch_dir = ckpt_parent / f'epoch_{epoch}'
        if epoch_dir.exists():
            # try to resolve encoder/decoder filenames inside epoch dir
            enc_legacy, dec_legacy = legacy_names()
            enc_path = epoch_dir / Path(enc_legacy).name
            dec_path = epoch_dir / Path(dec_legacy).name
            # prefer state/meta format when present
            enc_state, enc_meta = _state_and_meta_paths(enc_path)
            dec_state, dec_meta = _state_and_meta_paths(dec_path)
            if enc_state.exists() and enc_meta.exists() and dec_state.exists() and dec_meta.exists():
                return str(enc_state), str(dec_state)
            # fallback to legacy pickles inside epoch folder
            if enc_path.exists() and dec_path.exists():
                return str(enc_path), str(dec_path)

    else:
        # try to find latest epoch_N folder inside epoch_checkpoints/
        epochs = [d for d in ckpt_parent.iterdir() if d.is_dir() and d.name.startswith('epoch_')] if ckpt_parent.exists() else []
        if epochs:
            # select max epoch by integer suffix
            try:
                latest = max(epochs, key=lambda d: int(d.name.split('_', 1)[1]))
                # attempt same logic as above
                enc_legacy, dec_legacy = legacy_names()
                enc_path = latest / Path(enc_legacy).name
                dec_path = latest / Path(dec_legacy).name
                enc_state, enc_meta = _state_and_meta_paths(enc_path)
                dec_state, dec_meta = _state_and_meta_paths(dec_path)
                if enc_state.exists() and enc_meta.exists() and dec_state.exists() and dec_meta.exists():
                    return str(enc_state), str(dec_state)
                if enc_path.exists() and dec_path.exists():
                    return str(enc_path), str(dec_path)
            except Exception:
                pass

    # final fallback: return legacy top-level names (could be a single file path used by createModel)
    return legacy_names()
