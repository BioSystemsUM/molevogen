"""
H37Rv Regression Prediction API - Deployment Package
Standalone deployment: SMILES → mic_log / MIC_uM predictions.

This module uses a cross-environment subprocess pattern:
  outer env (any) → spawns predinhib env → runs reg_model.py → returns JSON results.

Quick start:
    from reg_api import predict

    result = predict("NNC(=O)c1ccncc1")          # single SMILES
    result = predict(["CCO", "NNC(=O)c1ccncc1"]) # batch

    # result = {'mic_log': [...], 'mic_uM': [...], 'active': [...]}
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Union

from utils import (
    conda_executable,
    ensure_predinhib_env,
    find_predinhib_python,
    ensure_kpgt_env,
    find_kpgt_root,
    find_kpgt_python,
    find_kpgt_model,
)


class H37RvPredictor:
    """
    Standalone H37Rv regression predictor.

    Wraps the cross-environment subprocess call so that the model runs inside
    the predinhib conda environment regardless of which environment the caller
    is running in.
    """

    def __init__(
        self,
        deployment_dir=None,
        checkpoint_path=None,
        predinhib_python=None,
        kpgt_root=None,
        kpgt_env_python=None,
        kpgt_model_path=None,
        gpu=0,
        device="cpu",
    ):
        # --- Locate deployment directory ---
        if deployment_dir is None:
            current_dir = Path(__file__).parent
            if (current_dir / "checkpoints").exists():
                deployment_dir = current_dir
            elif (current_dir / "h37rv_reg_deployment").exists():
                deployment_dir = current_dir / "h37rv_reg_deployment"
            else:
                raise FileNotFoundError(
                    "Could not find deployment directory with a 'checkpoints' folder."
                )
        self.deployment_dir = Path(deployment_dir)

        # --- Locate checkpoint ---
        if checkpoint_path is not None:
            self.checkpoint_path = Path(checkpoint_path)
        else:
            ckpt_dir = self.deployment_dir / "checkpoints"
            candidates = sorted(ckpt_dir.glob("*.ckpt"))
            if not candidates:
                raise FileNotFoundError(
                    f"No .ckpt files found in {ckpt_dir}. "
                    "Please copy your best model checkpoint there."
                )
            self.checkpoint_path = candidates[-1]

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        # --- Environment paths (auto-install predinhib if needed) ---
        if predinhib_python is not None:
            self.predinhib_python = predinhib_python
        else:
            ensure_predinhib_env(self.deployment_dir)
            self.predinhib_python = find_predinhib_python()
        if kpgt_root is not None and kpgt_env_python is not None:
            self.kpgt_root = kpgt_root
            self.kpgt_env_python = kpgt_env_python
        else:
            ensure_kpgt_env(self.deployment_dir)
            self.kpgt_root = kpgt_root or find_kpgt_root()
            self.kpgt_env_python = kpgt_env_python or find_kpgt_python()
        self.kpgt_model_path = kpgt_model_path or find_kpgt_model(self.kpgt_root)
        self.gpu = gpu
        self.device = device

        print(f"✅ H37Rv Predictor initialized")
        print(f"   Deployment dir : {self.deployment_dir}")
        print(f"   Checkpoint     : {self.checkpoint_path.name}")

    # ------------------------------------------------------------------
    # Core subprocess runner
    # ------------------------------------------------------------------

    def _run_prediction(self, smiles_list: List[str]) -> dict:
        config = {
            "checkpoint_path": str(self.checkpoint_path),
            "kpgt_root": str(self.kpgt_root),
            "kpgt_env_python": str(self.kpgt_env_python),
            "kpgt_model_path": str(self.kpgt_model_path),
            "gpu": self.gpu,
            "device": self.device,
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"smiles": smiles_list, "config": config}, f)
            input_file = f.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            output_file = f.name

        script_content = f'''
import json, sys, os
sys.path.append("{self.deployment_dir}")
from reg_model import SMILESRegressorPredictor

def main():
    with open("{input_file}", "r") as f:
        data = json.load(f)
    smiles = data["smiles"]
    config = data["config"]
    try:
        predictor = SMILESRegressorPredictor(**config)
        results = predictor.predict_smiles(smiles)
        with open("{output_file}", "w") as f:
            json.dump(results, f)
    except Exception as e:
        import traceback
        error_data = {{"error": str(e), "traceback": traceback.format_exc()}}
        with open("{output_file}", "w") as f:
            json.dump(error_data, f)
        raise

if __name__ == "__main__":
    main()
'''

        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(script_content)
            script_file = f.name

        try:
            result = subprocess.run(
                [self.predinhib_python, script_file],
                capture_output=True,
                text=True,
                cwd=str(self.deployment_dir),
            )

            if result.returncode != 0:
                raise RuntimeError(
                    f"Prediction subprocess failed:\n{result.stderr}"
                )

            with open(output_file, "r") as f:
                results = json.load(f)

            if "error" in results:
                raise RuntimeError(
                    f"Prediction error: {results['error']}\n{results.get('traceback', '')}"
                )

            return results

        finally:
            for path in [input_file, output_file, script_file]:
                if os.path.exists(path):
                    os.unlink(path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, smiles: Union[str, List[str]]) -> Dict[str, list]:
        """
        Predict H37Rv activity for one or more SMILES.

        Returns:
            {
              'mic_log': [float, ...],   # -log10(MIC_uM) for each input
              'mic_uM':  [float, ...],   # inferred MIC in μM
              'active':  [bool,  ...],   # True if mic_log > -1 (MIC < 10 μM)
            }
        """
        if isinstance(smiles, str):
            smiles_list = [smiles]
            is_single = True
        else:
            smiles_list = list(smiles)
            is_single = False

        if is_single:
            print(f"🧬 Predicting: {smiles}")
        else:
            print(f"🧬 Predicting batch of {len(smiles_list)} molecules")

        raw = self._run_prediction(smiles_list)

        mic_log_values, mic_uM_values, active_values = [], [], []
        for smi in smiles_list:
            pred = raw["predictions"].get(smi)
            if pred is not None:
                mic_log_values.append(pred["mic_log"])
                mic_uM_values.append(pred["mic_uM"])
                active_values.append(pred["active"])
            else:
                # SMILES was filtered out (invalid in KPGT env) → worst fitness
                mic_log_values.append(-10.0)
                mic_uM_values.append(1e10)
                active_values.append(False)

        if is_single:
            print(
                f"✅ mic_log={mic_log_values[0]:.4f}, "
                f"MIC={mic_uM_values[0]:.4f} μM, "
                f"active={active_values[0]}"
            )
        else:
            print("✅ Batch prediction completed")

        return {
            "mic_log": mic_log_values,
            "mic_uM": mic_uM_values,
            "active": active_values,
        }

    def predict_single_dict(self, smiles: str) -> Dict[str, float]:
        """Convenience wrapper for a single SMILES, returns a flat dict."""
        result = self.predict(smiles)
        return {
            "mic_log": result["mic_log"][0],
            "mic_uM": result["mic_uM"][0],
            "active": result["active"][0],
        }


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def predict(smiles: Union[str, List[str]], deployment_dir=None) -> Dict[str, list]:
    """
    H37Rv regression prediction (module-level entry point).

    Args:
        smiles: a SMILES string or list of SMILES strings.
        deployment_dir: path to the deployment folder (auto-detected if None).

    Returns:
        {'mic_log': [...], 'mic_uM': [...], 'active': [...]}
    """
    predictor = H37RvPredictor(deployment_dir=deployment_dir)
    return predictor.predict(smiles)


if __name__ == "__main__":
    print("🧪 Testing H37Rv Regression Deployment Package")
    print("=" * 55)
    try:
        result_single = predict("CCO")
        print(f"mic_log : {result_single['mic_log'][0]:.4f}")
        print(f"MIC     : {result_single['mic_uM'][0]:.4f} μM")
        print(f"active  : {result_single['active'][0]}")

        result_batch = predict(["CCO", "CC(=O)O", "NNC(=O)c1ccncc1"])
        for i, smi in enumerate(["CCO", "CC(=O)O", "NNC(=O)c1ccncc1"]):
            print(
                f"{smi}: mic_log={result_batch['mic_log'][i]:.4f}, "
                f"MIC={result_batch['mic_uM'][i]:.4f} μM, "
                f"active={result_batch['active'][i]}"
            )

        predictor = H37RvPredictor()
        flat = predictor.predict_single_dict("NNC(=O)c1ccncc1")
        print(f"Isoniazid flat dict: {flat}")

        print("\n🎉 Deployment package working correctly!")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
