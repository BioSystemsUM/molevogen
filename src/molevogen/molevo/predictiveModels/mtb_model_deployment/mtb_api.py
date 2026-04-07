"""
MTB Antimicrobial Prediction API - Deployment Package
Complete standalone deployment for SMILES → predictions
"""

import subprocess
import json
import tempfile
import os
from pathlib import Path
from typing import List, Dict, Tuple

from utils import (
    conda_executable,
    ensure_predinhib_env,
    find_predinhib_python,
    ensure_kpgt_env,
    find_kpgt_root,
    find_kpgt_python,
    find_kpgt_model,
)

class MTBPredictor:
    """Standalone MTB antimicrobial activity predictor"""
    
    def __init__(self, 
                 deployment_dir: str = None,
                 predinhib_python: str = None,
                 kpgt_root: str = None,
                 kpgt_env_python: str = None,
                 kpgt_model_path: str = None,
                 gpu: int = 0,
                 device: str = "cpu"):
        """
        Initialize MTB predictor
        
        Args:
            deployment_dir: Path to deployment directory (auto-detect if None)
            predinhib_python: Path to predinhib environment python
            kpgt_root: Path to KPGT installation
            kpgt_env_python: Path to KPGT environment python  
            kpgt_model_path: Path to KPGT pretrained model
            gpu: GPU ID for KPGT
            device: Device for inference
        """
        
        # Auto-detect deployment directory
        if deployment_dir is None:
            current_dir = Path(__file__).parent
            if (current_dir / "version_2").exists():
                deployment_dir = current_dir
            elif (current_dir / "mtb_model_deployment").exists():
                deployment_dir = current_dir / "mtb_model_deployment"
            else:
                raise FileNotFoundError("Could not find deployment directory with version_2 folder")
        
        self.deployment_dir = Path(deployment_dir)
        
        # Set checkpoint path
        self.checkpoint_path = self.deployment_dir / "version_2" / "checkpoints" / "epoch=6-step=1449.ckpt"
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        
        # Environment paths (auto-install predinhib if needed)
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
        
        print(f"✅ MTB Predictor initialized")
        print(f"   Deployment dir: {self.deployment_dir}")
        print(f"   Checkpoint: {self.checkpoint_path.name}")
    
    def _run_prediction(self, smiles_list: List[str]) -> Dict:
        """Run predictions via cross-environment call"""
        
        config = {
            'checkpoint_path': str(self.checkpoint_path),
            'kpgt_root': str(self.kpgt_root),
            'kpgt_env_python': str(self.kpgt_env_python),
            'kpgt_model_path': str(self.kpgt_model_path),
            'gpu': self.gpu,
            'device': self.device
        }
        
        # Create temporary files for communication
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as input_file:
            input_data = {
                'smiles': smiles_list,
                'config': config
            }
            json.dump(input_data, input_file)
            input_file_path = input_file.name
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as output_file:
            output_file_path = output_file.name
        
        try:
            # Create the prediction script
            script_content = f'''
import json
import sys
import os

# Add deployment directory to path
sys.path.append("{self.deployment_dir}")

from mtb_model import SMILESPredictor

def main():
    # Load input
    with open("{input_file_path}", "r") as f:
        data = json.load(f)
    
    smiles = data["smiles"]
    config = data["config"]
    
    try:
        # Create predictor
        predictor = SMILESPredictor(**config)
        
        # Make prediction
        results = predictor.predict_smiles(smiles)
        
        # Save results
        with open("{output_file_path}", "w") as f:
            json.dump(results, f)
            
    except Exception as e:
        error_data = {{"error": str(e), "type": type(e).__name__}}
        with open("{output_file_path}", "w") as f:
            json.dump(error_data, f)
        raise

if __name__ == "__main__":
    main()
'''
            
            # Write prediction script
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as script_file:
                script_file.write(script_content)
                script_file_path = script_file.name
            
            # Run prediction in predinhib environment
            result = subprocess.run([
                self.predinhib_python,
                script_file_path
            ], capture_output=True, text=True, cwd=str(self.deployment_dir))
            
            if result.returncode != 0:
                raise RuntimeError(f"Prediction failed: {result.stderr}")
            
            # Load results
            with open(output_file_path, 'r') as f:
                results = json.load(f)
            
            # Check for errors
            if 'error' in results:
                raise RuntimeError(f"Prediction error: {results['error']}")
            
            return results
            
        finally:
            # Cleanup temporary files
            for path in [input_file_path, output_file_path, script_file_path]:
                if os.path.exists(path):
                    os.unlink(path)


    
    def predict(self, smiles) -> Dict[str, List[float]]:
        """
        Predict antimicrobial activity for single molecule or batch
        
        Args:
            smiles: Single SMILES string or list of SMILES strings
            
        Returns:
            Dictionary with consistent format for single and batch:
            {
                'h37rv': [value1, value2, ...],      # List of H37Rv probabilities
                'resistant': [value1, value2, ...],  # List of Resistant probabilities  
                'mdr': [value1, value2, ...]         # List of MDR probabilities
            }
            
        For single molecule: each list contains one value
        For batch: each list contains values in input order
        """
        
        # Handle both single string and list input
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
        
        results = self._run_prediction(smiles_list)
        
        # Extract predictions in input order
        h37rv_values = []
        resistant_values = []
        mdr_values = []
        
        for mol_smiles in smiles_list:
            pred = results["predictions"][mol_smiles]
            h37rv_values.append(pred["H37Rv_inhibition"])
            resistant_values.append(pred["resistance_inhibition"])
            mdr_values.append(pred["MDR_inhibition"])
        
        if is_single:
            print(f"✅ H37Rv={h37rv_values[0]:.4f}, Resistant={resistant_values[0]:.4f}, MDR={mdr_values[0]:.4f}")
        else:
            print(f"✅ Batch prediction completed")
        
        return {
            'h37rv': h37rv_values,
            'resistant': resistant_values,
            'mdr': mdr_values
        }
    
    def predict_single_dict(self, smiles: str) -> Dict[str, float]:
        """
        Convenience method for single molecule with flat dictionary output
        
        Returns:
            Dictionary with single values: {'h37rv': 0.123, 'resistant': 0.045, 'mdr': 0.067}
        """
        result = self.predict(smiles)
        return {
            'h37rv': result['h37rv'][0],
            'resistant': result['resistant'][0], 
            'mdr': result['mdr'][0]
        }



# Convenience function for easy import
def predict(smiles, deployment_dir: str = None) -> Dict[str, List[float]]:
    """
    MTB antimicrobial activity prediction
    
    Args:
        smiles: Single SMILES string or list of SMILES strings
        deployment_dir: Path to deployment directory (optional)
        
    Returns:
        Dictionary with consistent format:
        {
            'h37rv': [prob1, prob2, ...],      # H37Rv probabilities
            'resistant': [prob1, prob2, ...],  # Resistant probabilities  
            'mdr': [prob1, prob2, ...]         # MDR probabilities
        }
        
        For single molecule: each list contains one value
        For batch: each list contains values in input order
        
    Examples:
        # Single prediction
        result = predict("CCO")  
        h37rv_prob = result['h37rv'][0]
        
        # Batch prediction
        result = predict(["CCO", "CC(=O)O"])
        h37rv_probs = result['h37rv']  # [prob1, prob2]
    """
    predictor = MTBPredictor(deployment_dir=deployment_dir)
    return predictor.predict(smiles)

if __name__ == "__main__":
    # Test the deployment
    print("🧪 Testing MTB Deployment Package")
    print("=" * 50)
    
    try:
        # Test single prediction
        print("Testing Single Prediction:")
        print("-" * 30)
        
        result_single = predict("CCO")
        print(f"Result type: {type(result_single)}")
        print(f"Keys: {list(result_single.keys())}")
        print(f"H37Rv: {result_single['h37rv'][0]:.4f}")
        print(f"Resistant: {result_single['resistant'][0]:.4f}")
        print(f"MDR: {result_single['mdr'][0]:.4f}")
        
        # Test batch prediction  
        print("\\nTesting Batch Prediction:")
        print("-" * 30)
        
        result_batch = predict(["CCO", "CC(=O)O"])
        print(f"Result type: {type(result_batch)}")
        print(f"Number of molecules: {len(result_batch['h37rv'])}")
        print(f"H37Rv values: {[f'{x:.4f}' for x in result_batch['h37rv']]}")
        print(f"Resistant values: {[f'{x:.4f}' for x in result_batch['resistant']]}")
        print(f"MDR values: {[f'{x:.4f}' for x in result_batch['mdr']]}")
        
        # Test class interface
        print("\\nTesting Class Interface:")
        print("-" * 30)
        
        predictor = MTBPredictor()
        result_class = predictor.predict("NNC(=O)c1ccncc1")  # Isoniazid
        print(f"Isoniazid H37Rv: {result_class['h37rv'][0]:.4f}")
        
        # Test convenience method for single predictions
        print("\\nTesting Convenience Method:")
        print("-" * 30)
        
        result_single_dict = predictor.predict_single_dict("NNC(=O)c1ccncc1")
        print(f"Isoniazid (flat dict): {result_single_dict}")
        print(f"H37Rv: {result_single_dict['h37rv']:.4f}")
        
        print("\\n🎉 Deployment package working correctly!")
        
    except Exception as e:
        print(f"❌ Deployment test failed: {e}")
        import traceback
        traceback.print_exc()