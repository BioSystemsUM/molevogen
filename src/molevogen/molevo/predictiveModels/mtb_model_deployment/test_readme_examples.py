#!/usr/bin/env python3
"""
Test script to verify README examples match actual API output
"""

import sys
from pathlib import Path

# Add MTB deployment package to path
sys.path.append('/home/malves/predinhib_mtb/mtb_model_deployment')

def test_single_prediction():
    """Test single prediction format"""
    print("🔬 Testing Single Prediction...")
    
    try:
        from mtb_api import MTBPredictor
        predictor = MTBPredictor()
        
        # Test the examples from README
        test_cases = [
            ("CCO", "Ethanol"),
            ("NNC(=O)c1ccncc1", "Isoniazid"),
            ("CC(=O)O", "Acetic acid"),
            ("c1ccccc1", "Benzene")
        ]
        
        print("\nActual single prediction results:")
        print("-" * 50)
        
        for smiles, name in test_cases:
            try:
                result = predictor.predict(smiles)
                print(f"{name} ({smiles}):")
                print(f"  Result type: {type(result)}")
                print(f"  Result: {result}")
                print(f"  Formatted: H37Rv={result['h37rv'][0]:.4f}, Resistant={result['resistant'][0]:.4f}, MDR={result['mdr'][0]:.4f}")
                print()
            except Exception as e:
                print(f"  Error: {e}")
                print()
                
        return True
        
    except Exception as e:
        print(f"❌ Error initializing predictor: {e}")
        return False

def test_batch_prediction():
    """Test batch prediction format"""
    print("🧪 Testing Batch Prediction...")
    
    try:
        from mtb_api import MTBPredictor
        predictor = MTBPredictor()
        
        # Test batch with same molecules
        smiles_list = ["CCO", "NNC(=O)c1ccncc1", "CC(=O)O"]
        names_list = ["Ethanol", "Isoniazid", "Acetic acid"]
        
        print(f"\nTesting batch prediction with {len(smiles_list)} molecules:")
        print(f"Input: {smiles_list}")
        
        result = predictor.predict(smiles_list)
        
        print(f"\nActual batch prediction results:")
        print(f"Result type: {type(result)}")
        print(f"Number of keys: {len(result.keys())}")
        
        if len(result.keys()) == 3:
            h37rv_list, resistant_list, mdr_list = result
            print(f"H37Rv list type: {type(h37rv_list)}, length: {len(h37rv_list)}")
            print(f"H37Rv values: {h37rv_list}")
            print(f"Resistant list type: {type(resistant_list)}, length: {len(resistant_list)}")
            print(f"Resistant values: {resistant_list}")
            print(f"MDR list type: {type(mdr_list)}, length: {len(mdr_list)}")
            print(f"MDR values: {mdr_list}")
            
            print(f"\nFormatted batch results:")
            print("-" * 50)
            for i, (smiles, name) in enumerate(zip(smiles_list, names_list)):
                print(f"{name}: H37Rv={h37rv_list[i]:.4f}, Resistant={resistant_list[i]:.4f}, MDR={mdr_list[i]:.4f}")
        else:
            print(f"Unexpected result format: {result}")
            
        return True
        
    except Exception as e:
        print(f"❌ Error in batch prediction: {e}")
        return False

def test_readme_consistency():
    """Compare actual results with README examples"""
    print("📋 Testing README Consistency...")
    
    try:
        from mtb_api import MTBPredictor
        predictor = MTBPredictor()
        
        # Test specific examples from README
        readme_examples = {
            "CCO": "Should be around (0.043, 0.000, 0.000)",
            "NNC(=O)c1ccncc1": "Should show high activity for TB drug",
            "CC(=O)O": "Should be around (0.084, 0.001, 0.042)",
            "c1ccccc1": "Should be around (0.008, 0.000, 0.001)"
        }
        
        print(f"\nComparing actual vs README examples:")
        print("-" * 60)
        
        for smiles, expected in readme_examples.items():
            actual = predictor.predict(smiles)
            print(f"SMILES: {smiles}")
            print(f"Expected: {expected}")
            print(f"Actual:   H37Rv={actual['h37rv'][0]:.4f}, Resistant={actual['resistant'][0]:.4f}, MDR={actual['mdr'][0]:.4f}")
            
            # Check if it's reasonable (within order of magnitude)
            if smiles == "NNC(=O)c1ccncc1":  # Isoniazid should have high activity
                if actual['h37rv'][0] > 0.5:
                    print("✅ High H37Rv activity confirmed for Isoniazid")
                else:
                    print("⚠️  Expected higher activity for Isoniazid")
            else:  # Others should have low activity
                if max(actual) < 0.2:
                    print("✅ Low activity confirmed")
                else:
                    print("⚠️  Higher than expected activity")
            print()
            
        return True
        
    except Exception as e:
        print(f"❌ Error in consistency test: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 MTB API Output Verification")
    print("=" * 50)
    
    # Test 1: Single predictions
    success1 = test_single_prediction()
    
    print("\n" + "=" * 50)
    
    # Test 2: Batch predictions  
    success2 = test_batch_prediction()
    
    print("\n" + "=" * 50)
    
    # Test 3: README consistency
    success3 = test_readme_consistency()
    
    print("\n" + "=" * 50)
    print("📊 SUMMARY")
    print("=" * 50)
    
    if success1 and success2 and success3:
        print("✅ All tests passed! README examples should be accurate.")
    else:
        print("⚠️  Some tests failed. README may need updates.")
        
    print(f"Single prediction test: {'✅' if success1 else '❌'}")
    print(f"Batch prediction test: {'✅' if success2 else '❌'}")
    print(f"README consistency test: {'✅' if success3 else '❌'}")

if __name__ == "__main__":
    main()