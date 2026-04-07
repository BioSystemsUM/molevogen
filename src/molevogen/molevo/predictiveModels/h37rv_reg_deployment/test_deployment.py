#!/usr/bin/env python3
"""Simple test script for H37Rv regression deployment package."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))


def test_deployment():
    print("🧪 Testing H37Rv Regression Deployment Package")
    print("=" * 55)

    # --- Import check ---
    try:
        from reg_api import predict, H37RvPredictor
        print("✅ API imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

    # --- Single molecule ---
    print("\n🧬 Test 1: single SMILES (ethanol, CCO)")
    try:
        result = predict("CCO")
        mic_log = result["mic_log"][0]
        mic_uM  = result["mic_uM"][0]
        active  = result["active"][0]
        print(f"   mic_log : {mic_log:.4f}")
        print(f"   MIC     : {mic_uM:.4f} μM")
        print(f"   active  : {active}")

        assert isinstance(mic_log, float), "mic_log should be float"
        assert isinstance(mic_uM, float),  "mic_uM should be float"
        assert mic_uM > 0,                 "mic_uM must be positive"
        print("✅ Single SMILES test passed")
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("   → Did you copy your checkpoint into the checkpoints/ folder?")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False

    # --- Batch ---
    print("\n🧬 Test 2: batch SMILES")
    try:
        batch_smiles = ["CCO", "CC(=O)O", "NNC(=O)c1ccncc1"]
        result_batch = predict(batch_smiles)

        assert len(result_batch["mic_log"]) == 3
        assert len(result_batch["mic_uM"])  == 3
        assert len(result_batch["active"])  == 3

        for i, smi in enumerate(batch_smiles):
            print(
                f"   {smi}: mic_log={result_batch['mic_log'][i]:.4f}, "
                f"MIC={result_batch['mic_uM'][i]:.4f} μM, "
                f"active={result_batch['active'][i]}"
            )
        print("✅ Batch test passed")
    except Exception as e:
        print(f"❌ Batch test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # --- predict_single_dict ---
    print("\n🧬 Test 3: predict_single_dict (isoniazid)")
    try:
        predictor = H37RvPredictor()
        flat = predictor.predict_single_dict("NNC(=O)c1ccncc1")
        print(f"   {flat}")
        assert set(flat.keys()) == {"mic_log", "mic_uM", "active"}
        print("✅ predict_single_dict test passed")
    except Exception as e:
        print(f"❌ predict_single_dict failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


if __name__ == "__main__":
    success = test_deployment()
    if success:
        print("\n🎉 All tests passed — deployment is working correctly!")
    else:
        print("\n💥 Deployment test failed.")
        sys.exit(1)
