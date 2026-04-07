#!/usr/bin/env python3
"""
Simple test script for MTB deployment package
Run this to verify the deployment works
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def test_deployment():
    """Test the deployment package"""
    
    print("🧪 Testing MTB Deployment Package")
    print("=" * 50)
    
    try:
        # Import the API
        from mtb_api import predict
        
        print("✅ API imported successfully")
        
        # Test with a simple molecule (this will take a few minutes)
        print("🧬 Testing with ethanol (CCO)...")
        print("   (This will take 5-10 seconds for KPGT embedding generation)")
        
        result = predict("CCO")
        
        print(f"✅ Prediction successful!")
        print(f"   H37Rv inhibition: {result['h37rv'][0]:.4f}")
        print(f"   Resistance inhibition: {result['resistant'][0]:.4f}")
        print(f"   MDR inhibition: {result['mdr'][0]:.4f}")
        
        # Validate results are reasonable
        h37rv = result['h37rv'][0]
        resistant = result['resistant'][0]
        mdr = result['mdr'][0]
        
        if 0 <= h37rv <= 1 and 0 <= resistant <= 1 and 0 <= mdr <= 1:
            print("✅ Results are in valid range [0, 1]")
            return True
        else:
            print("❌ Results out of valid range")
            return False
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("   Please check paths in config.py")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_deployment()
    
    if success:
        print("\n🎉 Deployment package is working correctly!")
        print("   Ready to use for antimicrobial predictions.")
    else:
        print("\n💥 Deployment test failed.")
        print("   Please check the error messages above.")
        sys.exit(1)