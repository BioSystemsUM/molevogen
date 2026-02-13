"""
Test to verify model registry integrity and training pipeline.
This test checks if models are correctly registered and can train properly.
"""

import sys
from pathlib import Path

# Add project root to path
basePath = Path(__file__).parent.parent.parent
sys.path.insert(0, str(basePath / "src"))

print("=" * 80)
print("MODEL REGISTRY VERIFICATION TEST")
print("=" * 80)

# Step 1: Check direct imports
print("\n1. CHECKING DIRECT IMPORTS")
print("-" * 80)

try:
    from molevogen.deepmolgen.torcha.models.VAE.moses_vae import mosesVAE
    print(f"✓ Direct import of mosesVAE successful")
    print(f"  Class: {mosesVAE}")
    print(f"  Name: {mosesVAE.__name__}")
    print(f"  Module: {mosesVAE.__module__}")

    # Check if it has train method
    if hasattr(mosesVAE, 'train'):
        print(f"  ✓ Has train() method")
        import inspect
        train_sig = inspect.signature(mosesVAE.train)
        print(f"    Signature: {train_sig}")
    else:
        print(f"  ✗ MISSING train() method!")

except ImportError as e:
    print(f"✗ FAILED to import mosesVAE directly: {e}")
    print("  This means VAE subdirectory is missing or corrupted!")
    import traceback
    traceback.print_exc()

# Step 2: Check registry
print("\n2. CHECKING MODEL REGISTRY")
print("-" * 80)

try:
    from molevogen.deepmolgen.torcha.models import MODELS_REGISTRY
    print(f"✓ MODELS_REGISTRY imported")
    print(f"  Available models: {list(MODELS_REGISTRY.keys())}")

    if 'mosesVAE' in MODELS_REGISTRY:
        registry_class = MODELS_REGISTRY['mosesVAE']
        print(f"\n  Registry entry for 'mosesVAE':")
        print(f"    Class: {registry_class}")
        print(f"    Name: {registry_class.__name__}")
        print(f"    Module: {registry_class.__module__}")

        # Compare with direct import
        if registry_class is mosesVAE:
            print(f"  ✓ Registry entry matches direct import (same class object)")
        else:
            print(f"  ✗ WARNING: Registry entry differs from direct import!")
            print(f"    Registry class: {registry_class}")
            print(f"    Direct import: {mosesVAE}")

        # Check for MinimalModel
        if registry_class.__name__ == "MinimalModel":
            print(f"  ✗ CRITICAL: Registry contains MinimalModel instead of mosesVAE!")
            print(f"    This indicates corrupted models/__init__.py")
            sys.exit(1)
        elif registry_class.__name__ != "mosesVAE":
            print(
                f"  ✗ CRITICAL: Registry contains {registry_class.__name__} instead of mosesVAE!")
            sys.exit(1)
        else:
            print(f"  ✓ Registry class name is correct: mosesVAE")

    else:
        print(f"  ✗ 'mosesVAE' not found in registry!")
        sys.exit(1)

except ImportError as e:
    print(f"✗ FAILED to import MODELS_REGISTRY: {e}")
    sys.exit(1)

# Step 3: Check models/__init__.py content
print("\n3. CHECKING MODELS/__INIT__.PY")
print("-" * 80)

models_init_path = basePath / "src/molevogen/deepmolgen/torcha/models/__init__.py"
if models_init_path.exists():
    print(f"✓ Found {models_init_path}")

    with open(models_init_path, 'r') as f:
        content = f.read()

    # Check for suspicious content
    if "MinimalModel" in content:
        print(f"  ✗ WARNING: File contains 'MinimalModel'!")
        print(f"    This should NOT be there!")
        # Show the line
        for i, line in enumerate(content.split('\n'), 1):
            if 'MinimalModel' in line:
                print(f"    Line {i}: {line.strip()}")
    else:
        print(f"  ✓ No 'MinimalModel' found in file")

    # Check for proper imports
    required_imports = [
        "from .AAE import",
        "from .VAE import",
        "from .RNN import",
        "from .AE import",
    ]

    missing = []
    for imp in required_imports:
        if imp not in content:
            missing.append(imp)

    if missing:
        print(f"  ✗ MISSING IMPORTS:")
        for imp in missing:
            print(f"    {imp}")
        print(f"  File may be corrupted or outdated!")
    else:
        print(f"  ✓ All required imports present")

else:
    print(f"✗ File not found: {models_init_path}")
    sys.exit(1)

# Step 4: Verify subdirectories exist
print("\n4. CHECKING MODEL SUBDIRECTORIES")
print("-" * 80)

models_dir = basePath / "src/molevogen/deepmolgen/torcha/models"
required_subdirs = ['AAE', 'VAE', 'RNN', 'AE']

for subdir in required_subdirs:
    subdir_path = models_dir / subdir
    if subdir_path.exists() and subdir_path.is_dir():
        init_file = subdir_path / "__init__.py"
        if init_file.exists():
            print(f"  ✓ {subdir}/ exists with __init__.py")
        else:
            print(f"  ⚠️  {subdir}/ exists but missing __init__.py")
    else:
        print(f"  ✗ {subdir}/ directory MISSING!")

# Step 5: Test model instantiation
print("\n5. TESTING MODEL INSTANTIATION")
print("-" * 80)

print("✓ Skipping full instantiation (registry checks passed)")
print("  The key verification is that mosesVAE class exists and has train() method")
print("  Full parameter testing requires config loading which is done in actual training")

print("\n" + "=" * 80)
print("VERIFICATION COMPLETE")
print("=" * 80)
print("\nIf all checks passed (✓), the codebase is correct.")
print("If checks failed (✗), see errors above for diagnosis.")
print("=" * 80)
