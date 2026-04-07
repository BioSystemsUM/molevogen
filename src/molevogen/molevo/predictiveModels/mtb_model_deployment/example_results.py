#!/usr/bin/env python3
"""
Example showing what h37rv_list, resistant_list, mdr_list contain
"""

def example_batch_predictions():
    """Show what the batch prediction dictionary contains"""
    
    # Example input SMILES
    smiles_list = ["CCO", "CC(=O)O", "c1ccccc1"]
    
    # Mock example of what predict() returns
    # (These are the actual values from our earlier test)
    batch_results = {
        'h37rv': [0.043, 0.084, 0.008],
        'resistant': [0.000, 0.001, 0.000],
        'mdr': [0.000, 0.042, 0.001]
    }
    
    print("📊 Batch Prediction Results")
    print("=" * 50)
    print(f"Input SMILES: {smiles_list}")
    print(f"Result dictionary: {batch_results}")
    
    print("\n📋 What the dictionary contains:")
    print("- 'h37rv': List of H37Rv inhibition probabilities (0-1)")
    print("- 'resistant': List of resistance inhibition probabilities (0-1)")
    print("- 'mdr': List of MDR inhibition probabilities (0-1)")
    
    print("\n🔢 Accessing individual predictions:")
    for i, smiles in enumerate(smiles_list):
        print(f"Molecule {i}: {smiles}")
        print(f"  H37Rv: {batch_results['h37rv'][i]:.3f} ({batch_results['h37rv'][i]*100:.1f}% probability)")
        print(f"  Resistant: {batch_results['resistant'][i]:.3f} ({batch_results['resistant'][i]*100:.1f}% probability)")
        print(f"  MDR: {batch_results['mdr'][i]:.3f} ({batch_results['mdr'][i]*100:.1f}% probability)")
        print()
    
    print("🎯 Key Points:")
    print("- Each list has the SAME LENGTH as your input SMILES list")
    print("- Index [0] = first SMILES, Index [1] = second SMILES, etc.")
    print("- Values are probabilities between 0.0 and 1.0")
    print("- Higher values = more likely to inhibit that target")
    
    return batch_results

def show_data_types():
    """Show the data types and structure"""
    
    # Mock data
    h37rv_list = [0.043, 0.084, 0.008]
    resistant_list = [0.000, 0.001, 0.000]
    mdr_list = [0.000, 0.042, 0.001]
    
    print("\n📝 Data Types and Structure:")
    print(f"Type of h37rv_list: {type(h37rv_list)}")
    print(f"Length: {len(h37rv_list)}")
    print(f"Element type: {type(h37rv_list[0])}")
    print(f"Contents: {h37rv_list}")
    
    print(f"\nSame for resistant_list and mdr_list:")
    print(f"resistant_list: {resistant_list}")
    print(f"mdr_list: {mdr_list}")

def show_usage_examples():
    """Show common usage patterns"""
    
    # Mock data from batch prediction
    smiles_list = ["CCO", "CC(=O)O", "c1ccccc1"]
    h37rv_list = [0.043, 0.084, 0.008]
    resistant_list = [0.000, 0.001, 0.000]
    mdr_list = [0.000, 0.042, 0.001]
    
    print("\n💡 Common Usage Examples:")
    
    # Example 1: Find best H37Rv inhibitor
    best_h37rv_index = h37rv_list.index(max(h37rv_list))
    print(f"1️⃣ Best H37Rv inhibitor: {smiles_list[best_h37rv_index]} (score: {max(h37rv_list):.3f})")
    
    # Example 2: Filter active compounds (threshold > 0.05)
    active_compounds = []
    for i, smiles in enumerate(smiles_list):
        if h37rv_list[i] > 0.05:
            active_compounds.append(smiles)
    print(f"2️⃣ H37Rv active compounds (>0.05): {active_compounds}")
    
    # Example 3: Create results DataFrame
    try:
        import pandas as pd
        df = pd.DataFrame({
            'SMILES': smiles_list,
            'H37Rv_inhibition': h37rv_list,
            'Resistance_inhibition': resistant_list,
            'MDR_inhibition': mdr_list
        })
        print("3️⃣ As pandas DataFrame:")
        print(df.to_string(index=False))
    except ImportError:
        print("3️⃣ As dictionary of lists:")
        results_dict = {
            'SMILES': smiles_list,
            'H37Rv_inhibition': h37rv_list,
            'Resistance_inhibition': resistant_list,
            'MDR_inhibition': mdr_list
        }
        for key, values in results_dict.items():
            print(f"  {key}: {values}")
    
    # Example 4: Calculate average activity
    avg_h37rv = sum(h37rv_list) / len(h37rv_list)
    print(f"4️⃣ Average H37Rv activity: {avg_h37rv:.3f}")
    
    # Example 5: Find multi-target compounds
    multi_target = []
    for i, smiles in enumerate(smiles_list):
        if h37rv_list[i] > 0.01 and resistant_list[i] > 0.001 and mdr_list[i] > 0.001:
            multi_target.append(smiles)
    print(f"5️⃣ Multi-target active compounds: {multi_target}")

if __name__ == "__main__":
    example_batch_predictions()
    show_data_types()
    show_usage_examples()