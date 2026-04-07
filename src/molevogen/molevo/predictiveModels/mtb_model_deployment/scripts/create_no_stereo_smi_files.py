#!/usr/bin/env python3
"""
Create .smi files without stereochemistry for MTB tasks
Generates 4 files:
1. h37rv_actives_no_stereo.smi
2. resistant_actives_no_stereo.smi  
3. mdr_actives_no_stereo.smi
4. all_actives_no_stereo.smi (combined, no duplicates)
"""

import pandas as pd
import re
from pathlib import Path

def remove_stereochemistry(smiles):
    """Remove stereochemical information from SMILES string"""
    if pd.isna(smiles):
        return smiles
    
    # Remove stereochemical indicators
    # Handle bracketed atoms with stereochemistry first
    smiles = re.sub(r'\[C@@H\]', '[CH]', smiles)
    smiles = re.sub(r'\[C@H\]', '[CH]', smiles)
    smiles = re.sub(r'\[C@@\]', '[C]', smiles)
    smiles = re.sub(r'\[C@\]', '[C]', smiles)
    
    # Remove double bond stereochemistry (E/Z)
    smiles = re.sub(r'/|\\', '', smiles)
    
    # Remove @ symbols (remaining stereochemistry)
    smiles = re.sub(r'@+', '', smiles)
    
    return smiles

def main():
    # Load the comprehensive active compounds file - check organized location first
    print("📁 Loading active compounds dataset...")
    input_file_data = "../data/csv_files/mtb_active_compounds_all.csv"
    input_file_parent = "../mtb_active_compounds_all.csv"
    
    if Path(input_file_data).exists():
        input_file = input_file_data
    elif Path(input_file_parent).exists():
        input_file = input_file_parent
    else:
        print(f"❌ Error: Input file not found in either location:")
        print(f"   {input_file_data}")
        print(f"   {input_file_parent}")
        return
    
    df = pd.read_csv(input_file)
    print(f"✅ Loaded {len(df)} compounds")
    
    # Remove stereochemistry from all SMILES
    print("🧬 Removing stereochemistry from SMILES...")
    df['smiles_no_stereo'] = df['canonical_smiles'].apply(remove_stereochemistry)
    
    # Create task-specific files
    tasks = {
        'h37rv': 'is_h37rv_active',
        'resistant': 'is_resistant_active', 
        'mdr': 'is_mdr_active'
    }
    
    all_no_stereo_smiles = set()
    
    for task_name, column_name in tasks.items():
        # Filter compounds active for this task
        task_compounds = df[df[column_name] == True]
        
        # Get unique SMILES for this task (no stereochemistry)
        task_smiles = task_compounds['smiles_no_stereo'].unique()
        
        # Add to combined set
        all_no_stereo_smiles.update(task_smiles)
        
        # Write task-specific file in ../data/smi_files
        output_file = f"../data/smi_files/{task_name}_actives_no_stereo.smi"
        
        # Ensure directory exists
        Path("../data/smi_files").mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            for smiles in task_smiles:
                f.write(f"{smiles}\n")
        
        print(f"✅ Created {output_file} with {len(task_smiles)} unique SMILES")
    
    # Create combined file with all unique non-stereochemical SMILES
    combined_file = "../data/smi_files/all_actives_no_stereo.smi"
    all_smiles_sorted = sorted(list(all_no_stereo_smiles))
    
    with open(combined_file, 'w') as f:
        for smiles in all_smiles_sorted:
            f.write(f"{smiles}\n")
    
    print(f"✅ Created {combined_file} with {len(all_smiles_sorted)} unique SMILES")
    
    # Summary statistics
    print("\n📊 Summary:")
    print(f"   Total unique compounds (original): {len(df)}")
    print(f"   Total unique compounds (no stereo): {len(all_smiles_sorted)}")
    print(f"   Reduction due to stereo removal: {len(df) - len(all_smiles_sorted)} compounds")
    
    for task_name, column_name in tasks.items():
        task_count = len(df[df[column_name] == True]['smiles_no_stereo'].unique())
        print(f"   {task_name.upper()}: {task_count} unique compounds")

if __name__ == "__main__":
    main()