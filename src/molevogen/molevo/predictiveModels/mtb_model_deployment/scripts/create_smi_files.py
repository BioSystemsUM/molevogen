#!/usr/bin/env python3
"""
Create .smi files for each task from the comprehensive active compounds file
Generates separate SMILES files for H37Rv, Resistant, and MDR active compounds
"""

import pandas as pd
from pathlib import Path

def create_smi_files():
    """Create .smi files for each task"""
    
    # Input file - look in ../data/csv_files first, then fallback to parent directory
    input_file_data = Path("../data/csv_files/mtb_active_compounds_all.csv")
    input_file_parent = Path("../mtb_active_compounds_all.csv")
    
    if input_file_data.exists():
        input_file = input_file_data
    elif input_file_parent.exists():
        input_file = input_file_parent
    else:
        print(f"❌ Input file not found in either location:")
        print(f"   {input_file_data}")
        print(f"   {input_file_parent}")
        return
    
    print(f"📁 Loading data from: {input_file}")
    
    # Load the comprehensive file
    df = pd.read_csv(input_file)
    
    print(f"✅ Loaded {len(df):,} compounds")
    
    # Define tasks and their corresponding columns
    tasks = {
        'h37rv': 'is_h37rv_active',
        'resistant': 'is_resistant_active', 
        'mdr': 'is_mdr_active'
    }
    
    print(f"\n🧪 Creating .smi files for each task...")
    
    for task_name, column_name in tasks.items():
        # Filter compounds active for this task
        active_compounds = df[df[column_name] == True]
        
        # Get just the SMILES
        smiles_list = active_compounds['canonical_smiles'].tolist()
        
        # Output file name - write to ../data/smi_files
        output_file = f"../data/smi_files/{task_name}_actives.smi"
        
        # Ensure directory exists
        Path("../data/smi_files").mkdir(parents=True, exist_ok=True)
        
        # Write SMILES to .smi file (one SMILES per line)
        with open(output_file, 'w') as f:
            for smiles in smiles_list:
                f.write(f"{smiles}\n")
        
        print(f"✅ {task_name.upper()}: {len(smiles_list):,} compounds → {output_file}")
    
    print(f"\n🎉 Created 3 .smi files successfully!")
    
    # Show summary
    print(f"\n📊 Summary:")
    h37rv_count = (df['is_h37rv_active']).sum()
    resistant_count = (df['is_resistant_active']).sum()
    mdr_count = (df['is_mdr_active']).sum()
    
    print(f"   h37rv_actives.smi: {h37rv_count:,} SMILES")
    print(f"   resistant_actives.smi: {resistant_count:,} SMILES")
    print(f"   mdr_actives.smi: {mdr_count:,} SMILES")
    
    return h37rv_count, resistant_count, mdr_count

def main():
    """Main function"""
    print("🚀 Creating .smi files for MTB active compounds")
    print("=" * 50)
    
    try:
        counts = create_smi_files()
        if counts:
            print(f"\n📁 Files created in ../data/smi_files/:")
            print(f"   h37rv_actives.smi")
            print(f"   resistant_actives.smi") 
            print(f"   mdr_actives.smi")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()