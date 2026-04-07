#!/usr/bin/env python3
"""
Shuffle SMILES in .smi files
Randomizes the order of compounds in each file
"""

import random
from pathlib import Path

def shuffle_smi_file(filename):
    """Shuffle lines in a .smi file"""
    filepath = Path(filename)
    
    if not filepath.exists():
        print(f"❌ File not found: {filename}")
        return
    
    # Read all lines
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Remove any empty lines and strip whitespace
    lines = [line.strip() for line in lines if line.strip()]
    
    # Shuffle the lines
    random.shuffle(lines)
    
    # Write back to file
    with open(filepath, 'w') as f:
        for line in lines:
            f.write(f"{line}\n")
    
    print(f"✅ Shuffled {len(lines)} SMILES in {filename}")

def main():
    # Set random seed for reproducibility (optional)
    random.seed(42)
    
    print("🔀 Shuffling SMILES in .smi files...")
    
    # List of files to shuffle - paths to ../data/smi_files
    files_to_shuffle = [
        "../data/smi_files/h37rv_actives_no_stereo.smi",
        "../data/smi_files/resistant_actives_no_stereo.smi", 
        "../data/smi_files/mdr_actives_no_stereo.smi",
        "../data/smi_files/all_actives_no_stereo.smi"
    ]
    
    for filename in files_to_shuffle:
        shuffle_smi_file(filename)
    
    print("🎉 All files shuffled successfully!")

if __name__ == "__main__":
    main()