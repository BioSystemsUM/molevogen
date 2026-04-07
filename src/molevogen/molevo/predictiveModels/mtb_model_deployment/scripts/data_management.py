#!/usr/bin/env python3
"""
Data Management for MTB Scripts
Organizes script outputs and provides data management utilities
"""

import shutil
from pathlib import Path
import pandas as pd
from datetime import datetime

def organize_script_outputs():
    """Organize script outputs into appropriate directories"""
    
    print("📁 Organizing MTB script outputs...")
    
    # Define paths
    scripts_dir = Path(__file__).parent
    deployment_dir = scripts_dir.parent
    data_dir = deployment_dir / "data"  # data/ is in mtb_model_deployment/
    
    # Ensure data directory exists
    data_dir.mkdir(exist_ok=True)
    
    # Create subdirectories
    subdirs = {
        'csv_files': data_dir / "csv_files",
        'smi_files': data_dir / "smi_files", 
        'analysis': data_dir / "analysis",
        'archives': data_dir / "archives"
    }
    
    for subdir_name, subdir_path in subdirs.items():
        subdir_path.mkdir(exist_ok=True)
        print(f"✅ Created/verified: {subdir_path}")
    
    # Files to organize
    files_to_organize = {
        # CSV files
        'mtb_active_compounds_all.csv': subdirs['csv_files'],
        'active_compounds_summary_pre_separation.csv': subdirs['csv_files'],
        
        # SMI files  
        'h37rv_actives.smi': subdirs['smi_files'],
        'resistant_actives.smi': subdirs['smi_files'],
        'mdr_actives.smi': subdirs['smi_files'],
        'h37rv_actives_no_stereo.smi': subdirs['smi_files'],
        'resistant_actives_no_stereo.smi': subdirs['smi_files'],
        'mdr_actives_no_stereo.smi': subdirs['smi_files'],
        'all_actives_no_stereo.smi': subdirs['smi_files'],
        
        # Analysis files
        'stereochemistry_impact_results.csv': subdirs['analysis']
    }
    
    moved_files = []
    
    for filename, target_dir in files_to_organize.items():
        source_file = deployment_dir / filename
        target_file = target_dir / filename
        
        if source_file.exists():
            # Create backup if target already exists
            if target_file.exists():
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_file = subdirs['archives'] / f"{filename}.{timestamp}"
                shutil.move(str(target_file), str(backup_file))
                print(f"📦 Archived existing: {backup_file}")
            
            # Move file
            shutil.move(str(source_file), str(target_file))
            moved_files.append((filename, target_dir.name))
            print(f"📁 Moved: {filename} → {target_dir.name}/")
    
    if moved_files:
        print(f"\n✅ Successfully organized {len(moved_files)} files")
        print("📂 Directory structure:")
        for subdir_name, subdir_path in subdirs.items():
            files_in_dir = list(subdir_path.glob("*"))
            if files_in_dir:
                print(f"   {subdir_name}/: {len(files_in_dir)} files")
    else:
        print("ℹ️  No files found to organize")
    
    return moved_files

def create_data_summary():
    """Create a summary of all data files"""
    
    print("\n📊 Creating data summary...")
    
    scripts_dir = Path(__file__).parent
    data_dir = scripts_dir / "data"
    
    summary_data = []
    
    # Scan all subdirectories
    for subdir in data_dir.iterdir():
        if subdir.is_dir():
            for file_path in subdir.glob("*"):
                if file_path.is_file():
                    file_info = {
                        'filename': file_path.name,
                        'directory': subdir.name,
                        'size_mb': file_path.stat().st_size / (1024 * 1024),
                        'modified': datetime.fromtimestamp(file_path.stat().st_mtime),
                        'extension': file_path.suffix
                    }
                    
                    # Add specific info for known file types
                    if file_path.suffix == '.csv':
                        try:
                            df = pd.read_csv(file_path)
                            file_info['rows'] = len(df)
                            file_info['columns'] = len(df.columns)
                        except:
                            file_info['rows'] = 'N/A'
                            file_info['columns'] = 'N/A'
                    elif file_path.suffix == '.smi':
                        try:
                            with open(file_path, 'r') as f:
                                lines = sum(1 for line in f if line.strip())
                            file_info['smiles_count'] = lines
                        except:
                            file_info['smiles_count'] = 'N/A'
                    
                    summary_data.append(file_info)
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_file = data_dir / "data_summary.csv"
        summary_df.to_csv(summary_file, index=False)
        
        print(f"✅ Data summary saved: {summary_file}")
        print("\n📋 File Summary:")
        for _, row in summary_df.iterrows():
            print(f"   {row['directory']}/{row['filename']} ({row['size_mb']:.2f} MB)")
            if 'rows' in row and pd.notna(row['rows']):
                print(f"      CSV: {row['rows']} rows × {row['columns']} columns")
            elif 'smiles_count' in row and pd.notna(row['smiles_count']):
                print(f"      SMI: {row['smiles_count']} SMILES")
    
    return summary_data

def create_readme():
    """Create README for the data directory"""
    
    scripts_dir = Path(__file__).parent
    data_dir = scripts_dir / "data"
    
    readme_content = """# MTB Scripts Data Directory

This directory contains data files generated by the MTB model deployment scripts.

## Directory Structure

### `csv_files/`
- `mtb_active_compounds_all.csv` - Comprehensive active compounds dataset
- `active_compounds_summary_pre_separation.csv` - Summary statistics
- Contains CSV files with compound data and metadata

### `smi_files/`
- `*_actives.smi` - Task-specific SMILES files (with stereochemistry)
- `*_actives_no_stereo.smi` - Task-specific SMILES files (without stereochemistry)
- `all_actives_no_stereo.smi` - Combined unique compounds (no stereochemistry)
- Pure SMILES format files for use with algorithms

### `analysis/`
- `stereochemistry_impact_results.csv` - Stereochemistry impact analysis results
- Analysis outputs and experimental results

### `archives/`
- Timestamped backups of overwritten files
- Historical versions for data provenance

## File Formats

### CSV Files
- Standard comma-separated values
- Headers included
- Boolean columns for task activity indicators

### SMI Files  
- One SMILES string per line
- No headers or additional columns
- Ready for use with cheminformatics tools

## Data Management

Run `python data_management.py` to:
- Organize scattered output files into this directory structure
- Create data summary with file statistics
- Archive existing files before overwriting

## Usage Notes

- All scripts automatically reference files in this organized structure
- Archive directory maintains data provenance
- Summary file (`data_summary.csv`) provides overview of all data files
"""
    
    readme_file = data_dir / "README.md"
    with open(readme_file, 'w') as f:
        f.write(readme_content)
    
    print(f"✅ README created: {readme_file}")

def main():
    """Main data management function"""
    
    print("🗂️  MTB Scripts Data Management")
    print("=" * 40)
    
    # Organize outputs
    organize_script_outputs()
    
    # Create summary
    create_data_summary()
    
    # Create README
    create_readme()
    
    print(f"\n🎉 Data organization completed!")
    print("📁 Check mtb_model_deployment/data/ for organized files")

if __name__ == "__main__":
    main()