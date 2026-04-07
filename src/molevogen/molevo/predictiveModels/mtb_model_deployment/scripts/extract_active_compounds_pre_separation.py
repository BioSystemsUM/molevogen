#!/usr/bin/env python3
"""
Extract Active Compounds Dataset - Pre-Separation
Creates CSV with all SMILES that have label=1 (active) in any task
Extracts data right after binary labeling, before train/test separation
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

def extract_active_compounds_pre_separation():
    """Extract all SMILES with label=1 from original datasets before separation"""
    
    print("🔍 Extracting active compounds from MTB datasets (pre-separation)...")
    
    # Get paths relative to deployment directory - go up two levels from scripts/
    current_dir = Path(__file__).parent
    repo_root = current_dir.parent.parent
    
    # Data paths (same as notebook)
    resistant_path = repo_root / "data" / "res_mdr_xdr" / "resistant_df_no_duplicates.csv"
    mdr_path = repo_root / "data" / "res_mdr_xdr" / "mdr_no_duplicates.csv"
    h37rv_path = repo_root / "data" / "cv" / "h37rv_filtered_data_no_duplicates.csv"
    
    print(f"📁 Loading datasets from:")
    print(f"   H37Rv: {h37rv_path}")
    print(f"   Resistant: {resistant_path}")
    print(f"   MDR: {mdr_path}")
    
    # Check if files exist
    for path, name in [(h37rv_path, "H37Rv"), (resistant_path, "Resistant"), (mdr_path, "MDR")]:
        if not path.exists():
            print(f"❌ {name} file not found: {path}")
            return None
    
    # Load datasets (same as notebook loading logic)
    try:
        resistant_df = pd.read_csv(resistant_path)
        mdr_df = pd.read_csv(mdr_path)
        h37rv_df = pd.read_csv(h37rv_path)
        
        print(f"✅ Datasets loaded:")
        print(f"   H37Rv: {len(h37rv_df):,} compounds")
        print(f"   Resistant: {len(resistant_df):,} compounds")  
        print(f"   MDR: {len(mdr_df):,} compounds")
        
    except Exception as e:
        print(f"❌ Error loading datasets: {e}")
        return None
    
    # Convert mic_log to float (same as notebook)
    print(f"\n🔢 Converting MIC values to float...")
    resistant_df['mic_log'] = resistant_df['mic_log'].astype(float)
    mdr_df['mic_log'] = mdr_df['mic_log'].astype(float)
    h37rv_df['mic_log'] = h37rv_df['mic_log'].astype(float)
    
    # Add binary labels using same logic as notebook
    threshold = 10  # Same threshold used in notebook
    threshold_log = -np.log10(threshold)
    
    print(f"🎯 Applying binary labeling with threshold: MIC < {threshold} μM (mic_log > {threshold_log:.3f})")
    
    # Function from notebook (cell 4)
    def add_binary_label(df, threshold):
        threshold_log = -np.log10(threshold)
        df['label'] = np.where(df['mic_log'] > threshold_log, 1, 0)
        class_counts = df['label'].value_counts()
        return df, class_counts
    
    # Apply binary labeling (exactly as notebook does it)
    resistant_df, resistant_counts = add_binary_label(resistant_df, threshold)
    mdr_df, mdr_counts = add_binary_label(mdr_df, threshold)
    h37rv_df, h37rv_counts = add_binary_label(h37rv_df, threshold)
    
    print(f"\n📊 Label distribution after binary classification:")
    print(f"   H37Rv - Active (1): {h37rv_counts.get(1, 0):,}, Inactive (0): {h37rv_counts.get(0, 0):,}")
    print(f"   Resistant - Active (1): {resistant_counts.get(1, 0):,}, Inactive (0): {resistant_counts.get(0, 0):,}")
    print(f"   MDR - Active (1): {mdr_counts.get(1, 0):,}, Inactive (0): {mdr_counts.get(0, 0):,}")
    
    # Extract all active compounds (label=1) from each dataset
    print(f"\n🧪 Extracting active compounds (label=1)...")
    
    active_compounds = []
    
    # H37Rv actives
    h37rv_active = h37rv_df[h37rv_df['label'] == 1].copy()
    h37rv_active['task'] = 'h37rv'
    h37rv_active['source_dataset'] = 'h37rv_filtered_data_no_duplicates'
    active_compounds.append(h37rv_active[['canonical_smiles', 'mic_log', 'label', 'task', 'source_dataset']])
    
    # Resistant actives  
    resistant_active = resistant_df[resistant_df['label'] == 1].copy()
    resistant_active['task'] = 'resistant'
    resistant_active['source_dataset'] = 'resistant_df_no_duplicates'
    active_compounds.append(resistant_active[['canonical_smiles', 'mic_log', 'label', 'task', 'source_dataset']])
    
    # MDR actives
    mdr_active = mdr_df[mdr_df['label'] == 1].copy()
    mdr_active['task'] = 'mdr'
    mdr_active['source_dataset'] = 'mdr_no_duplicates'
    active_compounds.append(mdr_active[['canonical_smiles', 'mic_log', 'label', 'task', 'source_dataset']])
    
    # Combine all active compounds
    all_actives_detailed = pd.concat(active_compounds, ignore_index=True)
    
    print(f"✅ Extracted active compounds:")
    print(f"   H37Rv: {len(h37rv_active):,} active compounds")
    print(f"   Resistant: {len(resistant_active):,} active compounds")
    print(f"   MDR: {len(mdr_active):,} active compounds")
    print(f"   Total: {len(all_actives_detailed):,} task-compound pairs")
    
    # Create compound summary (one row per unique SMILES)
    print(f"\n🔍 Creating compound summary...")
    
    compound_summary = []
    
    for smiles in all_actives_detailed['canonical_smiles'].unique():
        compound_data = all_actives_detailed[all_actives_detailed['canonical_smiles'] == smiles]
        
        # Get all tasks this compound is active in
        tasks = sorted(compound_data['task'].tolist())
        
        # Get MIC values for each task (if available)
        mic_values = {}
        source_datasets = {}
        for _, row in compound_data.iterrows():
            mic_values[row['task']] = row['mic_log']
            source_datasets[row['task']] = row['source_dataset']
        
        compound_summary.append({
            'canonical_smiles': smiles,
            'active_tasks': ','.join(tasks),
            'num_active_tasks': len(tasks),
            'h37rv_mic_log': mic_values.get('h37rv', np.nan),
            'resistant_mic_log': mic_values.get('resistant', np.nan), 
            'mdr_mic_log': mic_values.get('mdr', np.nan),
            'h37rv_source': source_datasets.get('h37rv', ''),
            'resistant_source': source_datasets.get('resistant', ''),
            'mdr_source': source_datasets.get('mdr', ''),
            'threshold_used': threshold,
            'threshold_log_used': threshold_log
        })
    
    # Create final DataFrame
    active_summary = pd.DataFrame(compound_summary)
    
    print(f"\n📋 Summary statistics:")
    print(f"   Unique active compounds: {len(active_summary):,}")
    
    print(f"\n🎯 Active in multiple tasks:")
    task_counts = active_summary['num_active_tasks'].value_counts().sort_index()
    for num_tasks, count in task_counts.items():
        print(f"   {num_tasks} task(s): {count:,} compounds")
    
    print(f"\n📊 Task-specific activity counts:")
    for task in ['h37rv', 'resistant', 'mdr']:
        task_active = active_summary['active_tasks'].str.contains(task).sum()
        print(f"   {task}: {task_active:,} compounds")
    
    # Show some statistics about overlapping actives
    multi_task_actives = active_summary[active_summary['num_active_tasks'] > 1]
    if len(multi_task_actives) > 0:
        print(f"\n🔬 Multi-task active compounds: {len(multi_task_actives):,}")
        print("   Task combinations:")
        task_combo_counts = multi_task_actives['active_tasks'].value_counts()
        for combo, count in task_combo_counts.items():
            print(f"     {combo}: {count:,} compounds")
    
    return active_summary, all_actives_detailed

def save_active_compounds(active_summary, all_actives_detailed, output_dir=None):
    """Save active compounds to CSV files"""
    
    if output_dir is None:
        # Save to ../data/csv_files (organized data directory)
        output_dir = Path(__file__).parent.parent / "data" / "csv_files"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    
    # Create single comprehensive file with boolean columns
    comprehensive_df = active_summary.copy()
    
    # Add boolean columns for each task
    comprehensive_df['is_h37rv_active'] = comprehensive_df['active_tasks'].str.contains('h37rv')
    comprehensive_df['is_resistant_active'] = comprehensive_df['active_tasks'].str.contains('resistant')
    comprehensive_df['is_mdr_active'] = comprehensive_df['active_tasks'].str.contains('mdr')
    
    # Reorder columns for better readability
    column_order = [
        'canonical_smiles',
        'is_h37rv_active',
        'is_resistant_active', 
        'is_mdr_active',
        'num_active_tasks',
        'active_tasks',
        'h37rv_mic_log',
        'resistant_mic_log',
        'mdr_mic_log',
        'threshold_used',
        'threshold_log_used'
    ]
    
    comprehensive_df = comprehensive_df[column_order]
    
    # Save the single comprehensive file
    comprehensive_path = output_dir / "mtb_active_compounds_all.csv"
    comprehensive_df.to_csv(comprehensive_path, index=False)
    print(f"✅ Comprehensive active compounds file saved: {comprehensive_path}")
    print(f"   📊 Contains {len(comprehensive_df):,} unique SMILES active in at least one task")
    
    # Optional: Save the original summary for reference
    summary_path = output_dir / "active_compounds_summary_pre_separation.csv"
    active_summary.to_csv(summary_path, index=False)
    print(f"✅ Original summary saved: {summary_path}")
    
    return comprehensive_path, summary_path

def main():
    """Main function"""
    print("🚀 MTB Active Compounds Extraction (Pre-Separation)")
    print("=" * 60)
    print("📝 Extracting compounds with label=1 before train/test separation")
    print("=" * 60)
    
    # Extract active compounds
    result = extract_active_compounds_pre_separation()
    if result is None:
        print("❌ Failed to extract active compounds")
        return
    
    active_summary, all_actives_detailed = result
    
    # Save to CSV files
    print(f"\n💾 Saving results...")
    comprehensive_path, summary_path = save_active_compounds(active_summary, all_actives_detailed)
    
    print(f"\n🎉 Extraction completed!")
    print(f"📁 Main file created: {comprehensive_path}")
    print(f"📊 Contains {len(active_summary)} unique SMILES active in at least one task")
    
    # Show sample data
    print(f"\n👀 Sample active compounds (first 5):")
    sample_df = active_summary.head()[['canonical_smiles', 'active_tasks', 'num_active_tasks']]
    print(sample_df.to_string(index=False))
    
    print(f"\n📈 Summary by task count:")
    task_counts = active_summary['num_active_tasks'].value_counts().sort_index()
    for num_tasks, count in task_counts.items():
        percentage = (count / len(active_summary)) * 100
        print(f"   Active in {num_tasks} task(s): {count:,} compounds ({percentage:.1f}%)")

if __name__ == "__main__":
    main()