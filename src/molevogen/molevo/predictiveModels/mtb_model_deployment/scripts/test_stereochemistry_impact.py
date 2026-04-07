#!/usr/bin/env python3
"""
Test Stereochemistry Impact on MTB Predictions
Compares predictions for molecules with and without stereochemical information
"""

# Fix MKL threading issues
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"

import sys
import pandas as pd
import numpy as np
from pathlib import Path
import re

# Add MTB deployment package to path - go up one directory from scripts/
sys.path.append(str(Path(__file__).parent.parent))

def remove_stereochemistry(smiles):
    """Remove stereochemistry symbols from SMILES"""
    # Remove @ and @@ symbols (chiral centers) - handle bracketed atoms properly
    # Replace [C@@H] with [CH], [C@H] with [CH], etc.
    smiles_no_stereo = re.sub(r'\[([A-Z][a-z]?)@+([HX0-9]*)\]', r'[\1\2]', smiles)
    
    # Remove standalone @ symbols
    smiles_no_stereo = re.sub(r'@+', '', smiles_no_stereo)
    
    # Remove E/Z stereochemistry indicators
    smiles_no_stereo = re.sub(r'[/\\]', '', smiles_no_stereo)
    
    return smiles_no_stereo

def has_stereochemistry(smiles):
    """Check if SMILES contains stereochemistry information"""
    return bool(re.search(r'[@/\\]', smiles))

def test_stereochemistry_impact():
    """Test impact of stereochemistry on predictions"""
    
    print("🧪 Testing Stereochemistry Impact on MTB Predictions")
    print("=" * 60)
    
    # Load active compounds - check organized location first
    active_file_data = "../data/csv_files/mtb_active_compounds_all.csv"
    active_file_parent = "../mtb_active_compounds_all.csv"
    
    if Path(active_file_data).exists():
        active_file = active_file_data
    elif Path(active_file_parent).exists():
        active_file = active_file_parent
    else:
        print(f"❌ File not found in either location:")
        print(f"   {active_file_data}")
        print(f"   {active_file_parent}")
        return
    
    df = pd.read_csv(active_file)
    print(f"📁 Loaded {len(df)} active compounds")
    
    # Find compounds with stereochemistry
    stereo_compounds = df[df['canonical_smiles'].apply(has_stereochemistry)]
    print(f"🔍 Found {len(stereo_compounds)} compounds with stereochemistry")
    
    # Test a subset (20 compounds)
    test_compounds = stereo_compounds.sample(n=min(20, len(stereo_compounds)), random_state=42)
    print(f"🎯 Testing {len(test_compounds)} compounds")
    
    # Import MTB predictor
    try:
        from mtb_api import MTBPredictor
        predictor = MTBPredictor()
        print("✅ MTB Predictor initialized")
        print(f"   Deployment dir: {predictor.deployment_dir}")
        print(f"   Checkpoint: {predictor.checkpoint_name}")
    except Exception as e:
        print(f"❌ Error initializing MTB Predictor: {e}")
        return
    
    results = []
    
    print("\n🧬 Testing compounds...")
    
    for i, (idx, row) in enumerate(test_compounds.iterrows(), 1):
        original_smiles = row['canonical_smiles']
        no_stereo_smiles = remove_stereochemistry(original_smiles)
        
        print(f"\n{i:2d}. Testing compound:")
        print(f"    Original: {original_smiles}")
        print(f"    No stereo: {no_stereo_smiles}")
        
        try:
            # Get predictions for original SMILES
            print(f"🧬 Predicting: {original_smiles}")
            orig_pred = predictor.predict_single_dict(original_smiles)
            print(f"✅ H37Rv={orig_pred['h37rv']:.4f}, Resistant={orig_pred['resistant']:.4f}, MDR={orig_pred['mdr']:.4f}")
            
            # Get predictions for no-stereochemistry SMILES
            print(f"🧬 Predicting: {no_stereo_smiles}")
            no_stereo_pred = predictor.predict_single_dict(no_stereo_smiles)
            print(f"✅ H37Rv={no_stereo_pred['h37rv']:.4f}, Resistant={no_stereo_pred['resistant']:.4f}, MDR={no_stereo_pred['mdr']:.4f}")
            
            # Calculate differences
            h37rv_diff = abs(orig_pred['h37rv'] - no_stereo_pred['h37rv'])
            resist_diff = abs(orig_pred['resistant'] - no_stereo_pred['resistant'])
            mdr_diff = abs(orig_pred['mdr'] - no_stereo_pred['mdr'])
            max_diff = max(h37rv_diff, resist_diff, mdr_diff)
            
            print(f"    📊 Predictions:")
            print(f"       H37Rv:     {orig_pred['h37rv']:.4f} vs {no_stereo_pred['h37rv']:.4f} (Δ {h37rv_diff:.4f})")
            print(f"       Resistant: {orig_pred['resistant']:.4f} vs {no_stereo_pred['resistant']:.4f} (Δ {resist_diff:.4f})")
            print(f"       MDR:       {orig_pred['mdr']:.4f} vs {no_stereo_pred['mdr']:.4f} (Δ {mdr_diff:.4f})")
            print(f"    🎯 Max difference: {max_diff:.4f}")
            
            # Store results
            results.append({
                'original_smiles': original_smiles,
                'no_stereo_smiles': no_stereo_smiles,
                'h37rv_orig': orig_pred['h37rv'],
                'h37rv_no_stereo': no_stereo_pred['h37rv'],
                'h37rv_diff': h37rv_diff,
                'resist_orig': orig_pred['resistant'],
                'resist_no_stereo': no_stereo_pred['resistant'],
                'resist_diff': resist_diff,
                'mdr_orig': orig_pred['mdr'],
                'mdr_no_stereo': no_stereo_pred['mdr'],
                'mdr_diff': mdr_diff,
                'max_diff': max_diff,
                'original_active_tasks': row['active_tasks']
            })
            
        except Exception as e:
            print(f"❌ Error predicting: {e}")
            continue
    
        # Save results
        if results:
            results_df = pd.DataFrame(results)
            output_file = "../data/analysis/stereochemistry_impact_results.csv"
            
            # Ensure directory exists
            Path("../data/analysis").mkdir(parents=True, exist_ok=True)
            
            results_df.to_csv(output_file, index=False)
            print(f"\n💾 Results saved to: {output_file}")        # Analysis
        print(f"\n📈 ANALYSIS:")
        print(f"   Compounds tested: {len(results)}")
        
        print(f"\n📊 Difference Statistics:")
        print(f"   H37RV    : Mean={results_df['h37rv_diff'].mean():.4f}, Max={results_df['h37rv_diff'].max():.4f}, Std={results_df['h37rv_diff'].std():.4f}")
        print(f"   RESIST   : Mean={results_df['resist_diff'].mean():.4f}, Max={results_df['resist_diff'].max():.4f}, Std={results_df['resist_diff'].std():.4f}")
        print(f"   MDR      : Mean={results_df['mdr_diff'].mean():.4f}, Max={results_df['mdr_diff'].max():.4f}, Std={results_df['mdr_diff'].std():.4f}")
        
        print(f"\n🎯 Overall Impact:")
        print(f"   Mean max difference: {results_df['max_diff'].mean():.4f}")
        print(f"   Largest difference:  {results_df['max_diff'].max():.4f}")
        
        # Impact categories
        low_impact = len(results_df[results_df['max_diff'] < 0.01])
        med_impact = len(results_df[(results_df['max_diff'] >= 0.01) & (results_df['max_diff'] < 0.05)])
        high_impact = len(results_df[results_df['max_diff'] >= 0.05])
        
        print(f"\n📋 Impact Categories:")
        print(f"   Low impact (<1%):     {low_impact} compounds ({low_impact/len(results)*100:.1f}%)")
        print(f"   Medium impact (1-5%):  {med_impact} compounds ({med_impact/len(results)*100:.1f}%)")
        print(f"   High impact (>5%):     {high_impact} compounds ({high_impact/len(results)*100:.1f}%)")
        
        # Show most affected compounds
        if high_impact > 0:
            print(f"\n🔍 Most affected compounds (>5% difference):")
            high_impact_compounds = results_df[results_df['max_diff'] >= 0.05].sort_values('max_diff', ascending=False)
            for _, row in high_impact_compounds.iterrows():
                smiles_short = row['original_smiles'][:60] + "..." if len(row['original_smiles']) > 60 else row['original_smiles']
                print(f"   Δ {row['max_diff']:.3f}: {smiles_short}")
    
    print("\n🎉 Stereochemistry impact testing completed!")
    print(f"📁 Check ../data/analysis/stereochemistry_impact_results.csv for detailed results")

if __name__ == "__main__":
    test_stereochemistry_impact()