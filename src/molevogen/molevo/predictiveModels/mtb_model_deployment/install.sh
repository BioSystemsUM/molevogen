#!/bin/bash

# MTB Model Deployment - Quick Installation Script
# This script sets up the required environments for MTB predictions

set -e  # Exit on any error

echo "🧪 MTB Model Deployment - Environment Setup"
echo "=========================================="

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in PATH"
    echo "Please install Anaconda or Miniconda first:"
    echo "https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
cd "$SCRIPT_DIR"

echo "📍 Working directory: $SCRIPT_DIR"

# Install PredInhib environment (required)
echo ""
echo "🔧 Installing PredInhib environment (required)..."
if conda env list | grep -q "predinhib"; then
    echo "⚠️  PredInhib environment already exists. Updating..."
    conda env update -f predinhib_env.yml
else
    echo "📦 Creating new PredInhib environment..."
    conda env create -f predinhib_env.yml
fi

# Test PredInhib installation
echo "🧪 Testing PredInhib environment..."
eval "$(conda shell.bash hook)"
conda activate predinhib

# Test basic imports
python -c "
import torch
import rdkit
import lightning
print('✅ Core dependencies working!')
"

# Test API import (but don't run prediction yet)
python -c "
from mtb_api import MTBPredictor
print('✅ MTB API can be imported!')
"

echo ""
echo "✅ PredInhib environment setup complete!"

# Ask about KPGT installation
echo ""
read -p "🤔 Do you want to install KPGT environment? (y/N): " install_kpgt

if [[ $install_kpgt =~ ^[Yy]$ ]]; then
    echo ""
    echo "🔧 Installing KPGT environment..."
    
    if conda env list | grep -q "KPGT"; then
        echo "⚠️  KPGT environment already exists. Updating..."
        conda env update -f kpgt_env.yml
    else
        echo "📦 Creating new KPGT environment..."
        conda env create -f kpgt_env.yml
    fi
    
    # Test KPGT
    echo "🧪 Testing KPGT environment..."
    conda activate KPGT
    python -c "
import torch
import dgl
print('✅ KPGT dependencies working!')
"
    
    echo ""
    echo "📥 KPGT Repository Setup:"
    echo "1. Clone KPGT: git clone https://github.com/lihan97/KPGT.git ~/KPGT"
    echo "2. Download model from: https://figshare.com/s/d488f30c23946cf6898f?file=35369662"
    echo "3. Place model at: ~/KPGT/models/pretrained/base/base.pth"
    echo "4. Update paths in config.py"
    
    # if you want to clone KPGT automatically
    read -p "🤖 Auto-clone KPGT repository to ~/KPGT? (y/N): " auto_clone
    
    if [[ $auto_clone =~ ^[Yy]$ ]]; then
        echo "📡 Cloning KPGT repository..."
        if [ -d "$HOME/KPGT" ]; then
            echo "⚠️  ~/KPGT already exists. Skipping clone."
        else
            cd ~
            git clone https://github.com/lihan97/KPGT.git
            echo "✅ KPGT cloned to ~/KPGT"
        fi
        
        # Create model directory
        mkdir -p ~/KPGT/models/pretrained/base/
        
        echo "⚠️  Manual step required:"
        echo "   Download base.pth from figshare and place at:"
        echo "   ~/KPGT/models/pretrained/base/base.pth"
    fi
    
    echo "✅ KPGT environment setup complete!"
else
    echo "⏭️  Skipping KPGT installation."
    echo "   (You can install it later by running: conda env create -f kpgt_env.yml)"
fi

# Final instructions
echo ""
echo "🎉 Installation Complete!"
echo "======================="
echo ""
echo "📋 Next Steps:"
echo "1. Activate environment: conda activate predinhib"
echo "2. Update paths in config.py if needed"
echo "3. Test prediction: python -c \"from mtb_api import predict; print(predict('CCO'))\""
echo ""
echo "📖 For detailed documentation, see:"
echo "   - README.md (API usage)"
echo "   - ENVIRONMENT_SETUP.md (detailed setup guide)"
echo ""
echo "🔧 Troubleshooting:"
echo "   - Make sure you're in the right conda environment"
echo "   - Check paths in config.py match your system"
echo "   - See ENVIRONMENT_SETUP.md for common issues"