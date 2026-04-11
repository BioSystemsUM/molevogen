### FROM RDKIT ####
#
# calculation of natural product-likeness as described in:
#
# Natural Product-likeness Score and Its Application for Prioritization of Compound Libraries
# Peter Ertl, Silvio Roggo, and Ansgar Schuffenhauer
# Journal of Chemical Information and Modeling, 48, 68-74 (2008)
# http://pubs.acs.org/doi/abs/10.1021/ci700286x
#
# for the training of this model only openly available data have been used
# ~50,000 natural products collected from various open databases
# ~1 million drug-like molecules from ZINC as a "non-NP background"
#
# peter ertl, august 2015
#

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator, RDConfig
import sys, math, gzip, pickle
import os.path
from collections import namedtuple
import pandas as pd


def readNPModel(filename='np_model/publicnp.model.gz'):
    """Reads and returns the scoring model,
    which has to be passed to the scoring functions."""
    
    filename = os.path.join(RDConfig.RDContribDir, 'NP_Score', 'publicnp.model.gz')
    fscore = pickle.load(gzip.open(filename))
    return fscore

def scoreMolWConfidence(mol, fscore):
    """Next to the NP Likeness Score, this function outputs a confidence value
    between 0..1 that descibes how many fragments of the tested molecule
    were found in the model data set (1: all fragments were found).
    Returns namedtuple NPLikeness(nplikeness, confidence)"""

    if mol is None:
        raise ValueError('invalid molecule')
    _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    fp = _morgan_gen.GetSparseCountFingerprint(mol)
    bits = fp.GetNonzeroElements()

    # calculating the score
    score = 0.0
    bits_found = 0
    for bit in bits:
        if bit in fscore:
            bits_found += 1
            score += fscore[bit]
    try:
        score /= float(mol.GetNumAtoms())
        confidence = float(bits_found / len(bits))
    except ZeroDivisionError:
        score = 0.0
        confidence = 1.0

    # preventing score explosion for exotic molecules
    if score > 4:
        score = 4. + math.log10(score - 4. + 1.)
    elif score < -4:
        score = -4. - math.log10(-4. - score + 1.)
        
    NPLikeness = namedtuple("NPLikeness", "nplikeness,confidence")
    return NPLikeness(score, confidence)


def scoreMol(mol, fscore):
    """Calculates the Natural Product Likeness of a molecule.
    Returns the score as float in the range -5..5."""
    return scoreMolWConfidence(mol, fscore).nplikeness


def processMols(fscore, suppl):
    listScores = []
    for mol in suppl:
        
        if mol is None: listScores.append(-5.0)
        else: listScores.append( scoreMol(mol, fscore) )
           
    return listScores

