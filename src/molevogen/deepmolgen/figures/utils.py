from PIL import Image
from io import BytesIO
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

from molevogen.deepmolgen.representations import smUtils


def file2mols(path, number=100):
    from rdkit import Chem
    import random as rnd

    listSMILES = smUtils.readSmilesFile(path)

    listSMILES = rnd.sample(listSMILES, number)

    mols = [Chem.MolFromSmiles(smi) for smi in listSMILES]
    return mols


def DrawMolsZoomed(mols, molsPerRow=3, subImgSize=(200, 200)):

    from rdkit import Chem
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import IPythonConsole

    nRows = len(mols) // molsPerRow
    if len(mols) % molsPerRow:
        nRows += 1
    fullSize = (molsPerRow * subImgSize[0], nRows * subImgSize[1])
    full_image = Image.new('RGBA', fullSize)
    for ii, mol in enumerate(mols):
        if mol.GetNumConformers() == 0:
            AllChem.Compute2DCoords(mol)
        column = ii % molsPerRow
        row = ii // molsPerRow
        offset = (column*subImgSize[0], row * subImgSize[1])
        d2d = rdMolDraw2D.MolDraw2DCairo(subImgSize[0], subImgSize[1])
        d2d.DrawMolecule(mol)
        d2d.FinishDrawing()
        sub = Image.open(BytesIO(d2d.GetDrawingText()))
        full_image.paste(sub, box=offset)
    return full_image
