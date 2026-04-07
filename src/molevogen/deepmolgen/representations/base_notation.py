from rdkit import Chem
import numpy as np

from multiprocessing import Pool


class baseNotation():
    """
    Base class for SMILES, SELFIES, and DeepSMILES notations
    """

    def __init__(self):
        """
        Initialize baseNotation class. This class is not meant to be used directly. Instead, use SMILESnotation, SELFIESnotation, or DeepSMILESnotation.

        """
        # These attributes will be set by subclasses
        self.charToInt: dict[str, int] = {}
        self.padToken: str = ""
        self.startToken: str = ""
        self.endToken: str = ""
        self.padInt: int = 0
        self.startInt: int = 0
        self.endInt: int = 0

    @property
    def charSetLength(self):
        return len(self.charToInt)

    @property
    def intToChar(self):
        """Dynamic inverse mapping of current `charToInt`.

        Returns a dict mapping integer indices -> token strings. Using a
        property avoids stale mappings when `charToInt` is mutated by
        subclasses after initialization.
        """
        return {v: k for k, v in self.charToInt.items()}

    def _canonSMILES(self, SMILES):
        """
        Canonicalize SMILES string

        SMILES: SMILES string. If None, return None

        Returns: Canonicalized SMILES string
        """
        if SMILES is None:
            return None

        mol = Chem.MolFromSmiles(SMILES)
        return SMILES if mol is None else Chem.MolToSmiles(mol)  # type: ignore

    def toOneHot(self, listStr):
        raise NotImplementedError

    def fromOneHot(self, listOneHots):
        listStr = []
        for line in listOneHots:
            molStr = ""
            for elems in line:
                asInt = int(np.argmax(elems))
                token = self.intToChar.get(asInt)
                if token is None:
                    # Fallback: use padToken if available, else skip
                    token = getattr(self, 'padToken', '')
                    # warn once per occurrence
                    import warnings
                    warnings.warn(
                        f"Index {asInt} not found in intToChar mapping; falling back to '{token}'")
                molStr += token
            listStr.append(molStr)

        return listStr

    def toIntList(self, listStr):
        raise NotImplementedError

    def toIntVector(self, listStr):
        """ Convert to numpy and pad ends """

        listIntVect = self.toIntList(listStr)

        maxLen = len(max(listIntVect, key=len))
        listIntVect = [x + [self.padInt] *
                       (maxLen-len(x)) for x in listIntVect]

        X = np.array(listIntVect, dtype=np.float32)
        return X

    def fromIntVector(self, intVector, cleanSpecialTokens=True):
        """
        Convert intVector to list of strings, optionally removing special tokens (pad, start, end).
        """
        listStr = []
        for i in range(len(intVector)):
            molStr = ""
            for j in range(len(intVector[i])):
                token = self.intToChar[intVector[i][j]]
                if cleanSpecialTokens and token in [self.padToken, self.startToken, self.endToken]:
                    continue
                molStr += token
            listStr.append(molStr)

        return listStr

    def _fromSMILESsingle(self, SMILES):
        raise NotImplementedError

    def _toSMILESsingle(self, notation):
        raise NotImplementedError

    def toSMILES(self, listStr):
        padded = False

        # Handle padded input case
        if isinstance(listStr[0], str) and self.startToken in listStr[0]:
            padded = True
            listStr = [
                mol.replace(self.padToken, "").replace(
                    self.startToken, "").split(self.endToken)[0]
                for mol in listStr
            ]

        # Convert to SMILES with _toSMILESsingle
        if len(listStr) < 1024:
            listSMILES = [self._toSMILESsingle(molStr) for molStr in listStr]
            listSMILES = [self._canonSMILES(smi) for smi in listSMILES]
        else:
            mtPool = Pool()
            listSMILES = mtPool.map(self._toSMILESsingle, listStr)
            listSMILES = mtPool.map(self._canonSMILES, listSMILES)
            mtPool.close()
            mtPool.join()

        # Re-pad if input was padded
        if padded:
            intVectors = self.toIntList(listSMILES)
            maxLen = max(len(vec) for vec in intVectors)
            listSMILES = [
                f"{self.startToken}{mol}{self.endToken}{self.padToken * (maxLen - len(intVectors[i]))}"
                for i, mol in enumerate(listSMILES)
            ]

        return listSMILES

    def fromSMILES(self, listSMILES):
        """
        Convert SMILES to notation. If SMILES is padded, then the output will be padded as well. If SMILES is not padded, then the output will not be padded.

        listSMILES: List of SMILES strings
        """
        from molevogen.deepmolgen.representations.smiles_notation import SMILESnotation
        padded = False
        smiNotation = SMILESnotation()
        # check if SMILES is padded. If so, remove padding. If not, do nothing.
        if smiNotation.startToken in listSMILES[0]:
            padded = True
            listSMILES = [smi.replace(smiNotation.padToken, "").replace(
                smiNotation.startToken, "").split(smiNotation.endToken)[0] for smi in listSMILES]

        if len(listSMILES) < 1024:  # if fewer than 1024 molecules, use single thread
            listStr = [self._fromSMILESsingle(
                smile) for smile in listSMILES]   # Single thread
        else:  # if more than 1024 molecules, use multi thread
            mtPool = Pool()
            listStr = mtPool.map(self._fromSMILESsingle,
                                 listSMILES)  # Multi thread
            mtPool.close()
            mtPool.join()

        if padded:  # Pad to largest SMILES
            intVectors = self.toIntList(listStr)
            largestMolStr = max([len(molStr) for molStr in intVectors])
            listStr = [str(self.startToken + molStr + self.endToken) + self.padToken*(
                largestMolStr-len(intVectors[i])) for i, molStr in enumerate(listStr)]

        return listStr
