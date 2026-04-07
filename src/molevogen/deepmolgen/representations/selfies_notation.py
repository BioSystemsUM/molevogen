from molevogen.deepmolgen.representations.base_notation import baseNotation

import selfies
import copy
import numpy as np
import warnings


class SELFIESnotation(baseNotation):
    def __init__(self, listSMILESTrain=None):
        super(SELFIESnotation, self).__init__()

        if listSMILESTrain:
            print('Vocabulary is being created from training set.')
            self.tokenizerFlag = True

            # Convert SMILES to SELFIES with error handling
            listSELFIES = []
            valid_count = 0
            error_count = 0
            # Cache: maps original SMILES index → encoded SELFIES string (skip failures)
            self._smiles_to_selfies_cache: dict = {}

            for i, smi in enumerate(listSMILESTrain):
                try:
                    selfies_str = selfies.encoder(smi)
                    listSELFIES.append(selfies_str)
                    self._smiles_to_selfies_cache[smi] = selfies_str
                    valid_count += 1
                except Exception as e:
                    error_count += 1
                    if error_count <= 10:
                        print(
                            f"  Warning: Skipping invalid SMILES {i+1}: {smi} (Error: {e})")
                    elif error_count == 11:
                        print("  ... (suppressing further error messages)")

            print(
                f'Vocabulary creation stats: {valid_count} valid, {error_count} invalid SMILES')

            if not listSELFIES:
                raise ValueError(
                    "No valid SMILES found for vocabulary creation!")

            self.tokens = selfies.get_alphabet_from_selfies(listSELFIES)
            # Sort tokens for deterministic ordering
            self.tokens = sorted(self.tokens)
            self.charToInt = {token: i for i, token in enumerate(self.tokens)}
            print('Vocabulary created with size:', len(self.charToInt))
            print('Vocabulary:', self.charToInt)
        else:
            self.tokenizerFlag = False
            self._smiles_to_selfies_cache: dict = {}
            self.charToInt = {
                '[C]': 0, '[O]': 1, '[N]': 2, '[S]': 3, '[Cl]': 4, '[Br]': 5, '[P]': 6, '[F]': 7, '[I]': 8,
                '[=C]': 9, '[=O]': 10, '[=N]': 11, '[=S]': 12, '[=P]': 13,
                '[#C]': 14, '[#O]': 15, '[#N]': 16, '[NHexpl]': 17,
                '[Branch1_1]': 18, '[Branch1_2]': 19, '[Branch1_3]': 20,
                '[Branch2_1]': 21, '[Branch2_2]': 22, '[Branch2_3]': 23,
                '[Ring1]': 24, '[Ring2]': 25, '[Expl=Ring1]': 26, '[Expl=Ring2]': 27
            }

        self.charToInt['[G]'] = len(self.charToInt)
        self.charToInt['[E]'] = len(self.charToInt)
        self.charToInt['[A]'] = len(self.charToInt)
        # No operation token for unknown tokens
        self.charToInt['[nop]'] = len(self.charToInt)

        self.startToken, self.startInt = '[G]', self.charToInt['[G]']
        self.endToken, self.endInt = '[E]', self.charToInt['[E]']
        self.padToken, self.padInt = '[A]', self.charToInt['[A]']

        self.charToIntSimple = copy.copy(self.charToInt)
        del self.charToIntSimple['[G]']
        del self.charToIntSimple['[E]']
        del self.charToIntSimple['[A]']

    def tokenize(self, selfies_str):
        """Splits SELFIES string into list of tokens."""
        molParts = selfies_str.split("]")[:-1]
        return [part + "]" for part in molParts]

    def toIntList(self, listStr):
        """Convert list of SELFIES strings or token lists to integer lists."""
        listInt = []
        for mol in listStr:
            if isinstance(mol, list):
                tokens = mol
            else:
                tokens = self.tokenize(mol)

            intVect = []
            for token in tokens:
                try:
                    intVect.append(self.charToInt[token])
                except KeyError:
                    intVect.append(self.charToInt['[nop]'])
                    warnings.warn(
                        f"Unknown token:' {token} 'replaced with [nop]. Consider extending vocabulary.")
            listInt.append(intVect)
        return listInt

    def toOneHot(self, listStr):
        """One-hot encode SELFIES strings or token lists."""
        if self.tokenizerFlag:
            return self.toOneHotTokenizer(listStr)

        intVectors = self.toIntList(listStr)
        maxLen = max(len(vec) for vec in intVectors)
        X = np.zeros((len(listStr), maxLen, self.charSetLength),
                     dtype=np.float32)

        for i, vec in enumerate(intVectors):
            for j in range(maxLen):
                if j < len(vec):
                    X[i, j, vec[j]] = 1
                else:
                    X[i, j, self.padInt] = 1
        return X

    def toOneHotTokenizer(self, tokenizedList):
        """One-hot encode tokenized SELFIES lists."""
        intVectors = self.toIntList(tokenizedList)
        maxLen = max(len(vec) for vec in intVectors)
        X = np.zeros((len(tokenizedList), maxLen,
                      self.charSetLength), dtype=np.float32)

        for i, vec in enumerate(intVectors):
            for j in range(maxLen):
                if j < len(vec):
                    X[i, j, vec[j]] = 1
                else:
                    X[i, j, self.padInt] = 1
        return X

    def _neutralize_token(self, token):
        """Simplifies token by removing charge or explicit hydrogen."""
        neutral = token
        for symbol in ["+", "-", "H"]:
            if symbol in neutral:
                neutral = neutral.split(symbol)[0] + "]"
        return neutral

    def _toSMILESsingle(self, molStr):
        return selfies.decoder(molStr)

    def _fromSMILESsingle(self, SMILE):
        return selfies.encoder(SMILE)

    def toSMILES(self, listStr):
        processedList = []
        for s in listStr:
            if isinstance(s, list):
                s = ''.join(s)
            processedList.append(self._toSMILESsingle(s))
        return processedList

    def fromSMILES(self, listSMILES):
        """Convert SMILES strings → SELFIES tokens. Input must be SMILES."""
        results = []
        skipped_count = 0
        for i, s in enumerate(listSMILES):
            try:
                # Use cached encoding from __init__ if available (avoids re-encoding)
                if s in self._smiles_to_selfies_cache:
                    selfies_str = self._smiles_to_selfies_cache[s]
                else:
                    selfies_str = self._fromSMILESsingle(s)
                    self._smiles_to_selfies_cache[s] = selfies_str
                if self.tokenizerFlag:
                    results.append(self.tokenize(selfies_str))
                else:
                    results.append(selfies_str)
            except selfies.exceptions.EncoderError as e:
                # Skip molecules that violate SELFIES semantic constraints
                skipped_count += 1
                if skipped_count <= 10:  # Only print first 10 to avoid spam
                    print(
                        f"  Warning: Skipping SMILES {i} (SELFIES encoding failed): {s[:50]}...")

        if skipped_count > 10:
            print(
                f"  ... (suppressed {skipped_count - 10} more SELFIES encoding errors)")
        if skipped_count > 0:
            print(
                f"Total skipped: {skipped_count}/{len(listSMILES)} molecules due to SELFIES constraints")

        return results

    def _fromSMILES_old(self, listSMILES):
        """Legacy version without error handling"""
        if self.tokenizerFlag:
            # Return tokenized lists when tokenizerFlag is True
            return [self.tokenize(self._fromSMILESsingle(s)) for s in listSMILES]
        else:
            # Return strings when tokenizerFlag is False
            return [self._fromSMILESsingle(s) for s in listSMILES]
