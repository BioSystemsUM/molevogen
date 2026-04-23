from molevogen.deepmolgen.representations.base_notation import baseNotation
import re
import copy
import numpy as np
import warnings
from typing import List, Optional

# Regex-based atomwise tokenizer — handles bracket atoms, two-letter
# elements, ring indices >=10, chirality, bonds, etc.
SMILES_TOKEN_REGEX = re.compile(
    r"""(
        \[[^\]]+\]       |   # bracket atom, e.g. [NH4+], [C@@H], [se]
        Br|Cl              |   # two-letter halogens
        %\d{2}             |   # ring indices >= 10, e.g. %10
        \.                 |   # disconnected components
        =|\#|-|\+|\\|/|:|~ |   # bonds / charge symbols
        \(|\)              |   # branches
        @@?                |   # chirality
        \*                 |   # wildcard
        \d                 |   # ring closures 0-9
        [A-Za-z]               # atoms / aromatic chars
    )""",
    re.VERBOSE,
)

# Try to import smilespe, but make it optional
try:
    from SmilesPE.pretokenizer import atomwise_tokenizer

    SMILESPE_AVAILABLE = True
except ImportError:
    SMILESPE_AVAILABLE = False
    atomwise_tokenizer = None
    warnings.warn(
        "SmilesPE not available. Install with 'pip install SmilesPE' to use tokenization_method='smilespe'"
    )


class SMILESnotation(baseNotation):
    def __init__(
        self,
        listSMILES=None,
        tokenization_method: str = "fixed_vocab",
        smilespe_vocab_path: Optional[str] = None,
        merge_halogens: bool = False,
    ):
        """
        Initialize SMILES notation with flexible tokenization.

        Parameters
        ----------
        listSMILES : list, optional
            List of SMILES strings for building vocabulary (when tokenization_method='char_level')
        tokenization_method : str
            One of 'fixed_vocab', 'char_level', or 'smilespe'
            - 'fixed_vocab': Use predefined vocabulary (backward compatible, default)
            - 'char_level': Build vocabulary from training data characters/tokens
            - 'smilespe': Use SMILES Pair Encoding (BPE) tokenizer
        smilespe_vocab_path : str, optional
            Path to smilespe vocabulary file (required if tokenization_method='smilespe')
        merge_halogens : bool, default False
            Only used with tokenization_method='char_level'. When True, multi-character
            atoms Cl and Br are kept as single tokens instead of being split into
            individual characters.
        """
        # Call parent init FIRST before we set up charToInt
        super(SMILESnotation, self).__init__()

        self.tokenization_method = tokenization_method
        self.merge_halogens = merge_halogens

        # Backward compatibility: if listSMILES provided but no method specified, use char_level
        if listSMILES is not None and tokenization_method == "fixed_vocab":
            print("Warning: listSMILES provided with fixed_vocab method. Switching to char_level.")
            self.tokenization_method = "char_level"

        # Initialize based on tokenization method
        if self.tokenization_method == "fixed_vocab":
            self._init_fixed_vocab()
        elif self.tokenization_method == "char_level":
            if listSMILES is None:
                raise ValueError("listSMILES required for tokenization_method='char_level'")
            self._init_char_level(listSMILES)
        elif self.tokenization_method == "atomwise":
            if listSMILES is None:
                raise ValueError("listSMILES required for tokenization_method='atomwise'")
            self._init_atomwise(listSMILES)
        elif self.tokenization_method == "smilespe":
            if not SMILESPE_AVAILABLE:
                raise ImportError("smilespe not available. Install with 'pip install smilespe'")
            if listSMILES is None:
                raise ValueError("listSMILES required for tokenization_method='smilespe'")
            self._init_smilespe(listSMILES)
        else:
            raise ValueError(
                f"Unknown tokenization_method: {tokenization_method}. "
                f"Use 'fixed_vocab', 'char_level', 'atomwise', or 'smilespe'"
            )

        # Add special tokens (same for all methods)
        self.charToInt["G"] = len(self.charToInt)
        self.charToInt["E"] = len(self.charToInt)
        self.charToInt["A"] = len(self.charToInt)

        # For char_level, use single-char special token for unk to avoid tokenization issues
        if self.tokenization_method == "char_level":
            # Single char unknown token
            self.charToInt["?"] = len(self.charToInt)
            unk_token = "?"
        else:
            # Multi-char unknown token for other methods
            self.charToInt["unk"] = len(self.charToInt)
            unk_token = "unk"

        print(f"Final vocabulary size with special tokens: {len(self.charToInt)}")
        print(
            f"Special tokens - G: {self.charToInt['G']}, E: {self.charToInt['E']}, A: {self.charToInt['A']}, unk: {self.charToInt.get(unk_token)}"
        )

        self.startToken, self.startInt = "G", self.charToInt["G"]
        self.endToken, self.endInt = "E", self.charToInt["E"]
        self.padToken, self.padInt = "A", self.charToInt["A"]
        self.unkToken = unk_token

        # Simple mapping without special tokens (for some operations)
        self.charToIntSimple = copy.copy(self.charToInt)
        del self.charToIntSimple["G"]
        del self.charToIntSimple["E"]
        del self.charToIntSimple["A"]

    def _init_fixed_vocab(self):
        """Initialize with predefined fixed vocabulary (backward compatible)."""
        self.tokenizerFlag = False
        self.charToInt = {
            "#": 0,
            "(": 1,
            ")": 2,
            "+": 3,
            "-": 4,
            "=": 5,
            "[": 6,
            "]": 7,
            "0": 8,
            "1": 9,
            "2": 10,
            "3": 11,
            "4": 12,
            "5": 13,
            "6": 14,
            "7": 15,
            "8": 16,
            "9": 17,
            "B": 18,
            "C": 19,
            "F": 20,
            "H": 21,
            "I": 22,
            "N": 23,
            "O": 24,
            "P": 25,
            "S": 26,
            "Br": 27,
            "Cl": 28,
            "b": 29,
            "c": 30,
            "i": 31,
            "n": 32,
            "o": 33,
            "p": 34,
            "s": 35,
            "/": 36,
            "\\": 37,
            "@": 38,
            "g": 39,
        }
        print("Using fixed vocabulary with size:", len(self.charToInt))

    def _init_char_level(self, listSMILES: List[str]):
        """Build vocabulary from training data with character-level tokens.

        When self.merge_halogens is True, Cl and Br are kept as single tokens;
        otherwise every character is its own token.
        """
        merge = self.merge_halogens
        label = "character-level (merge_halogens)" if merge else "TRUE character-level"
        print(f"Building {label} vocabulary from training set...")
        self.tokenizerFlag = True

        unique_tokens: set = set()
        for smi in listSMILES:
            if merge:
                unique_tokens.update(self._char_level_tokenize(smi))
            else:
                unique_tokens.update(smi)

        self.charToInt = {tok: idx for idx, tok in enumerate(sorted(unique_tokens))}

        print(
            f"{label} vocabulary created with size: {len(self.charToInt)} (before special tokens)"
        )
        print("Vocabulary:", self.charToInt)

    def _init_atomwise(self, listSMILES: List[str]):
        """Build vocabulary from training data using atomwise tokenization."""
        print("Building atomwise vocabulary from training set...")
        self.tokenizerFlag = True
        unique_tokens: set = set()
        for smi in listSMILES:
            tokens = SMILES_TOKEN_REGEX.findall(smi)
            unique_tokens.update(tokens)
        self.charToInt = {tok: idx for idx, tok in enumerate(sorted(unique_tokens))}
        print(
            f"Atomwise vocabulary created with size: {len(self.charToInt)} (before special tokens)"
        )

    def _init_smilespe(self, listSMILES: List[str]):
        """Initialize SMILES Pair Encoding tokenizer."""
        print("Building SMILES-PE vocabulary from training set...")
        self.tokenizerFlag = True
        # Tokenize all SMILES using SmilesPE's atomwise tokenizer
        self.tokenizedSMILES = self.tokenizeSMILES(listSMILES)
        self.charToInt = self.createCharToInt(self.tokenizedSMILES)
        print(f"SMILES-PE vocabulary created with size: {len(self.charToInt)}")
        print("Vocabulary:", self.charToInt)

    # Legacy property for backward compatibility
    @property
    def tokenizerFlag(self):
        """Backward compatibility: True if using char_level or smilespe."""
        return self.tokenization_method in ["char_level", "atomwise", "smilespe"]

    @tokenizerFlag.setter
    def tokenizerFlag(self, value: bool) -> None:
        """Backward compatibility setter — updates tokenization_method to match."""
        if not value:
            self.tokenization_method = "char_level_simple"
        # if True, tokenization_method is already 'char_level' or 'smilespe'

    def tokenizeSMILES(self, listSMILES):
        """
                Tokenize the SMILES strings in the training set

                Parameters
                ---------
                listSMILES : list of SMILES strings

                Returns
                -------
                tokenizedSMILES : list of tokenized SMILES strings
        """
        return [self.tokenize(smiles) for smiles in listSMILES]

    def tokenize(self, smiles):
        """
        Takes a SMILES string and returns a list of tokens.
        Tokenization method depends on self.tokenization_method.

        For 'fixed_vocab':
        - Preserves '[xx]' style groups as single tokens.
        - Preserves two-letter tokens like 'Br' and 'Cl' as single tokens.

        For 'char_level':
        - TRUE character-level: every single character is a token.

        For 'smilespe':
        - Uses SMILES Pair Encoding (BPE) tokenizer.
        """
        if self.tokenization_method == "smilespe":
            # Use SmilesPE's atomwise tokenizer
            assert atomwise_tokenizer is not None
            return atomwise_tokenizer(smiles)

        if self.tokenization_method == "atomwise":
            tokens = SMILES_TOKEN_REGEX.findall(smiles)
            if "".join(tokens) != smiles:
                warnings.warn(
                    f"SMILES not fully tokenized (atomwise): {smiles} → {''.join(tokens)}"
                )
            return tokens

        if self.tokenization_method == "char_level":
            if self.merge_halogens:
                return self._char_level_tokenize(smiles)
            return list(smiles)

        # Atomwise tokenization for 'fixed_vocab'
        # Regex to capture '[...]' groups as one token
        regex = r"(\[[^\[\]]+\])"

        # Split string, preserving bracket groups
        char_list = re.split(regex, smiles)

        tokenized = []
        for fragment in char_list:
            if not fragment:  # Skip empty strings
                continue
            if fragment.startswith("[") and fragment.endswith("]"):
                tokenized.append(fragment)  # Entire bracket group as one token
            else:
                # In non-bracket fragments, preserve common two-letter tokens like Br and Cl
                i = 0
                while i < len(fragment):
                    # Check for two-letter tokens first (Br, Cl)
                    two = fragment[i : i + 2]
                    if two in ("Br", "Cl", "@@"):
                        tokenized.append(two)
                        i += 2
                        continue
                    # Otherwise, single-character token
                    tokenized.append(fragment[i])
                    i += 1

        return tokenized

    @staticmethod
    def _char_level_tokenize(smiles: str) -> List[str]:
        """Character-level tokenization that keeps Br and Cl as single tokens."""
        tokens: list = []
        i = 0
        while i < len(smiles):
            two = smiles[i : i + 2]
            if two in ("Br", "Cl"):
                tokens.append(two)
                i += 2
            else:
                tokens.append(smiles[i])
                i += 1
        return tokens

    def replace_halogen(self, string):
        """Regex to replace Br and Cl with single letters"""
        br = re.compile("Br")
        cl = re.compile("Cl")
        string = br.sub("R", string)
        string = cl.sub("L", string)

        return string

    def createCharToInt(self, listTokenizedSMILES):
        """
        Create a dictionary of indices for the atoms and bonds in the sorted atoms_set

        Parameters
        ----------
        listTokenizedSMILES : list of tokenized SMILES strings

        Returns
        -------
        atomsToInt : dictionary of indices for the atoms and bonds in the sorted atoms_set
        """
        # Create a set of all atoms and bonds in the training set
        atoms_set = {atom for smiles in listTokenizedSMILES for atom in smiles}

        # Create a dictionary of indices for the atoms and bonds in the sorted atoms_set
        atomsToInt = {atom: i for i, atom in enumerate(sorted(atoms_set))}

        # Add the unk token to the dictionary
        # atomsToInt['unk'] = len(atomsToInt)
        return atomsToInt

    def toOneHot(self, listStr):
        """
        Convert list of strings to one-hot encoding.
        Routes to appropriate method based on tokenization_method.
        """
        if self.tokenization_method in ["char_level", "atomwise", "smilespe"]:
            return self.toOneHotTokenizer(listStr)

        # Fixed vocabulary: original character-level encoding
        intVectors = self.toIntList(listStr)
        largestMolStr = 0
        for molStr in intVectors:
            if len(molStr) > largestMolStr:
                largestMolStr = len(molStr)

        X = np.zeros((len(listStr), largestMolStr, self.charSetLength), dtype=np.float32)
        for i, smile in enumerate(listStr):
            j = 0
            k = 0
            while j < X.shape[1]:
                # Pad ends
                if j >= len(smile):
                    X[i, k, self.padInt] = 1

                elif smile[j : j + 2] in self.charToInt:
                    X[i, k, self.charToInt[smile[j : j + 2]]] = 1
                    j += 1

                elif smile[j] in self.charToInt:
                    X[i, k, self.charToInt[smile[j]]] = 1

                else:
                    raise KeyError(
                        str(
                            f"SMILES contains unsupported char '{str(smile[j])}' at: ({str(i)}:{j}). Consider using smUtils.SMILESdictCheck() for input pre-processing."
                        )
                    )

                j += 1
                k += 1

        return X

    def toOneHotTokenizer(self, tokenizedSMILES: List[List[str]]) -> np.ndarray:
        """
        Convert list of tokenized SMILES strings to one-hot encoded numpy array.
        Handles both char_level and smilespe tokenization methods.
        """
        largestMolStr = 0
        for molStr in tokenizedSMILES:
            if len(molStr) > largestMolStr:
                largestMolStr = len(molStr)

        X = np.zeros((len(tokenizedSMILES), largestMolStr, self.charSetLength), dtype=np.float32)

        for i, tokenized_smile in enumerate(tokenizedSMILES):
            j = 0
            k = 0
            while j < X.shape[1]:
                # Add Padding at the end
                if j >= len(tokenized_smile):
                    X[i, k, self.padInt] = 1
                elif tokenized_smile[j] in self.charToInt:
                    X[i, k, self.charToInt[tokenized_smile[j]]] = 1
                else:
                    # Map unknown token to unk index and warn
                    unk_index = self.charToInt.get(self.unkToken)
                    if unk_index is not None:
                        X[i, k, unk_index] = 1
                        warnings.warn(
                            f"SMILES contains unsupported token '{tokenized_smile[j]}' at: ({i}:{j}) - mapping to '{self.unkToken}' token"
                        )
                    else:
                        raise ValueError(
                            f"Unknown token '{tokenized_smile[j]}' at ({i}:{j}) and no '{self.unkToken}' present in vocabulary"
                        )
                j += 1
                k += 1
        return X

    def toIntList(self, listStr):
        """
        Convert list of Strings to list of Integers.
        Handles both tokenized and non-tokenized input.
        """
        if self.tokenization_method in ["char_level", "atomwise", "smilespe"]:
            listIntVect = []
            for i, tokenized_smile in enumerate(listStr):
                # If not tokenized yet, tokenize it
                if isinstance(tokenized_smile, str):
                    tokenized_smile = self.tokenize(tokenized_smile)

                # Add token IDs to listIntVect
                intVect = []
                for atom in tokenized_smile:
                    try:
                        index = self.charToInt[atom]
                    except KeyError as e:
                        # Map unknown token to unk index if available, otherwise raise
                        unk_index = self.charToInt.get(self.unkToken)
                        if unk_index is None:
                            raise ValueError(
                                f"Unknown token '{atom}' and no '{self.unkToken}' present in vocabulary"
                            ) from e
                        index = unk_index
                        warnings.warn(f"Unknown token '{atom}' mapped to '{self.unkToken}'")
                    intVect.append(index)
                listIntVect.append(intVect)
        else:
            # Fixed vocabulary: character-by-character processing
            listIntVect = [[] for _ in range(len(listStr))]
            for i, smile in enumerate(listStr):
                j = 0
                while j < len(listStr[i]):
                    # add Br / Cl / @@ / \\
                    if smile[j : j + 2] in self.charToInt:
                        listIntVect[i].append(self.charToInt[smile[j : j + 2]])
                        j += 1
                    elif smile[j] in self.charToInt:
                        listIntVect[i].append(self.charToInt[smile[j]])
                    else:
                        unk_index = self.charToInt.get(self.unkToken)
                        if unk_index is None:
                            raise KeyError(
                                str(
                                    f"SMILES contains unsupported char '{smile[j]}' at: ({i}:{j}). Consider using smUtils.SMILESdictCheck() for input pre-processing."
                                )
                            )
                        listIntVect[i].append(unk_index)
                        warnings.warn(
                            f"SMILES char '{smile[j]}' at ({i}:{j}) not in vocabulary, mapped to '{self.unkToken}'."
                        )
                    j += 1

        return listIntVect

    def _toSMILESsingle(self, notation):
        """SMILES is already SMILES; return as-is."""
        return notation if isinstance(notation, str) else "".join(notation)

    def _fromSMILESsingle(self, SMILES):
        """For fixed_vocab, notation == SMILES; return as-is."""
        return SMILES

    def toSMILES(self, listStr):
        if not listStr:  # Handle empty list
            return []
        if isinstance(listStr[0], list):
            return ["".join(tokens) for tokens in listStr]
        return listStr

    def fromSMILES(self, listSMILES):
        """
        Convert SMILES strings to tokenized representation.
        For fixed_vocab: returns strings as-is
        For char_level and smilespe: returns tokenized lists
        """
        if self.tokenization_method in ["char_level", "atomwise", "smilespe"]:
            listSMILESTokenized = [self.tokenize(smile) for smile in listSMILES]
            return listSMILESTokenized
        return listSMILES
