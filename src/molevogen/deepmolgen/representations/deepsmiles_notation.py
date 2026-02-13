
from molevogen.deepmolgen.representations.base_notation import baseNotation
from molevogen.deepmolgen.representations.smiles_notation import SMILESnotation
import deepsmiles
import copy


class deepSMILESnotation(SMILESnotation):
    def __init__(self, listSMILESTrain=None):
        super(deepSMILESnotation, self).__init__()

        if listSMILESTrain:
            raise NotImplementedError(
                "deepSMILES does not yet support vocab generation based on training data. Please set the vocabFromTrainData flag to False.")

        self.charToInt = {'#': 0, '%': 1, ')': 2, '+': 3, '-': 4, '=': 5, '[': 6, ']': 7,

                          '10': 8, '1': 9, '2': 10, '3': 11, '4': 12, '5': 13, '6': 14, '7': 15, '8': 16, '9': 17,

                          'B': 18, 'C': 19, 'F': 20, 'H': 21, 'I': 22, 'N': 23, 'O': 24, 'P': 25, 'S': 26, 'Br': 27, 'Cl': 28,

                          'b': 29, 'c': 30, 'i': 31, 'n': 32, 'o': 33, 'p': 34, 's': 35,

                          'G': 36, 'E': 37, 'A': 38}

        self.startToken, self.startInt = 'G', self.charToInt['G']
        self.endToken, self.endInt = 'E', self.charToInt['E']
        self.padToken, self.padInt = 'A', self.charToInt['A']

        self.charToIntSimple = copy.copy(self.charToInt)

        del self.charToIntSimple['G']
        del self.charToIntSimple['E']
        del self.charToIntSimple['A']

        self.intToChar = {v: k for k, v in self.charToInt.items()}
        self.charSetLength = len(self.charToInt)

        self.converter = deepsmiles.Converter(rings=True, branches=True)

    def _toSMILESsingle(self, molStr):
        try:
            return self.converter.decode(molStr)
        except:
            return None

    def _fromSMILESsingle(self, SMILE):
        return self.converter.encode(SMILE)

    def toSMILES(self, listStr):
        return baseNotation.toSMILES(self, listStr)

    def fromSMILES(self, listSMILES):
        return baseNotation.fromSMILES(self, listSMILES)
