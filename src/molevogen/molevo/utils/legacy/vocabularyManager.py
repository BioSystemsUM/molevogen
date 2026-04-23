import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed


class VocabularyManager:
    def __init__(self):

        atoms = [
            "H",
            "He",
            "Li",
            "Be",
            "B",
            "C",
            "N",
            "O",
            "F",
            "Ne",
            "Na",
            "Mg",
            "Al",
            "Si",
            "P",
            "S",
            "Cl",
            "Ar",
            "K",
            "Ca",
            "Sc",
            "Ti",
            "V",
            "Cr",
            "Mn",
            "Fe",
            "Co",
            "Ni",
            "Cu",
            "Zn",
            "Ga",
            "Ge",
            "As",
            "Se",
            "Br",
            "Kr",
            "Rb",
            "Sr",
            "Y",
            "Zr",
            "Nb",
            "Mo",
            "Tc",
            "Ru",
            "Rh",
            "Pd",
            "Ag",
            "Cd",
            "In",
            "Sn",
            "Sb",
            "Te",
            "I",
            "Xe",
            "Cs",
            "Ba",
            "La",
            "Ce",
            "Pr",
            "Nd",
            "Pm",
            "Sm",
            "Eu",
            "Gd",
            "Tb",
            "Dy",
            "Ho",
            "Er",
            "Tm",
            "Yb",
            "Lu",
            "Hf",
            "Ta",
            "W",
            "Re",
            "Os",
            "Ir",
            "Pt",
            "Au",
            "Hg",
            "Tl",
            "Pb",
            "Bi",
            "Po",
            "At",
            "Rn",
            "Fr",
            "Ra",
            "Ac",
            "Th",
            "Pa",
            "U",
            "Np",
            "Pu",
            "Am",
            "Cm",
            "Bk",
            "Cf",
            "Es",
            "Fm",
            "Md",
            "No",
            "Lr",
            "Rf",
            "Db",
            "Sg",
            "Bh",
            "Hs",
            "Mt",
            "Ds",
            "Rg",
            "Cn",
            "Uut",
            "Uuq",
            "Uup",
            "Uuh",
            "Uus",
            "Uuo",
        ]
        special = [
            "(",
            ")",
            "[",
            "]",
            "=",
            "#",
            "@",
            "*",
            "%",
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            ".",
            "/",
            "\\",
            "+",
            "-",
            "se",
            "te",
            "c",
            "n",
            "o",
            "s",
        ]
        padding = ["G", "A", "E"]

        self.table = sorted(atoms, key=len, reverse=True) + special + padding
        self.table_len = len(self.table)

    def cleanTable(self, smiles):
        p = Parallel(n_jobs=-1)
        smiles = p([delayed(self.tokenize)(s) for s in tqdm(smiles)])
        smiles.append(["G", "A", "E"])
        chars = set(x for seq in smiles if seq is not None for x in seq)
        self.table = list(chars)
        self.table_len = len(self.table)
        print(self.table)
        print(self.table_len)

    def tokenize(self, smiles):
        N = len(smiles)
        i = 0
        token = []
        while i < N:
            found = False
            for j in range(self.table_len):
                symbol = self.table[j]
                if symbol == smiles[i : i + len(symbol)]:
                    token.append(symbol)
                    i += len(symbol)
                    found = True
                    break
            if not found:
                i += 1  # Skip unrecognized character
        return token

    def one_hot_encode(self, tokenized_smiles):  # for 1 smiles
        to_one_hot = {}
        for i, atom in enumerate(self.table):
            v = np.zeros(self.table_len)
            v[i] = 1
            to_one_hot[atom] = v

        result = np.array([to_one_hot[s] for s in tokenized_smiles])
        result = result.reshape((1, result.shape[0], result.shape[1]))
        return result, to_one_hot


class OneHotEncoder:
    def __init__(self, smiles, config):
        self.X = []
        self.y = []
        self.config = config
        self.voc = VocabularyManager()
        self.voc.cleanTable(smiles)
        self.nchars = self.voc.table_len
        # self.maxlen = max([len(s) for s in smiles]) + 3
        if self.config.maxlen >= self.config.ftmaxlen:
            self.maxlen = self.config.maxlen + 2
        else:
            self.maxlen = self.config.ftmaxlen + 2
        print(max([len(s) for s in smiles]), self.maxlen, "<-----------------------------------")
        _, self.to_one_hot = self.voc.one_hot_encode("G")

    def get_data(self, smiles):
        self.smiles = smiles
        return self.tokenize_smiles().pad_smiles().one_hot_encode()

    def tokenize_smiles(self):
        smiles_list = list(self.smiles) if not isinstance(self.smiles, list) else self.smiles
        print(f"tokenizing {len(smiles_list)} smiles...")
        voc = self.voc
        p = Parallel(n_jobs=-1)
        self.smiles = p([delayed(voc.tokenize)(s) for s in tqdm(smiles_list)])
        print("done.")
        return self

    def pad_smiles(self):
        maxlen = self.maxlen
        padded_smiles = []
        print("padding smiles...")
        for s in tqdm(self.smiles):
            s = s if s is not None else []
            padded_s = ["G"] + s + ["E"] + ["A" for _ in range(maxlen - len(s) - 1)]
            padded_smiles.append(padded_s)
        self.smiles = padded_smiles
        print("done.")
        return self

    def one_hot_encode(self):
        print("one hot encoding...")
        x_rows = []
        y_rows = []
        for atom in tqdm(self.smiles):
            if atom is None:
                continue
            x = [self.to_one_hot[char] for char in atom[:-1]]
            x_rows.append(x)

            y = [self.to_one_hot[char] for char in atom[1:]]
            y_rows.append(y)
        self.X = np.array(x_rows)
        self.y = np.array(y_rows)
        print("done.")
        return self.X, self.y

    def resetOneHot(self):
        self.X = []
        self.y = []

    def conversors(self):
        char2int = {}
        int2char = {}
        for i, atom in enumerate(self.voc.table):
            char2int[atom] = i
            int2char[i] = atom
        return char2int, int2char


if __name__ == "__main__":
    pass
