import torch
import pickle
import pandas as pd
import numpy as np
import time
from multiprocessing import Pool, cpu_count
from rdkit import Chem
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit import rdBase
rdBase.DisableLog('rdApp.error')

# from keras.utils import to_categorical


def setSeed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _preprocess_smiles_chunk(args):
    """
    Worker function for parallel SMILES preprocessing.
    Must be at module level for pickling.

    Args:
        args: Tuple of (smiles_chunk, preprocessing_dict)

    Returns:
        List of preprocessed SMILES strings
    """
    smiles_chunk, preprocessing = args

    filter_invalid = preprocessing.get("filter_invalid", True)
    largest_fragment = preprocessing.get("largest_fragment", False)
    canonicalize = preprocessing.get("canonicalize", False)
    remove_stereo = preprocessing.get("remove_stereochemistry", False)

    processed = []
    for smi in smiles_chunk:
        # Salt stripping: keep only the largest fragment
        if largest_fragment and '.' in smi:
            frags = smi.split('.')
            smi = max(frags, key=len)

        mol = Chem.MolFromSmiles(smi)

        # Filter invalid
        if filter_invalid and mol is None:
            continue

        # If we need to modify the SMILES, do it in one step
        if canonicalize or remove_stereo:
            if mol is None:  # Create mol if we didn't filter
                mol = Chem.MolFromSmiles(smi)
                if mol is None:  # Still invalid, skip
                    continue
            smi = Chem.MolToSmiles(mol, isomericSmiles=not remove_stereo)

        processed.append(smi)

    return processed


def preprocess_smiles_parallel(smiles_list, preprocessing, n_jobs):
    """
    Efficiently preprocess SMILES using multiprocessing.
    Combines filtering, canonicalization, and stereochemistry removal in a single pass.

    Args:
        smiles_list: List of SMILES strings to preprocess
        preprocessing: Dict with filter_invalid, canonicalize, remove_stereochemistry flags
        n_jobs: Number of parallel workers to use

    Returns:
        List of preprocessed SMILES strings
    """
    # For small datasets, don't bother with multiprocessing overhead
    if len(smiles_list) < 10000:
        return _preprocess_smiles_chunk((smiles_list, preprocessing))

    # Split into chunks for parallel processing
    chunk_size = max(1, len(smiles_list) // n_jobs)
    chunks = [smiles_list[i:i + chunk_size]
              for i in range(0, len(smiles_list), chunk_size)]

    # Process in parallel
    with Pool(n_jobs) as pool:
        results = pool.map(_preprocess_smiles_chunk,
                           [(chunk, preprocessing) for chunk in chunks])

    # Flatten results
    return [smi for chunk_result in results for smi in chunk_result]


def preprocess_dataset(listSMILEStrain, listSMILESeval, configs):
    """
    Preprocess training and evaluation datasets.
    Handles filtering, canonicalization, and stereochemistry removal.

    Args:
        listSMILEStrain: List of training SMILES strings
        listSMILESeval: List of evaluation SMILES strings
        configs: Configuration dictionary with preprocessing settings

    Returns:
        tuple: (processed_train, processed_eval)
    """
    preprocessing = configs.get("preprocessing", {})

    # Check if any preprocessing is needed
    if not (preprocessing.get("filter_invalid", True) or
            preprocessing.get("largest_fragment", False) or
            preprocessing.get("canonicalize", False) or
            preprocessing.get("remove_stereochemistry", False)):
        return listSMILEStrain, listSMILESeval

    n_jobs = min(cpu_count(), configs.get("threads", cpu_count()))

    # Build dynamic message based on what's enabled
    operations = []
    if preprocessing.get("filter_invalid", True):
        operations.append("filtering")
    if preprocessing.get("largest_fragment", False):
        operations.append("salt stripping")
    if preprocessing.get("canonicalize", False):
        operations.append("canonicalizing")
    if preprocessing.get("remove_stereochemistry", False):
        operations.append("removing stereochemistry")

    ops_str = ", ".join(operations) if operations else "processing"
    print(f"Preprocessing SMILES using {n_jobs} cores ({ops_str})...")

    orig_train_count = len(listSMILEStrain)
    orig_eval_count = len(listSMILESeval)

    listSMILEStrain = preprocess_smiles_parallel(
        listSMILEStrain, preprocessing, n_jobs)
    listSMILESeval = preprocess_smiles_parallel(
        listSMILESeval, preprocessing, n_jobs)

    print(f"After preprocessing: {len(listSMILEStrain)}/{orig_train_count} train, "
          f"{len(listSMILESeval)}/{orig_eval_count} eval")

    return listSMILEStrain, listSMILESeval


smilesDict = {'#': 0, '(': 1, ')': 2, '+': 3, '-': 4, '=': 5, '[': 6, ']': 7,

              '0': 8, '1': 9, '2': 10, '3': 11, '4': 12, '5': 13, '6': 14, '7': 15, '8': 16, '9': 17,

              'B': 18, 'C': 19, 'F': 20, 'H': 21, 'I': 22, 'N': 23, 'O': 24, 'P': 25, 'S': 26, 'Br': 27, 'Cl': 28,

              'b': 29, 'c': 30, 'i': 31, 'n': 32, 'o': 33, 'p': 34, 's': 35}


def smilesDictADDspecial():
    smilesDict['G'] = 36
    smilesDict['E'] = 37
    smilesDict['A'] = 38


def smilesDictDELspecial():
    try:
        del smilesDict['G']
        del smilesDict['E']
        del smilesDict['A']
    except KeyError:
        return


def smilesDictADDisomeric():
    smilesDict['\\'] = 39
    smilesDict['/'] = 40
    smilesDict['@'] = 41
    smilesDict['@@'] = 42


def smilesDictDELisomeric():
    try:
        del smilesDict['\\']
        del smilesDict['/']
        del smilesDict['@']
        del smilesDict['@@']
    except KeyError:
        return


def getCharToInt(lang="SMILES", special=False, isomeric=False):
    if lang == "SMILES":
        if special == True:
            smilesDictADDspecial()
        if isomeric == True:
            smilesDictADDisomeric()
        toRet = smilesDict.copy()
        smilesDictDELspecial()
        smilesDictDELisomeric()
        return toRet


def getIntToChar(charToInt):
    return {v: k for k, v in charToInt.items()}


def saveObj(obj, fileDir):
    with open(fileDir+".pkl", 'wb') as f:
        pickle.dump(obj, f, -1)


def loadObj(fileDir):
    with open(fileDir, 'rb') as f:
        return pickle.load(f)


def writeSmilesFile(fileDir, listaSMILES, key=lambda x: x):
    with open(fileDir, "w") as outfile:
        for line in listaSMILES:
            outfile.write(key(line) + "\n")


def writeSMILES_ActivityFile(fileDir, tuples):
    with open(fileDir, "w") as outfile:
        for line in tuples:
            outfile.write(line[1] + " , " + line[0] + "\n")


def writeOnlyActivsFromFile(infile, outFile, inverse=False):

    if inverse:
        dicti = {"N": 1, "A": 0}
    else:
        dicti = {"N": 0, "A": 1}

    smiles, activity = readSMILES_ActivityFile(infile)
    activityPosNeg = np.array(np.reshape(strsToIntVector(
        activity, dicti), (len(activity))), dtype=bool)
    smiles = smiles[activityPosNeg]
    print(np.shape(smiles))
    writeSmilesFile(outFile, smiles)


def readSmilesFile(fileDir):
    smiles = []

    with open(fileDir, "r") as infile:
        for line in infile:
            if len(line) > 2:
                line = line.strip("\n")
                smiles.append(line)

    return smiles


def readSmilesFileClustered(fileDir):
    with open(fileDir, "rb") as infile:
        smiles_dict = pickle.load(infile)

    list_of_smiles = []
    # Iterate through the outer list
    for element in list(smiles_dict.values()):
        if type(element) is list:
            # If the element is of type list, iterate through the sublist
            for item in element:
                list_of_smiles.append(item)
        else:
            list_of_smiles.append(element)

    return smiles_dict, list_of_smiles


def readClusteredSmilesFile(fileDir):
    smiles = []
    df = pd.read_csv(fileDir)
    clusters = df['cluster'].unique()

    with open(fileDir, "r") as infile:
        for line in infile:
            if len(line) > 2:
                smiles.append(line.strip("\n"))

    return smiles


def readExcapeFile(fileDir):
    activity = []
    smiles = []
    with open(fileDir, "r") as infile:
        next(infile)
        for line in infile:
            line = line.split(",")
            activity.append(line[3])
            smiles.append(line[10].strip("\n"))

    return smiles, activity


def unpadSMILES(listSMILES):
    return [x.strip("A").strip("G").split("E")[0] for x in listSMILES]


def readSMILES_ActivityFile(fileDir):
    activity = []
    smiles = []
    with open(fileDir, "r") as infile:
        for line in infile:
            line = line.split(" , ")
            activity.append(line[0])
            smiles.append(line[1].strip("\n"))
    return np.array(smiles), np.array(activity)


def readEncodeFile(fileDir):

    listSMILES = readSmilesFile(fileDir)
    charToInt = getCharToInt(special=True)
    SMILES_encoded = SMILESToHotEncoded(listSMILES, charToInt)

    return SMILES_encoded


def readEncodeFile_SELFIES(fileDir):
    listSMILES = readSmilesFile(fileDir)

    listSELFIES = SMILEStoSELFIES(listSMILES)

    SELFIES_encoded = SELFIESToHotEncoded(listSELFIES)

    return SELFIES_encoded


def SMILEStoCanonical(listSMILES):

    canSMILES = [Chem.MolToSmiles(Chem.MolFromSmiles(smi), False)
                 for smi in listSMILES]

    return canSMILES


def SMILESdictCheck(listSMILES):

    for smile in listSMILES.copy():
        # for i, char in enumerate(smile):
        i = 0
        while i < len(smile):
            char = smile[i]
            doubleChar = smile[i:i+2]

            if not ((char in smilesDict) or (doubleChar in smilesDict)):
                print(char, "|", doubleChar)
                listSMILES.remove(smile)
                break
            elif doubleChar in smilesDict:
                i += 1
            i += 1

    return listSMILES


def SMILEStoFingerprints(listSMILES):
    _morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=6, fpSize=2048)
    listFinger = []
    i = 0
    for line in listSMILES:
        try:
            mol = Chem.MolFromSmiles(line)
            if mol is None:
                pass  # print(i, ">>", line)
            else:
                listFinger.append(
                    _morgan_gen.GetFingerprintAsBitVect(mol))
            i += 1
        except Exception:
            i += 1

    return listFinger


def SMILESToHotEncoded(listSMILES, charToInt):

    X = np.zeros((len(listSMILES), len(min(listSMILES, key=len)),
                 len(charToInt)), dtype=np.float32)
    for i, smile in enumerate(listSMILES):
        j = 0
        k = 0
        while j < X.shape[1]:
            # print("(", i, j ,")", smile[j], smile[j:j+2], smile[j:j+2] in charToInt)

            # add Br / Cl
            if smile[j:j+2] in charToInt:
                X[i, k, charToInt[smile[j:j+2]]] = 1
                j += 1

            # add atom / bond / ring / ...
            elif smile[j] in charToInt:
                X[i, k, charToInt[smile[j]]] = 1

            # Check if SMILE only has supported atoms / chars
            else:
                raise KeyError(str("SMILES contains unsupported char '" + str(smile[j]) + "' at: (" + str(
                    i) + ":" + str(j) + "). Consider using smUtils.SMILESdictCheck() for input pre-processing."))

            j += 1
            k += 1

    return X


def oneHotToSmiles(listOneHots):
    smilesDictADDspecial()

    intTochar = {v: k for k, v in smilesDict.items()}

    SMILES = []

    for line in listOneHots:
        smiStr = ""
        for elems in line:
            asInt = int(np.argmax(elems))
            # print(asInt, elems)
            smiStr += intTochar[asInt]
        SMILES.append(smiStr)

    smilesDictDELspecial()
    return SMILES


def SMILEStoSELFIES(listSMILES):
    import selfies
    padded = False
    if "G" in listSMILES[0]:
        padded = True
        listSMILES = [smi.replace("A", "").replace(
            "G", "").split("E")[0] for smi in listSMILES]

    listSELFIES = [selfies.encoder(smile) for smile in listSMILES]

    if padded:
        largestSELFIE = max([selfies.len_selfies(slf) for slf in listSELFIES])
        listSELFIES = [str("[G]"+slf+"[E]")+"[A]" *
                       (largestSELFIE-len(slf)) for slf in listSELFIES]

    return listSELFIES


def SMILEStoDeepSMILES(listSMILES):
    import deepsmiles
    converter = deepsmiles.Converter(rings=True, branches=True)
    padded = False
    if "G" in listSMILES[0]:
        padded = True
        listSMILES = [smi.replace("A", "").replace(
            "G", "").split("E")[0] for smi in listSMILES]

    listDeppSMILES = [converter.encode(smile) for smile in listSMILES]

    if padded:
        from .deepsmiles_notation import deepSMILESnotation
        notation = deepSMILESnotation()
        largestDeepSMI = max([len(deepSmi)
                             for deepSmi in notation.toIntList(listDeppSMILES)])
        listDeppSMILES = [str("G"+deepSmi+"E")+"A"*(largestDeepSMI-len(deepSmi))
                          for deepSmi in listDeppSMILES]

    return listDeppSMILES


def SELFIEStoSMILES(listSELFIES):
    from selfies import decoder

    listSMILES = [decoder(selfie) for selfie in listSELFIES]

    return listSMILES


def SELFIESToHotEncoded(listSELFIES):

    # FROM original work on SELFIES by Mario Krenn et al. (arXiv: 1905.13741)
    selfies_alphabet_pre = list(set(''.join(listSELFIES)[1:-1].split('][')))
    selfies_alphabet = []
    for selfies_element in selfies_alphabet_pre:
        selfies_alphabet.append('['+selfies_element+']')
    ##

    longest_selfies = max(listSELFIES, key=len)
    max_len = len(longest_selfies)-len(longest_selfies.replace('[', ''))

    hotEncoded = []
    for selfie in listSELFIES:
        _, onehot_encoded = selfies_to_hot(selfie, max_len, selfies_alphabet)
        hotEncoded.append(onehot_encoded)

    return hotEncoded


def selfies_to_hot(molecule, largest_smile_len, alphabet):
    """
    Go from a single selfies string to a one-hot encoding. 

    FROM original work on SELFIES by Mario Krenn et al. (arXiv: 1905.13741)
    """
    char_to_int = dict((c, i) for i, c in enumerate(alphabet))
    # integer encode input smile
    len_of_molecule = len(molecule)-len(molecule.replace('[', ''))
    for _ in range(largest_smile_len-len_of_molecule):
        molecule += '[epsilon]'

    selfies_char_list_pre = molecule[1:-1].split('][')
    selfies_char_list = []
    for selfies_element in selfies_char_list_pre:
        selfies_char_list.append('['+selfies_element+']')

    integer_encoded = [char_to_int[char] for char in selfies_char_list]

    # one hot-encode input smile
    onehot_encoded = list()
    for value in integer_encoded:
        letter = [0 for _ in range(len(alphabet))]
        letter[value] = 1
        onehot_encoded.append(letter)

    return integer_encoded, np.array(onehot_encoded)


"""
def getCharToInt(listSMILES):
    asString = "".join(listSMILES)
    uniqueChars = sorted(list(set(asString)))
    charToInt = dict((c, i) for i, c in enumerate(uniqueChars))
    return charToInt

def getIntToChar(listSMILES):
    asString = "".join(listSMILES)
    uniqueChars = sorted(list(set(asString)))
    intTochar = dict((i, c) for i, c in enumerate(uniqueChars))
    return intTochar
"""


def strsToIntList(listStr, charToInt):

    listIntVect = [[] for _ in range(len(listStr))]

    for i, smile in enumerate(listStr):
        j = 0
        while j < len(listStr[i]):

            # add Br / Cl / @@
            if smile[j:j+2] in charToInt:
                listIntVect[i].append(charToInt[smile[j:j+2]])
                j += 1
            # add atom / bond / ring / ...
            elif smile[j] in charToInt:
                listIntVect[i].append(charToInt[smile[j]])

            # Check if SMILE only has supported atoms / chars
            else:
                raise KeyError(str("SMILES contains unsupported char '" + str(smile[j]) + "' at: (" + str(
                    i) + ":" + str(j) + "). Consider using smUtils.SMILESdictCheck() for input pre-processing."))

            j += 1

    return listIntVect


def strsToIntVector(listStr, charToInt):

    listIntVect = strsToIntList(listStr, charToInt)

    maxLen = len(max(listIntVect, key=len))
    listIntVect = [x + [charToInt["A"]] * (maxLen-len(x)) for x in listIntVect]

    X = np.array(listIntVect, dtype=np.float32)

    return X


def intVectorTOstrs(intVector, charToInt):
    smilesDictADDspecial()

    int2char = getIntToChar(charToInt)

    listSMILES = ["" for i in range(len(intVector))]

    for i in range(len(intVector)):
        for j in range(len(intVector[i])):
            listSMILES[i] += int2char[intVector[i][j]]

    smilesDictDELspecial()
    return listSMILES


def prepOfsetTarget(listStr, charToInt, padd="A"):

    for i in range(len(listStr)):
        listStr[i] = listStr[i][1:] + "A"

    return strsToIntVector(listStr, charToInt)


"""
def smilesToHotEncoded(listSMILES, charToInt):
    Chem.MolFromSmiles()
    X = np.zeros((len(listSMILES), len(listSMILES[0]), len(charToInt)), dtype=np.float32)
    for i, smile in enumerate(listSMILES):
        for j, char in enumerate(smile):
            X[i, j, charToInt[char]] = 1
    return X


def oneHotToSmiles(X, intToChar):
    SMILES = ""
    for line in X:
        asInt = np.argmax(line)
        SMILES += intToChar[asInt]
    return SMILES
"""


def tempSample(preds, temperature=0.7):
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds[0, :], 1)
    return np.argmax(probas)


def multiplesOfBatch(batch, ceiling):
    if batch > ceiling:
        return -1
    total = 0
    while batch+total <= ceiling:
        total += batch
    return total


def RNNsimpleDataPrep(fileDir):

    SMILES_encoded = readEncodeFile(fileDir)
    X_encoded = SMILES_encoded[:, :-1, :]
    Y_encoded = SMILES_encoded[:, -1, :]

    return (X_encoded, Y_encoded)


def printTitle(title):
    print("\n")
    print("+##############+")
    print(" " + title)


def inverse_sigmoid(x):
    return 1.0 / (1 + np.e**(0.3*x-5))


def sigmoid(x):
    return 1.0 / (2 + np.e**(-0.35*x+4))


def incremental(x):
    return 0.0005 * x
