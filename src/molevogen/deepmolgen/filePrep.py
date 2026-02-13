from .representations import smUtils
from rdkit import rdBase
from rdkit import Chem
import numpy as np
import matplotlib.pyplot as plt
plt.rcdefaults()


rdBase.DisableLog('rdApp.error')


"""Set of functions to prep a .smi file to a more suitable structure for use in deep learning."""


def removeBadSmiles(listaSMILES, outFile="", key=lambda x: x):
    """ Takes as input a list of SMILES, provided throught "listaSMILES". And a optional outFile to output, whose contents are overriten.
        Returns all valid and unique canonical SMILES provided as input.
        If a iterable other than a list with a SMILES as each element, a custom key should be provided to access the SMILES.
        Parameters:
            listaSMILES -> A SMILES list, one SMILES per row. Or a iterable, together with custom key.    
            outFile -> File directory to which the SMILES are written.
            key -> Specifies a function of one argument that is used to extract a SMILES from each list element
    """
    smUtils.printTitle("Analazing file")

    if len(listaSMILES) == 0:
        return listaSMILES

    tamOrig = len(listaSMILES)
    listaSMILES = set(listaSMILES)
    print("Removed", str(tamOrig-len(listaSMILES)), "duplicated SMILES")

    tamNoDupl = len(listaSMILES)
    badSMILES = []

    canonSMILES = []

    for line in listaSMILES:
        mol = Chem.MolFromSmiles(key(line))
        if mol is None:
            badSMILES.append(line)
        else:
            canonSMILES.append(Chem.MolToSmiles(mol, isomericSmiles=False))

    listaSMILES = list(set(canonSMILES))
    print("Removed", len(badSMILES), "bad SMILES")
    print("Removed", str(len(canonSMILES)-len(listaSMILES)),
          "SMILES which were alternative representations of other SMILES")

    origLen = len(listaSMILES)
    listaSMILESfinal = smUtils.SMILESdictCheck(listaSMILES)

    print("Removed", str(origLen-len(listaSMILESfinal)),
          "SMILES with unsupported chars")

    if outFile != "":
        smUtils.writeSmilesFile(outFile, listaSMILESfinal, key)
        print("Saved", len(listaSMILESfinal), "to file")

    return listaSMILESfinal


def lengthDispersion(inFile, listaSMILES=[], toIntFunc=None):
    """´Takes as input either a file directory "inFile", from which a SMILES list is read, 
        or the list of SMILES, if provided throught "listaSMILES". The last overrides the first
        Produces a graph depicting the frequency of each SMILES length. 
                X axis is SMILE length
                Y axis is frequency
        Parameters:
            inFile -> File directory from which a SMILES list is read.
            listaSMILES -> A SMILES list which overrides inFile.                
    """

    smUtils.printTitle("Sizes distribution")

    if len(listaSMILES) == 0:
        listaSMILES = smUtils.readSmilesFile(inFile)

    if toIntFunc is None:
        intVects = smUtils.strsToIntList(listaSMILES, smUtils.getCharToInt(
            lang="SMILES", special=True, isomeric=True))
    else:
        intVects = toIntFunc(listaSMILES)

    vectLens = [len(vect) for vect in intVects]

    sizes = {}
    sizesAll = []
    for smiles, length in zip(listaSMILES, vectLens):
        tempList = [""]
        curr = sizes.get(length, (0, tempList))

        tempList = curr[1]
        tempList.append(smiles)
        sizes[length] = (curr[0] + 1, tempList)
        sizesAll.append(length)

    triplos = []
    for tam in sizes:
        triplos.append((tam, sizes[tam][0]))

    triplos.sort(key=lambda x: x[0])
    lengths = []
    frequency = []
    for tuplo in triplos:
        lengths.append(tuplo[0])
        frequency.append(tuplo[1])

    mean = int(np.round(np.mean(sizesAll)))
    std = int(np.round(np.std(sizesAll)))
    maxi = int(np.max(sizesAll))
    mini = int(np.min(sizesAll))

    oneSDSMILES = sum([freq[0] for tam, freq in sizes.items()
                      if tam >= mean-std and tam <= mean+std])
    oneSDpercent = np.round(oneSDSMILES/len(listaSMILES) * 100, 2)

    twoSDSMILES = sum([freq[0] for tam, freq in sizes.items()
                      if tam >= mean-std*2 and tam <= mean+std*2])
    twoSDpercent = np.round(twoSDSMILES/len(listaSMILES) * 100, 2)

    threeSDSMILES = sum([freq[0] for tam, freq in sizes.items()
                        if tam >= mean-std*3 and tam <= mean+std*3])
    threeSDpercent = np.round(threeSDSMILES/len(listaSMILES) * 100, 2)

    print("\n Mean:", mean, " std:", std, " Min:", mini, " Max:", maxi)

    print("  Lengths inside (mean +/- std)   are: [", mean-std if mean-std >
          mini else mini, ";", mean+std if mean+std < maxi else maxi, end=" ]")
    print(" which corresponds to:", oneSDSMILES,
          "SMILES or", oneSDpercent, "% of total")
    print("  Lengths inside (mean +/- 2*std) are: [", mean-std*2 if mean-std*2 >
          mini else mini, ";", mean+std*2 if mean+std*2 < maxi else maxi, end=" ]")
    print(" which corresponds to:", twoSDSMILES,
          "SMILES or", twoSDpercent, "% of total")
    print("  Lengths inside (mean +/- 3*std) are: [", mean-std*3 if mean-std*3 >
          mini else mini, ";", mean+std*3 if mean+std*3 < maxi else maxi, end=" ]")
    print(" which corresponds to:", threeSDSMILES,
          "SMILES or", threeSDpercent, "% of total")
    print("  Everything\t\t\t       [", mini, ";", maxi,
          "] which corresponds to:", len(listaSMILES), "SMILES")

    plt.bar(lengths, frequency, align='center', alpha=0.5)
    plt.xlim([0, 100])
    # plt.show(block=False)

    return mean, std, mini, maxi


def padSMILES(inFile="", outFile="", quantity=0, batch=1, minimum=20, maximum=60, listaSMILES=[]):
    """ Takes as input either a file directory "inFile", from which a SMILES list is read,
         or the list of SMILES, if provided throught "listaSMILES". The last overrides the first.
         Each SMILES is then prefixed with "G", appended with "E" and padded with "A"'s to the length provided throught "maximum".
         These SMILES are then written to a file provided in "outFile", overwriting its contents.
         Parameters:
                inFile -> File directory from which a SMILES list is read.
                outFile -> File directory to which the final SMILES list is written. Its contents will be overwriten.
                quantity -> Maximum number of SMILES to be written to outFile. If 0 writes every SMILES.
                batch -> Overrides quantity, limiting the total number to the closest multiple of batch of quantity.
                minimum ->  Minimum legth of SMILES to be written to outFile. Defaults to 20.
                maximum -> Maximum legth of SMILES to be written to outFile. Defaults to 60.
                listaSMILES -> A SMILES list which overrides inFile.
    """

    if len(listaSMILES) == 0:
        if len(inFile) < 1:
            return None
        listaSMILES = smUtils.readSmilesFile(inFile)

    intVects = smUtils.strsToIntList(listaSMILES, smUtils.getCharToInt(
        lang="SMILES", special=True, isomeric=True))
    vectLens = [len(vect) for vect in intVects]

    if minimum >= maximum:
        everything = True
        maximum = max(vectLens)
    else:
        everything = False

    if quantity == 0:
        limiter = False
    else:
        limiter = True

    newSMILES = []

    for smiles, length in zip(listaSMILES, vectLens):
        if (length >= minimum and length <= maximum) or everything:

            smiles = "G" + smiles + "E" + "A" * int(maximum-length)

            newSMILES.append(smiles)

        if len(newSMILES) > quantity and limiter:
            break
    del listaSMILES

    batchMax = smUtils.multiplesOfBatch(batch, len(newSMILES))
    newSMILES = newSMILES[:batchMax]

    if len(outFile) > 1:
        smUtils.writeSmilesFile(outFile, newSMILES)

    return newSMILES


def treatSMILESFile(inFile, outFile, quantity=0, batch=1, minimum=0, maximum=0):
    """ Takes as input a file directory "inFile", from which a SMILES list is read, treated for 
        duplicates and errors, prefixed with "G", appended with "E" and  padded with "A"'s.
        These SMILES are then written to a file provided in "outFile", overwriting its contents.
         Parameters:
                inFile -> File directory from which a SMILES list is read.
                outFile -> File directory to which the final SMILES list is written. Its contents will be overwriten.
                quantity -> Maximum number of SMILES to be written to outFile. If 0 writes every SMILES.
                batch -> Overrides quantity, limiting the total number to the closest multiple of batch to quantity.
                minimum ->  Minimum length of SMILES to be written to outFile.
                maximum -> Maximum length of SMILES to be written to outFile.
    """

    # Read SMILES file
    listaSMILES = smUtils.readSmilesFile(inFile)

    # Check, and remove, duplicates and bad SMILES
    listaSMILES = removeBadSmiles(listaSMILES)

    # Show lenghts distribution
    mean, std, minLen, maxLen = lengthDispersion(inFile, listaSMILES)

    # If no desired shape provided in min / max
    if maximum == 0:
        print("\nUse lengths inside:")
        print("  (mean +/- std)   -> 1")
        print("  (mean +/- 2*std) -> 2")
        print("  (mean +/- 3*std) -> 3")
        print(" or use everything -> 0")

        times = int(input("» "))

        minimum = mean-std*times
        maximum = mean+std*times

        if times == 0:
            minimum = minLen
            maximum = maxLen

    # Padd smiles
    padSMILES(inFile, outFile, quantity=quantity, batch=batch,
              minimum=int(minimum), maximum=int(maximum), listaSMILES=listaSMILES)


def treatExcapeFile(inFile, outFile):

    smiles, activity = smUtils.readExcapeFile(inFile)

    duplas = list(zip(smiles, activity))

    duplas = removeBadSmiles(duplas, key=lambda x: x[0])

    smUtils.writeSMILES_ActivityFile(outFile, duplas)

    print("Saved valid SMILES to file: ", outFile.split("\\")[-1])


def divideFile(inFile, outFolder, outName, partSize):
    """ Divides a file into smaller files, each with "partSize" number of lines.
        Parameters:
                inFile -> File directory from which a SMILES list is read.
                outFolder -> Folder directory to which the new files will be written.
                outName -> String to prefix the new files names.
                partSize -> Number of lines in each new file.
    """

    outFile = open(outFolder + outName + "_0_" + str(partSize) + ".csv", "w")
    counter = 0
    nFiles = 0

    with open(inFile, "r") as f:
        for line in f:

            if counter == partSize:
                counter = 0
                nFiles += 1
                outFile.close()
                outFile = open(outFolder + outName + "_" + str(partSize *
                               nFiles) + "_" + str(partSize*(nFiles+1)) + ".csv", "w")
            outFile.write(line)
            counter += 1
    outFile.close()
    print(nFiles, "created")


if __name__ == "__main__":

    # Examples of usage
    # directory = "./data/"

    inFile = "./data/newsweeteners.smi"
    outFile = "./data/newsweeteners_padded.smi"
    quantity = 0
    minimum = 0
    maximum = 1000

    # Get data
    # import moses

    # Prep data
    treatSMILESFile(inFile, outFile,  maximum=maximum)

    ## By step ##
    # Read SMILES file
    listaSMILES = smUtils.readSmilesFile(inFile)

    # Check, and remove, duplicates and bad SMILES
    listaSMILES = removeBadSmiles(listaSMILES)

    # Show lenghts distribution
    mean, std, minLen, maxLen = lengthDispersion(inFile, listaSMILES)

    # Divide a file, into parts with 1000 lines each
    # divideFile(dest, directory, "test_train_lenTr_part", 1000)
