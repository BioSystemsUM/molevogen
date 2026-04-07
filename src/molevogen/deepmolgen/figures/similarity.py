import numpy as np
import matplotlib.pyplot as plt

from molevogen.deepmolgen.representations import smUtils


def tanimotoSimilarity(activesFinger, validFile, intra=False, lable="Epoch "):
    """
    Compute the tanimoto similarity between each SMILES in validFile and every fingerprint in
    activesFinger or each SMILES in validFile to each other.
    Return a list of similarities corresponding to the nearest neighbor of each SMILES in validFile.
        activesFinger: list of fingerprints
        validFile: file containing valid generated SMILES, 1 per line
        intra: whether to compare each SMILES in validFile to each other (True),
               or to every fingerprint in activesFinger (False).
    """
    from rdkit import DataStructs

    # Read file
    generatedList = smUtils.readSmilesFile(validFile)
    generFinger = smUtils.SMILEStoFingerprints(generatedList)

    # Compare each generated SMILES to each other
    if intra:
        activesFinger = generFinger

    # compute similarities
    allSimilar = []
    totalPlaces = 10 if len(activesFinger) > 11 else len(activesFinger)
    similarByPlace = {i: [] for i in range(1, totalPlaces)}

    for generMolec in generFinger:
        similarities = []

        for trainMolec in activesFinger:
            if intra and generMolec == trainMolec:
                continue
            similarity = DataStructs.FingerprintSimilarity(
                generMolec, trainMolec)
            similarities.append(similarity)

        allSimilar.extend(similarities)
        similarities.sort(reverse=True)

        for val in similarByPlace.keys():
            similarByPlace[val].append(similarities[val-1])

    return similarByPlace.get(1, [])


def plotDistributions(listTuples, distances=False, lable="Epoch"):

    bins = [x/1000 for x in range(25, 1000, 50)]
    bins.insert(0, 0.00)
    bins.append(1.00)

    if distances:
        bins = 20

    # listTuples = [x for i,x in enumerate(listTuples) if i%2==0]
    nameEpochs = [str(lable + str(i[0])) for i in listTuples]

    histograms = []
    models = []
    for tupl in listTuples:
        model, distrib = tupl
        hist, edges = np.histogram(distrib, bins=bins)
        histograms.append(hist)
        models.append(model)

    data = np.transpose(np.array(histograms))
    epochs = len(listTuples)
    x = np.arange(len(data))
    width = 0.1
    colors = {0: "#002e4d", 1: "#004d80", 2: "#006bb3", 3: "#008ae6", 4: "#1aa3ff",
              5: "#4db8ff", 6: "#80ccff", 7: "#b3e0ff", 8: "#809fff", 9: "#b3c6ff"}

    fig, axe = plt.subplots(figsize=(13,   6))
    fig.subplots_adjust(top=0.995, bottom=0.07, left=0.045,
                        right=0.99, hspace=0.0, wspace=0.0)
    for i in range(0, epochs):

        expand = width * i
        axe.bar(x + expand, data[:, i], width, color=colors.get(i,
                "#ff3300"), label=nameEpochs[i], edgecolor='black')

    axe.legend()
    axe.set_xticks(x + width + width/2 + width)
    axe.set_xlabel("Tanimoto Similarity")
    axe.set_ylabel("Frequency")
    if not distances and isinstance(bins, list):
        axe.set_xticklabels([str(round(b, 3)) for b in bins[1:]])

    return plt


def plotSimilarities(generFinedPath: tuple, path_fining: str, transferLearn: list, intra=False):

    if not intra:
        activeFinger = smUtils.SMILEStoFingerprints(
            smUtils.unpadSMILES(smUtils.readSmilesFile(path_fining)))
    else:
        activeFinger = None

    similarities = []
    totalEpochs = transferLearn[1]
    if totalEpochs <= 10:
        epochsToShow = list(range(1, totalEpochs+1, 1))
    elif totalEpochs <= 20:
        epochsToShow = list(range(2, totalEpochs+1, 2))[:10]
    else:
        epochsToShow = list(range(1, totalEpochs+1, totalEpochs//10))[:10]
    for epoch in epochsToShow:
        validFile = generFinedPath[-1].split(".")[0] + \
            "_" + str(epoch) + ".smi"

        nearestSimilar = tanimotoSimilarity(
            activeFinger, validFile, intra=intra)
        similarities.append((epoch, nearestSimilar))

    plt = plotDistributions(similarities)
    plt.show()
