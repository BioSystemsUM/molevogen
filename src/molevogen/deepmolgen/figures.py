import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from io import BytesIO

from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D

from .representations import smUtils


# def plotDistributions(listTuples, distances=False):

#     bins = [x/1000 for x in range(25, 1000, 50)]
#     bins.insert(0, 0.00)
#     bins.append(1.00)

#     if distances: bins = 20

#     listTuples = [x for i,x in enumerate(listTuples) if i%2==0]
#     nameEpochs = [str( "Epoch " + str(i*2)) for i in range(len(listTuples))]

#     histograms = []
#     models = []
#     for tupl in listTuples:
#         model, distrib = tupl
#         hist, edges = np.histogram(distrib, bins=bins)
#         histograms.append(hist)
#         models.append(model)

#     data = np.transpose(np.array(histograms))
#     epochs = len(listTuples)
#     x = np.arange(len(data))
#     width = 0.1
#     colors = {0:"#002e4d", 1:"#004d80", 2:"#006bb3", 3:"#008ae6", 4:"#1aa3ff", 5:"#4db8ff", 6:"#80ccff", 7:"#b3e0ff", 8:"#809fff", 9:"#b3c6ff"}
#     colors = {0:"#001a33", 1:"#003366", 2:"#004080", 3:"#004d99", 4:"#0066cc", 5:"#0080ff", 6:"#3399ff", 7:"#4da6ff", 8:"#66b3ff", 9:"#99ccff", 10:"#cce6ff"}
#     colors = {0:"#003366", 1:"#004d99", 2:"#0080ff", 3:"#4da6ff", 4:"#66b3ff", 5:"#99ccff", 6:"#cce6ff"}

#     print("Len listTuples", len(listTuples))
#     print("Len nameEpochs", len(nameEpochs))

#     fig, axe = plt.subplots(figsize=(13,   6), dpi=150)
#     fig.subplots_adjust(top=0.995, bottom=0.07, left=0.045, right=0.99, hspace=0.0, wspace=0.0)
#     for i in range(0, epochs):

#         print("\t i: ", i)

#         expand = width * i
#         axe.bar(x + expand, data[:,i], width, color=colors.get(i, "#ff3300"), label=nameEpochs[i], edgecolor='black')

#     axe.legend()
#     axe.set_xticks(x + width + width/2 + width)
#     axe.set_xlabel("Tanimoto Similarity")
#     axe.set_ylabel("Frequency")
#     if not distances: axe.set_xticklabels(bins[1:])

#     plt.show()


def plotTraining(dicTrain, dicEvals=None, epoch=None):
    if dicEvals is None:
        dicEvals = {}

    # Validate dicTrain structure
    if not isinstance(dicTrain, dict):
        print(f"Warning: dicTrain is not a dict, got {type(dicTrain)}")
        return

    if "training_loss" not in dicTrain or "validation_loss" not in dicTrain:
        print(
            f"Warning: dicTrain missing expected keys. Has: {list(dicTrain.keys())}")
        return

    sns.set_theme(style="whitegrid")
    sns.set_context("paper", font_scale=1.5)

    nrows = 2
    if len(dicEvals) >= 20:
        if "reconstruction_eval" in dicEvals[10]:
            nrows += 1
        if "sampling_eval" in dicEvals[10]:
            nrows += 1

    fig, axe = plt.subplots(nrows=nrows, ncols=1,
                            figsize=(16, 5 * nrows), dpi=150)
    colors = sns.color_palette("deep", n_colors=10)

    for i, title in enumerate(["training_loss", "validation_loss"]):
        for j, loss in enumerate(dicTrain[title].keys()):
            axe[i].plot(dicTrain[title][loss], linestyle='-', zorder=3,
                        lw=3, label=loss, color=colors[j % len(colors)], alpha=0.9)

        if epoch is not None:
            axe[i].axvline(x=epoch-1, alpha=0.3, linewidth=2,
                           label="Chosen Epoch", color='red', linestyle='--')

        axe[i].set_title(
            f"{title.split('_')[0].capitalize()} Losses Over Epochs",
            fontsize=22, fontweight='bold', pad=15)
        axe[i].set_xticks([0] + list(range(9, len(dicEvals.keys()), 10)))

        axe[i].set_xticklabels(["1"] + [str(x)
                               for x in dicEvals.keys() if (x % 10) == 0],
                               fontsize=16)
        axe[i].tick_params(axis='y', labelsize=16)

        axe[i].set_xlabel("Epochs", fontsize=18, fontweight='bold')
        axe[i].set_ylabel("Loss", fontsize=18, fontweight='bold')

        axe[i].legend(fontsize=16, framealpha=0.9, edgecolor='black')
        axe[i].grid(True, linestyle='-', alpha=0.3, linewidth=0.8)
        axe[i].spines['top'].set_visible(False)
        axe[i].spines['right'].set_visible(False)

    if len(dicEvals) >= 20:
        if "reconstruction_eval" in dicEvals[10]:
            axe[2].set_title("Reconstruction Quality",
                             fontsize=22, fontweight='bold', pad=15)
            resconstruction = np.array(
                [dicEvals[x]['reconstruction_eval'] for x in dicEvals.keys() if (x % 10) == 0])
            axe[2].plot(resconstruction[:, 1], linestyle='-',
                        zorder=3, lw=3, label='Valid Reconstructed',
                        color=colors[2], marker='o', markersize=6, alpha=0.9)
            axe[2].plot(resconstruction[:, 0], linestyle='--',
                        zorder=3, lw=3, label='Token Accuracy',
                        color=colors[1], marker='s', markersize=6, alpha=0.9)
            axe[2].set_xticks(range(len(dicEvals.keys())//10))
            axe[2].set_xticklabels([str(x)
                                   for x in dicEvals.keys() if (x % 10) == 0],
                                   fontsize=16)
            axe[2].tick_params(axis='y', labelsize=16)

            axe[2].set_xlabel("Epochs", fontsize=18, fontweight='bold')
            axe[2].set_ylabel("Percentage (%)", fontsize=18, fontweight='bold')
            axe[2].set_ylim(0, 105)  # Slightly above 100 for better visibility

            axe[2].legend(fontsize=16, framealpha=0.9, edgecolor='black')
            axe[2].grid(True, linestyle='-', alpha=0.3, linewidth=0.8)
            axe[2].spines['top'].set_visible(False)
            axe[2].spines['right'].set_visible(False)

        if "sampling_eval" in dicEvals[10]:
            axe[-1].set_title("Generation Quality - Validity & Diversity",
                              fontsize=22, fontweight='bold', pad=15)

            # Extract all three metrics: valid, duplicates, copies
            generation_data = []
            for x in dicEvals.keys():
                if (x % 10) == 0:
                    eval_dict = dicEvals[x]['sampling_eval']
                    generation_data.append([
                        float(eval_dict['valid']),
                        float(eval_dict['duplicates']),
                        float(eval_dict['copies'])
                    ])
            generation = np.array(generation_data)

            # Plot all three metrics
            axe[-1].plot(generation[:, 0], '-', zorder=3, lw=3,
                         label='Valid Molecules', color=colors[2],
                         marker='o', markersize=6, alpha=0.9)
            axe[-1].plot(generation[:, 1], '--', zorder=3,
                         lw=3, label='Duplicates (internal)', color=colors[3],
                         marker='s', markersize=6, alpha=0.9)
            axe[-1].plot(generation[:, 2], '-.', zorder=3,
                         lw=3, label='Copies (from training)', color=colors[4],
                         marker='^', markersize=6, alpha=0.9)

            axe[-1].set_xticks(range(len(dicEvals.keys())//10))
            axe[-1].set_xticklabels([str(x)
                                    for x in dicEvals.keys() if (x % 10) == 0],
                                    fontsize=16)
            axe[-1].tick_params(axis='y', labelsize=16)
            # Slightly above 100 for better visibility
            axe[-1].set_ylim(0, 105)
            axe[-1].set_xlabel("Epochs", fontsize=18, fontweight='bold')
            axe[-1].set_ylabel("Percentage (%)",
                               fontsize=18, fontweight='bold')
            axe[-1].legend(fontsize=15, framealpha=0.9,
                           edgecolor='black', loc='best')
            axe[-1].grid(True, linestyle='-', alpha=0.3, linewidth=0.8)
            axe[-1].spines['top'].set_visible(False)
            axe[-1].spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()


def plotTraining_comparison(dicTrain1, dicEvals1=None, dicTrain2=None, dicEvals2=None, epoch=None):
    if dicEvals1 is None:
        dicEvals1 = {}
    if dicEvals2 is None:
        dicEvals2 = {}

    sns.set_theme(style="whitegrid")
    nrows = 2
    if len(dicEvals1) >= 20:
        if "reconstruction_eval" in dicEvals1[10]:
            nrows += 1
        if "sampling_eval" in dicEvals1[10]:
            nrows += 1

    fig, axe = plt.subplots(nrows=nrows, ncols=1, figsize=(20, 15))
    colors1 = sns.color_palette("colorblind")
    colors2 = sns.color_palette("dark")

    # Plot training and validation losses for both models
    for i, title in enumerate(["training_loss", "validation_loss"]):
        # Canon
        for j, loss in enumerate(dicTrain1[title].keys()):
            if loss == "total":
                axe[i].plot(dicTrain1[title][loss], linestyle='-', zorder=3,
                            lw=3, label=f"Canon: {loss}", color=colors1[j % len(colors1)])

                if title == "validation_loss":
                    best_epoch_canon = np.argmin(dicTrain1[title][loss])
                    loss_best_epoch = dicTrain1[title][loss][best_epoch_canon]
                    axe[i].axvline(x=best_epoch_canon+1, linewidth=10, label="Best loss canon: {:.4f}".format(
                        loss_best_epoch), color=colors1[j % len(colors1)])

        title_flag = None
        # Standard
        if dicTrain2:
            for j, loss in enumerate(dicTrain2[title].keys()):
                if loss == "total":
                    axe[i].plot(dicTrain2[title][loss], linestyle='--', zorder=3, lw=3,
                                label=f"Standard: {loss}", color=colors2[j % len(colors2)])

                    if title == "validation_loss":
                        title_flag = "validation_loss"
                        best_epoch_standard = np.argmin(dicTrain2[title][loss])
                        loss_best_epoch = dicTrain2[title][loss][best_epoch_standard]
                        axe[i].axvline(x=best_epoch_standard+1, linewidth=10, label="Best loss standard: {:.4f}".format(
                            loss_best_epoch), color=colors2[j % len(colors2)])

        if epoch is not None:
            axe[i].axvline(x=epoch-1, alpha=0.5,
                           linewidth=10, label="Chosen Epoch")

        axe[i].set_title(
            f"{title.split('_')[0].capitalize()} Losses Over Epochs", fontsize=20)
        axe[i].set_xticks([0] + list(range(9, len(dicEvals1.keys()), 10)))
        axe[i].set_xticklabels(
            ["1"] + [str(x) for x in dicEvals1.keys() if (x % 10) == 0], fontsize=18)

        if title_flag == "validation_loss":
            # Set the xticks for the plot
            xticks = [0] + list(range(9, len(dicEvals1.keys()), 10)) + [
                best_epoch_canon + 1, best_epoch_standard + 1]  # Add 1 to match 1-indexing
            axe[i].set_xticks(xticks)

            # Set xticklabels with the best epochs highlighted
            xticklabels = ["1"] + [str(x) for x in dicEvals1.keys() if (x % 10) == 0] + [
                f"{best_epoch_canon + 1}", f"{best_epoch_standard + 1}"]  # Add 1 here too
            axe[i].set_xticklabels(xticklabels, fontsize=18)

            for label in axe[i].get_xticklabels():
                if label.get_text() == str(best_epoch_canon + 1) or label.get_text() == str(best_epoch_standard + 1):
                    label.set_fontweight('bold')
                    # You can change the color if you'd like
                    label.set_color('red')

                    # Add a background color to the label
                    label.set_bbox(
                        dict(facecolor='yellow', edgecolor='none', boxstyle='round,pad=0.3'))

        axe[i].tick_params(axis='y', labelsize=18)
        axe[i].set_xlabel("Epochs", fontsize=18)
        axe[i].set_ylabel("Loss", fontsize=18)
        axe[i].legend(fontsize=18)
        axe[i].grid(True, linestyle='--', alpha=0.6)

    # Plot reconstruction and sampling evaluations
    if len(dicEvals1) >= 20:
        if "reconstruction_eval" in dicEvals1[10]:
            axe[2].set_title("Reconstruction", fontsize=20)
            # Canon
            resconstruction1 = np.array(
                [dicEvals1[x]['reconstruction_eval'] for x in dicEvals1.keys() if (x % 10) == 0])
            axe[2].plot(resconstruction1[:, 1], linestyle='-',
                        zorder=3, lw=3, label='Canon: valid')
            axe[2].plot(resconstruction1[:, 0], linestyle='-',
                        zorder=3, lw=3, label='Canon: recon')

            # Standard
            if dicEvals2:
                resconstruction2 = np.array(
                    [dicEvals2[x]['reconstruction_eval'] for x in dicEvals2.keys() if (x % 10) == 0])
                axe[2].plot(resconstruction2[:, 1], linestyle='--', zorder=3,
                            lw=3, label='Standard: valid', color=colors2[0])
                axe[2].plot(resconstruction2[:, 0], linestyle='--', zorder=3,
                            lw=3, label='Standard: recon', color=colors2[1])

            axe[2].set_xticks(range(len(dicEvals1.keys()) // 10))
            axe[2].set_xticklabels(
                [str(x) for x in dicEvals1.keys() if (x % 10) == 0], fontsize=18)
            axe[2].tick_params(axis='y', labelsize=18)
            axe[2].set_xlabel("Epochs", fontsize=18)
            axe[2].set_ylabel("%", fontsize=18)
            axe[2].set_ylim(0, 100)
            axe[2].legend(fontsize=18)
            axe[2].grid(True, linestyle='--', alpha=0.6)

        if "sampling_eval" in dicEvals1[10]:
            axe[-1].set_title("Generation", fontsize=20)
            # Canon
            generation1 = np.array([list(dicEvals1[x]['sampling_eval'].values(
            )) for x in dicEvals1.keys() if (x % 10) == 0], dtype=float)
            axe[-1].plot(generation1[:, 0], '-', zorder=3,
                         lw=3, label='Canon: valid')
            axe[-1].plot(generation1[:, 1], '-', zorder=3,
                         lw=3, label='Canon: duplicates')

            # Standard
            if dicEvals2:
                generation2 = np.array([list(dicEvals2[x]['sampling_eval'].values(
                )) for x in dicEvals2.keys() if (x % 10) == 0], dtype=float)
                axe[-1].plot(generation2[:, 0], '--', zorder=3,
                             lw=3, label='Standard: valid', color=colors2[0])
                axe[-1].plot(generation2[:, 1], '--', zorder=3, lw=3,
                             label='Standard: duplicates', color=colors2[1])

            axe[-1].set_xticks(range(len(dicEvals1.keys()) // 10))
            axe[-1].set_xticklabels([str(x)
                                    for x in dicEvals1.keys() if (x % 10) == 0])
            axe[-1].tick_params(axis='y', labelsize=18)
            axe[-1].set_ylim(0, 100)
            axe[-1].set_ylabel("%", fontsize=18)
            axe[-1].legend(fontsize=18)
            axe[-1].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()


def plotSmoothness(dicEvals):

    try:
        if not any('smoothness_eval' in a for dic in dicEvals.values() for a in dic.keys()):
            return
    except AttributeError:
        return

    smoothness = list(
        filter(None.__ne__, [dicEvals[x]["smoothness_eval"] for x in dicEvals.keys()]))

    if len(smoothness) == 0:
        return

    fig, axe = plt.subplots(nrows=1, ncols=2, figsize=(20, 5))

    axe[0].set_title("Reconstructed valid SMILES, increasing distance")
    axe[1].set_title("Generated valid SMILES, increasing distance")

    for i in range(2):
        axe[i].plot(list(smoothness[-1][i].values()), '-', zorder=3, lw=4)
        axe[i].set_xticks(range(len(smoothness[-1][i].keys())))
        axe[i].set_xticklabels(list(smoothness[-1][i].keys()))
        axe[i].grid(visible=True, axis='y', zorder=0, color='lavender')
        axe[i].set_ylabel("%", fontsize=16)
        axe[i].set_xlabel("Distance", fontsize=16)
        axe[i].spines['top'].set_visible(False)
        axe[i].spines['right'].set_visible(False)
        axe[i].spines['bottom'].set_visible(False)
        axe[i].spines['left'].set_visible(False)


def plotFineTune(dicEvals):

    metrics = {k: [] for k in dicEvals[1]['finetuning_eval'].keys()}
    for i in range(1, len(dicEvals)+1):
        for k in dicEvals[i]['finetuning_eval'].keys():
            metrics[k].append(float(dicEvals[i]['finetuning_eval'][k]))

    fig, axe = plt.subplots(nrows=1, ncols=2, figsize=(18, 6))
    for k in dicEvals[1]['finetuning_eval'].keys():
        if k == "valid":
            axe[0].plot(metrics[k], '-', zorder=3, lw=3, label=str(k))
        else:
            axe[1].plot(metrics[k], '-', zorder=3, lw=3, label=str(k))

    if "sweetness_eval" in dicEvals[1].keys():
        values = []
        for i in range(1, len(dicEvals)+1):
            values.append(dicEvals[i]["sweetness_eval"])

        values = np.array(values) * 100
        media = [values[i][values[i] != 0].mean() for i in range(
            values.shape[0])]  # only consider valid mols
        axe[0].plot(media, '-', zorder=3, lw=3, label="sweeteners")
        # desvi = values.std(axis=-1)
        # axe[0].fill_between( np.arange(media.shape[0]), media-desvi, media+desvi, color='b', alpha=.1)
    for i in [0, 1]:
        axe[i].grid(b=True, axis='y', zorder=0, color='lavender')
        axe[i].legend()
        axe[i].set_ylabel("%")
        axe[i].set_xlabel("Epoch")
        axe[i].set_xticks([x for x in range(len(metrics["valid"]))])
        axe[i].set_xticklabels([str(x)
                               for x in range(1, len(metrics["valid"])+1)])
        axe[i].spines['top'].set_visible(False)
        axe[i].spines['right'].set_visible(False)
        axe[i].spines['bottom'].set_visible(False)
        axe[i].spines['left'].set_visible(False)

    plt.show()


def file2mols(path, number=100):
    import random as rnd

    listSMILES = smUtils.readSmilesFile(path)

    listSMILES = rnd.sample(listSMILES, number)

    mols = [Chem.MolFromSmiles(smi) for smi in listSMILES]  # type: ignore
    return mols


def DrawMolsZoomed(mols, molsPerRow=3, subImgSize=(200, 200)):

    nRows = len(mols) // molsPerRow
    if len(mols) % molsPerRow:
        nRows += 1
    fullSize = (molsPerRow * subImgSize[0], nRows * subImgSize[1])
    full_image = Image.new('RGBA', fullSize)
    for ii, mol in enumerate(mols):
        if mol.GetNumConformers() == 0:  # type: ignore
            AllChem.Compute2DCoords(mol)  # type: ignore
        column = ii % molsPerRow
        row = ii // molsPerRow
        offset = (column*subImgSize[0], row * subImgSize[1])
        d2d = rdMolDraw2D.MolDraw2DCairo(
            subImgSize[0], subImgSize[1])  # type: ignore
        d2d.DrawMolecule(mol)  # type: ignore
        d2d.FinishDrawing()  # type: ignore
        sub = Image.open(BytesIO(d2d.GetDrawingText()))  # type: ignore
        full_image.paste(sub, box=offset)
    return full_image


def tanimotoSimilarity(activesFinger, validFile, intra=False):
    """
    Compute the tanimoto similarity between each SMILES in validFile and every fingerprint in activesFinger or each SMILES in validFile to each other.
    Return a list of similarities corresponding to the nearest neighbor of each SMILES in validFile.
        activesFinger: list of fingerprints
        validFile: file containing valid generated SMILES, 1 per line
        intra: whether to compare each SMILES in validFile to each other (True), or to every fingerprint in activesFinger (False).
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

    # Use integer bin count for distances, otherwise use bin edges
    hist_bins = 20 if distances else bins

    # listTuples = [x for i,x in enumerate(listTuples) if i%2==0]
    nameEpochs = [str(lable + str(i[0])) for i in listTuples]

    histograms = []
    models = []
    for tupl in listTuples:
        model, distrib = tupl
        hist, _ = np.histogram(distrib, bins=hist_bins)
        histograms.append(hist)
        models.append(model)

    data = np.transpose(np.array(histograms))
    epochs = len(listTuples)
    x = np.arange(len(data))
    width = 0.1
    colors = {0: "#002e4d", 1: "#004d80", 2: "#006bb3", 3: "#008ae6", 4: "#1aa3ff",
              5: "#4db8ff", 6: "#80ccff", 7: "#b3e0ff", 8: "#809fff", 9: "#b3c6ff"}
    # colors = {0:"#001a33", 1:"#003366", 2:"#004080", 3:"#004d99", 4:"#0066cc", 5:"#0080ff", 6:"#3399ff", 7:"#4da6ff", 8:"#66b3ff", 9:"#99ccff", 10:"#cce6ff"}
    # colors = {0:"#003366", 1:"#004d99", 2:"#0080ff", 3:"#4da6ff", 4:"#66b3ff", 5:"#99ccff", 6:"#cce6ff"}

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
    if not distances:
        axe.set_xticklabels([str(b) for b in bins[1:]])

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
