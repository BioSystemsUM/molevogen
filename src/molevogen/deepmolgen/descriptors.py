from .representations import smUtils
import numpy as np
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
import random
from typing import Any, cast

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit import rdBase

rdBase.DisableLog("rdApp.error")

_descriptors = cast(Any, Descriptors)


def calcDescriptors(listSMILES, onlyTwo=False, onlyThree=False):
    print("Descriptors...")

    numDescrip = 2 if onlyTwo else 14

    if onlyThree:
        numDescrip = 11

    tempList = listSMILES
    listSMILES = []

    for i, smile in enumerate(tempList):
        a = True
        smils = smile.replace("A", "").replace("E", "").replace("G", "")
        try:
            molec = Chem.MolFromSmiles(smils)
            rdMolDescriptors.CalcExactMolWt(molec)
            _descriptors.MolLogP(molec)
        except Exception:
            print("REMOVED", i, "\t", smile, "\n")
            a = False
        if a:
            listSMILES.append(smils)

    descrip = np.zeros((len(listSMILES), numDescrip))

    for i, smile in enumerate(listSMILES):
        molec = Chem.MolFromSmiles(smile)

        descrip[i, 0] = rdMolDescriptors.CalcExactMolWt(molec)

        descrip[i, 1] = _descriptors.MolLogP(molec)
        if onlyTwo:
            continue

        descrip[i, 2] = _descriptors.RingCount(molec)
        descrip[i, 3] = _descriptors.NumAliphaticCarbocycles(molec)
        descrip[i, 4] = _descriptors.NumAliphaticHeterocycles(molec)
        descrip[i, 5] = _descriptors.NumAromaticRings(molec)

        descrip[i, 6] = rdMolDescriptors.CalcTPSA(molec)
        descrip[i, 7] = _descriptors.NHOHCount(molec)
        descrip[i, 8] = _descriptors.NOCount(molec)
        descrip[i, 9] = _descriptors.NumHAcceptors(molec)
        descrip[i, 10] = _descriptors.NumHDonors(molec)
        if onlyThree:
            continue

        descrip[i, 11] = Descriptors.NumValenceElectrons(molec)
        descrip[i, 12] = _descriptors.NumRotatableBonds(molec)
        descrip[i, 13] = Descriptors.NumRadicalElectrons(molec)

    descrip = pd.DataFrame(descrip)

    # print("\n\n", descrip.head(), "\n\n")
    return descrip


def calcPCA(dataArray, ThreeDim=False):
    """Perform pca"""
    print("PCA...")
    pca = PCA()

    # principalComponents = pca.fit_transform(dataArray)

    pca.fit(dataArray)

    return pca

    """
    xvector = pca.components_[0]
    yvector = pca.components_[1]
    """
    """
    xs = principalComponents[:,0]
    ys = principalComponents[:,1]

    if ThreeDim and len(np.shape(principalComponents)[1]) > 3:
        return xs, ys, principalComponents[:,2]
    else:
        return xs, ys
    """


def plotPCADescriptors(filesList, colors="", labels=None):
    """
    Plot data over the two first components of its PCA.
    """
    markers = ["o", "o", "o", "o", "o"]
    if colors == "":
        colors = ["c", "gold", "coral", "yellow", "red"]
    if labels is None:
        labels = [f"Dataset {i + 1}" for i in range(len(filesList))]

    allSMILES = []
    parts = {}

    for i, SMILESfile in enumerate(filesList):
        print("")
        listSMILES = smUtils.unpadSMILES(smUtils.readSmilesFile(SMILESfile))

        if len(listSMILES) > 500:
            listSMILES = random.sample(listSMILES, 500)

        descr = calcDescriptors(listSMILES)

        if len(descr[0]) == 0:
            print("Not enough valid SMILES, exiting...")
            return

        parts[i] = descr
        allSMILES.extend(listSMILES)

    print("PCA...")
    pca = PCA()
    pca.fit(calcDescriptors(allSMILES))

    print("Ploting...")
    fig, axes = plt.subplots(figsize=(7, 5), dpi=100)
    fig.subplots_adjust(top=0.98, bottom=0.09, left=0.1, right=0.98, hspace=0.0, wspace=0.0)

    for i in parts.keys():
        dataArray = parts[i]
        principalComponents = pca.transform(dataArray)
        xs = principalComponents[:, 0]
        ys = principalComponents[:, 1]

        axes.scatter(
            xs,
            ys,
            color=colors[i],
            marker=markers[i],
            edgecolors="dimgrey",
            linewidths=0.5,
            label=labels[i],
            alpha=0.7,
        )

    axes.set_xlim((-200, 200))
    axes.set_ylim((-100, 100))
    axes.set_xlabel("PC1")
    axes.set_ylabel("PC2")
    axes.legend()

    plt.show()


def boxPlotMwLogP(file1, file2, labels=None):
    """Perform a violin plot comparing the molecular weight and logP of the SMILES in file1 and file2"""
    if labels is None:
        labels = ["Train", "Generated"]
    mWs = []
    lPs = []

    for SMILESfile in [file1, file2]:
        print("")
        listSMILES = smUtils.readSmilesFile(SMILESfile)
        if len(listSMILES) > 5000:
            listSMILES = random.sample(listSMILES, 5000)

        descrip = calcDescriptors(listSMILES, onlyTwo=True)

        molWeight = descrip[0]
        logP = descrip[1]

        mWs.append(molWeight)
        lPs.append(logP)

    print("Ploting...")

    fig, axes = plt.subplots(nrows=1, ncols=2)

    axes[0].set_title("Exact molecular weight")
    plot1 = axes[0].violinplot(mWs, showmeans=False, showmedians=True)

    axes[1].set_title("Water octanol partition")
    plot2 = axes[1].violinplot(lPs, showmeans=False, showmedians=True)

    # fill with colors
    colors = ["lightblue", "lightgreen"]
    for bplot in (plot1, plot2):
        for patch, color in zip(bplot["bodies"], colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("black")

    plt.setp(axes, xticks=[1, 2], xticklabels=labels)

    plt.show()


def boxPlotMwRing(file1, file2, labels=None):

    if labels is None:
        labels = ["Train", "Generated"]

    mWs = []
    ring = []
    aliphCc = []
    aliphHc = []
    aromRing = []

    tpsa = []
    NHOH = []
    NO = []
    hAccept = []
    hDonors = []

    for SMILESfile in [file1, file2]:
        print("")
        listSMILES = smUtils.unpadSMILES(smUtils.readSmilesFile(SMILESfile))
        if len(listSMILES) > 10000:
            listSMILES = random.sample(listSMILES, 10000)

        descrip = calcDescriptors(listSMILES, onlyThree=True)

        mWs.append(descrip[0])

        ring.append(descrip[2])
        aliphCc.append(descrip[3])
        aliphHc.append(descrip[4])
        aromRing.append(descrip[5])
        tpsa.append(descrip[6])
        NHOH.append(descrip[7])
        NO.append(descrip[8])
        hAccept.append(descrip[9])
        hDonors.append(descrip[10])

    print("Ploting...")

    if (len(mWs[0]) < 1) or (len(mWs[1]) < 1):
        print("Not enough valid SMILES, exiting...")
        return

    values = [mWs, ring, aliphCc, aliphHc, aromRing, tpsa, NHOH, NO, hAccept, hDonors]

    fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(15, 7), dpi=150)

    titles = [
        "Exact molecular weight",
        "Number of rings",
        "Aliph Carbon Cycle",
        "Aliph Hetero Cycle",
        "Aromatic Rings",
        "Total polar surf",
        "NHOHCount",
        "NOCount",
        "NumHAcceptors",
        "NumHDonors",
    ]

    hist_colors = ["#4C72B0", "#DD8452"]  # distinguishable blue/orange
    plots = []
    i = 0
    for row in axes:
        for ax in row:
            ax.set_title(titles[i])
            if i == 0 or i == 5:  # violin plots
                plots.append(ax.violinplot(values[i], showmeans=False, showmedians=True))
                ax.set_xticks([1, 2])
                ax.set_xticklabels(labels)
            else:
                plots.append(
                    ax.hist(values[i], density=True, color=hist_colors, label=labels, alpha=0.8)
                )
            i += 1

    # fill violin bodies with colors
    violin_colors = ["lightblue", "lightgreen"]
    for bplot in plots:
        if type(bplot) is type((1, 2)):
            continue
        for patch, color in zip(bplot["bodies"], violin_colors):
            patch.set_facecolor(color)
            patch.set_edgecolor("black")

    # Add a shared legend (use one of the histogram axes)
    handles = []
    leg_labels = []
    for row in axes:
        for ax in row:
            handles, leg_labels = ax.get_legend_handles_labels()
            if handles:
                fig.legend(handles, leg_labels, loc="upper right", framealpha=0.9, fontsize=10)
                break
        if handles:
            break

    plt.show()


if __name__ == "__main__" and False:
    dataFolder = "./data/"

    knownSweet = dataFolder + "sweeteners_padded.smi"
    drd2Active = dataFolder + "drd2_test_SMILES_lenTR_padded.smi"

    plotPCADescriptors([knownSweet, drd2Active])

    boxPlotMwLogP(knownSweet, drd2Active)

    boxPlotMwRing(knownSweet, drd2Active)
