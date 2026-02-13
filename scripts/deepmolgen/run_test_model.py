from molevogen.deepmolgen.torcha.models import MODELS_REGISTRY
from molevogen.deepmolgen.representations import smUtils
from molevogen.deepmolgen import metrics
from molevogen.deepmolgen import parameters

import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

import random

basePath = Path(__file__).parent.parent.parent


def mosesVAEori():
    # load model #
    encoderPath = str(
        basePath / "results/05-06_10-27-40/mosesVAEori_TORCH_enc_05-06_10-27-40.pt")
    decoderPath = str(
        basePath / "results/05-06_10-27-40/mosesVAEori_TORCH_dec_05-06_10-27-40.pt")

    ModelClass = MODELS_REGISTRY['mosesVAEori']
    mModel = ModelClass(
        batchSize=512, strLength=59, charSetLength=39)

    mModel.createModel(modelDir=[encoderPath, decoderPath])

    mModel.modelEncoder.cuda()
    mModel.modelDecoder.cuda()

    # Reconstruct SMILES
    smilesPath = str(basePath / "data/moses_test_SMILES_padded.smi")
    listaSMILES = smUtils.readSmilesFile(smilesPath)[:4096]

    smilesUNPADPath = str(basePath / "data/moses_test_SMILES_padded.smi")
    listaSMILESunpad = random.sample(smUtils.readSmilesFile(smilesPath), 10240)

    def collate(data):
        data.sort(key=len, reverse=True)
        return data

    X_eval = [torch.from_numpy(smUtils.strsToIntVector(
        [x], smUtils.getCharToInt(special=True))[0]) for x in listaSMILESunpad]
    dataset = TensorDataset(*[x.unsqueeze(0) for x in X_eval])
    aaa = DataLoader(dataset, batch_size=512, shuffle=False,
                     collate_fn=lambda x: collate([item[0] for item in x]))

    # LOSS
    """
    import torch.optim as optim
    import numpy as np

    encoderOptimizer = optim.Adam(
        mModel.modelEncoder.parameters(), lr=3 * 1e-4)
    decoderOptimizer = optim.Adam(
        mModel.modelDecoder.parameters(), lr=3 * 1e-4)

    meanRloss, meanKloss, meanTloss = mModel.epoch_train(
        aaa, encoderOptimizer, decoderOptimizer, epoch=51)
    print("\n\t\tTrain:\tMean loss:", meanTloss, "\tBCE:", meanRloss,
          "KLD:", np.round( meanKloss * smUtils.sigmoid(51), 3), "/", meanKloss)


    losses, metricResults = mModel.epoch_eval(aaa, epoch=51)
    print("\t\tEval: \tMean loss:",
          losses["meanTloss"], "\tBCE:", losses["meanRloss"], "KLD:", losses["meanKloss"])
    """

    # RECONSTRUCT
    """
    rect_SMILES = mModel.reconstructSMILES(aaa)

    rect_res = metrics.reconstruction_eval(listaSMILES, rect_SMILES)
    print(rect_res)
    """

    # PERTURB
    oriSMILES = []
    for batch in aaa:
        oriSMILES.extend(smUtils.intVectorTOstrs(
            [b.tolist() for b in batch], smUtils.getCharToInt(special=True)))

    smUtils.writeSmilesFile("/home/tiago/Desktop/inputs.smi", oriSMILES)

    validFreq = mModel.perturbSMILES(
        aaa, stds=[0.0], outfile="/home/tiago/Desktop/recons_0.smi")
    print(validFreq)

    # GENERATE
    """
    generatedSMILES = mModel.generateSMILES(quantity=2048, outFile="")
    generatedSMILES = [smi.replace("A", "").strip("G").split("E")[
                                   0] for smi in generatedSMILES]
    print(metrics.validityDiversity(generatedSMILES))
    """

    """
    intVect = mModel.sample(8192)

    generatedSMILES = smUtils.intVectorTOstrs(
        intVect, smUtils.getCharToInt(special=True))
    generatedSMILES = [smi.replace("A", "").strip("G").split("E")[
                                   0] for smi in generatedSMILES]
    print(metrics.validityDiversity(generatedSMILES))
    """


def blashkVAE():
    # load model #
    encoderPath = str(
        basePath / "results/05-13_09-06-39/torchBlaschke_TORCH_enc_05-13_09-06-39checkpoint_30.pt")
    decoderPath = str(
        basePath / "results/05-13_09-06-39/torchBlaschke_TORCH_dec_05-13_09-06-39checkpoint_30.pt")

    configs = parameters.getBaseParams()

    ModelClass = MODELS_REGISTRY['torchBlaschke']
    mModel = ModelClass(
        batchSize=512, strLength=59, charSetLength=39, config=configs)

    mModel.createModel(modelDir=[encoderPath, decoderPath])

    mModel.modelEncoder.cuda()
    mModel.modelDecoder.cuda()

    # Load SMILES
    smilesPath = str(basePath / "data/moses_test_SMILES_padded.smi")
    listaSMILES = smUtils.readSmilesFile(smilesPath)[:10240]

    # GENERATE
    """
    generatedSMILES = mModel.generateSMILES(quantity=2048, outFile="")
    generatedSMILES = [smi.replace("A", "").strip("G").split("E")[
                                   0] for smi in generatedSMILES]
    print(metrics.validityDiversity(generatedSMILES))
    """

    results = metrics.sampling_eval(0, mModel)
    print(results)
    """
    """

    # PERTURB
    """
    validFreq = metrics.perturb_eval(0, mModel, listSMILES=listaSMILES, noise=True, stds=[
                                     0.0, 0.1, 0.5, 1.0, 1.5, 2.0, 2.5])
    print(validFreq)
    """


def mosesVAE():

    # load model #
    modelPath = str(
        basePath / "results/05-27_13-53-11/{:s}_TORCH_{:s}.pt".format("mosesVAE", "05-27_13-53-11"))

    ModelClass = MODELS_REGISTRY['mosesVAE']
    mModel = ModelClass(
        batchSize=512, strLength=59, charSetLength=39, config={})

    mModel.createModel(modelDir=modelPath.split(
        ".")[0] + "_fine0checkpoint_" + str(20) + ".pt")

    mModel.modelEncoder.cuda()
    mModel.modelDecoder.cuda()

    # GENERATE
    generatedSMILES = mModel.generateSMILES(10240)

    generatedSMILES = [SMILE.replace("A", "").strip("G").split("E")[
        0] for SMILE in generatedSMILES]

    results = metrics.validityDiversity(generatedSMILES, trainSMILES=[])[1]

    print("\t\t\tPercent valid generated:\t", results["valid"], "%")
    print("\t\t\tPercent dupli generated:\t", results["duplicates"], "%")

    print("\n".join(generatedSMILES[:40]))

    # Load SMILES
    smilesPath = str(basePath / "data/moses_test_SMILES_padded.smi")
    # listaSMILES = smUtils.readSmilesFile(smilesPath)[:10240]

    # GENERATE
    """
    results = metrics.sampling_eval(0, mModel)
    print(results)
    """

    # PERTURB
    """
    validFreq = metrics.perturb_eval(
        0, mModel, listSMILES=listaSMILES, noise=False, stds=[0.0, 0.1, 0.5, 1.0, 1.5])
    print(validFreq)
    """


def mosesAAE():

    # load model #
    modelPath = str(
        basePath / "results/05-27_17-49-31/{:s}_TORCH_{:s}.pt".format("mosesAAE", "05-27_17-49-31"))

    ModelClass = MODELS_REGISTRY['mosesAAE']
    mModel = ModelClass(
        batchSize=32, strLength=59, charSetLength=39, config={})

    mModel.createModel(modelDir=modelPath.split(
        ".")[0] + "_fine0checkpoint_" + str(2) + ".pt")

    mModel.modelEncoder.cuda()
    mModel.modelDecoder.cuda()
    mModel.modelDiscriminator.cuda()

    # ENCODE
    """
    sweetList = smUtils.readSmilesFile(
        "/home/tiago/Desktop/Tese/sweetea/sweetea/myModels/sweets.smi" )
    init_pop = []
    for b in range(0,len(sweetList), 512):
        if len(sweetList[b:b+512]) != 512:
            tempBatchSize = mModel.batchSize
            mModel.batchSize = len(sweetList[b:b+512])
            mModel.modelEncoder.batchSize = mModel.batchSize
            mModel.modelDecoder.batchSize = mModel.batchSize

            init = mModel.modelEncoder( mModel.inputPrep(
                sweetList[b:b+512]).cuda() ).detach().cpu().numpy()
            init_pop += [list(c) for c in init]

            mModel.batchSize = tempBatchSize
            mModel.modelEncoder.batchSize = mModel.batchSize
            mModel.modelDecoder.batchSize = mModel.batchSize
            break
        init = mModel.modelEncoder( mModel.inputPrep(
            sweetList[b:b+512]).cuda() ).detach().cpu().numpy()
        init_pop += [list(c) for c in init]
    """

    # GENERATE
    generatedSMILES = mModel.generateSMILES(quantity=10240)

    generatedSMILES = [SMILE.replace("A", "").strip("G").split("E")[
        0] for SMILE in generatedSMILES]

    results = metrics.validityDiversity(generatedSMILES, trainSMILES=[])[1]

    print("\t\t\tPercent valid generated:\t", results["valid"], "%")
    print("\t\t\tPercent dupli generated:\t", results["duplicates"], "%")

    print("\n".join(generatedSMILES[:40]))
    """
    """
    """
    # Load SMILES
    smilesPath = basePath + "/data/moses_test_SMILES_padded.smi"
    listaSMILES =str(basePath / "data/moses_test_SMILES_padded.smi")
    listaSMILES = smUtils.readSmilesFile(smilesPath)[:102]



    listSMILEStrain = smUtils.readSmilesFile(
        str(basePath / "data/moses_train_SMILES_padded.smi"))[:10240]
    listSMILESeval  = smUtils.readSmilesFile(str(basePath / "data/moses_train_SMILES_padded.smi")
    ## Data ##
    X_train = mModel.inputPrep( listSMILEStrain )
    Y_train = mModel.targetPrep( listSMILEStrain )
    X_eval = mModel.inputPrep( listSMILESeval )
    Y_eval = mModel.targetPrep( listSMILESeval )
    """

    # PERTURB
    """
    validFreq = metrics.perturb_eval(
        0, mModel, listSMILES=listaSMILES, noise=False, stds=[0.0, 0.1, 0.5, 1.0, 1.5])
    print(validFreq)
    """


def joaoVAE():

    # load model #
    modelPath = str(
        basePath / "results/05-27_13-39-11/{:s}_TORCH_{:s}.pt".format("joaoAE", "05-27_13-39-11"))

    configs = {}

    ModelClass = MODELS_REGISTRY['joaoAE']
    mModel = ModelClass(
        batchSize=512, strLength=59, charSetLength=39, config=configs)

    mModel.createModel(modelDir=modelPath.split(
        ".")[0] + "checkpoint_" + str(50) + ".pt")

    mModel.modelEncoder.cuda()
    mModel.modelDecoder.cuda()

    # Load SMILES
    smilesPath = str(basePath / "data/moses_test_SMILES_padded.smi")
    # listaSMILES = smUtils.readSmilesFile(smilesPath)[:10240]

    # GENERATE
    generatedSMILES = mModel.generateSMILES(10240)

    generatedSMILES = [SMILE.replace("A", "").strip("G").split("E")[
        0] for SMILE in generatedSMILES]

    results = metrics.validityDiversity(generatedSMILES, trainSMILES=[])[1]

    print("\t\t\tPercent valid generated:\t", results["valid"], "%")
    print("\t\t\tPercent dupli generated:\t", results["duplicates"], "%")

    print("\n".join(generatedSMILES[:40]))


if __name__ == "__main__":

    # blashkVAE()

    # mosesVAE()

    mosesAAE()

    # joaoVAE()
