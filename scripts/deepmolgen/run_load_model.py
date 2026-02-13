import numpy as np
from molevogen.deepmolgen.torcha.models import MODELS_REGISTRY
from molevogen.deepmolgen import filePrep
from molevogen.deepmolgen.representations import smUtils

import torch


# input SMILES #
listaSMILES = ["O=C(COc1ccccc1)Nc1nonc1-c1cccs1",          # <- SMILES list goes here (these are just placeholder)
               "CC(C)Cn1nc(C(=O)NCC(C)O)c2ccccc2c1=O",
               "CCc1nc2ccccc2n1CCCCOc1cccc(N)c1"]

# checking SMILES #
listaSMILES = smUtils.SMILESdictCheck(listaSMILES)

# padding SMILES #
listaSMILES = filePrep.padSMILES(listaSMILES=listaSMILES, maximum=59)

# converting SMILES to int vectors (used as input for the encoder) #
encoderInput = torch.from_numpy(smUtils.strsToIntVector(
    listaSMILES, smUtils.getCharToInt(special=True))).to("cuda")


# load model #
encoderPath = "/deepgen/deepmolgen/models/mosesVAE_TORCH_enc_fine1.pt"
decoderPath = "/deepgen/deepmolgen/models/mosesVAE_TORCH_dec_fine1.pt"


ModelClass = MODELS_REGISTRY['mosesVAE']
mModel = ModelClass(batchSize=512, strLength=59, charSetLength=39)
mModel.createModel(modelDir=[encoderPath, decoderPath])
mModel.modelEncoder.cuda()
mModel.modelDecoder.cuda()


# pass trough encoder #
latentVectors, _ = mModel.modelEncoder(encoderInput)


# reconstruct SMILES from latent vectors #
recSMILES = mModel.generateSMILES(latents=latentVectors)

print("\nRECONSTRUCTING:")
print(listaSMILES)
print(recSMILES)


# reconstruct SMILES from latent vectors (starting with numpy vectors)

# <- numpy vector goes here (this line is just placeholder)
latentVect_numpy = np.zeros((3, 128)) + np.random.normal(size=(3, 128))

decoderInput = torch.from_numpy(latentVect_numpy).float()

recSMILES = mModel.generateSMILES(latents=decoderInput)

print("\nRANDOM POINTS:")
print(recSMILES)
