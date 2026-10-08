from molevogen.deepmolgen.representations import smUtils
from molevogen.deepmolgen.torcha.base_model import baseModel


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


from torch.utils.data import DataLoader, TensorDataset

from rdkit import rdBase

rdBase.DisableLog("rdApp.error")


class torchRNN(baseModel):
    def __init__(self, hiddenSize=256, **kwargs):
        super(torchRNN, self).__init__(**kwargs)
        self.hiddenSize = hiddenSize

    class Net(nn.Module):
        def __init__(self, batchSize, strLength, charSetLength):
            super(torchRNN.Net, self).__init__()
            self.batchSize = batchSize
            self.strLength = strLength
            self.charSetLength = charSetLength
            self.hiddenSize = 256
            self.nLayers = 2

            # define layers

            self.lstm1 = nn.LSTM(
                self.charSetLength, self.hiddenSize, self.nLayers, batch_first=True, dropout=0.2
            )
            self.dens1 = nn.Linear(self.hiddenSize, self.charSetLength)

        def forward(self, x):

            x, hidden = self.lstm1(x)

            x = F.dropout(x)

            # x = x.contiguous().view(-1, self.hiddenSize)
            # x = self.dens1(x)
            # return x

            y0 = F.softmax(self.dens1(x.contiguous().view(-1, x.size(-1))), dim=1)

            return y0.contiguous().view(x.size(0), -1, y0.size(-1))

        def init_hidden(self):
            weight = next(self.parameters()).data
            if torch.cuda.is_available() and True:
                return (
                    weight.new_zeros(self.nLayers, self.batchSize, self.hiddenSize).cuda(),
                    weight.new_zeros(self.nLayers, self.batchSize, self.hiddenSize).cuda(),
                )
            else:
                return (
                    weight.new_zeros(self.nLayers, self.batchSize, self.hiddenSize),
                    weight.new_zeros(self.nLayers, self.batchSize, self.hiddenSize),
                )

    def createModel(self, modelDir=""):
        if modelDir == "":
            self.model = torchRNN.Net(self.batchSize, self.strLength, self.charSetLength)
        else:
            self.model = torch.load(modelDir)

    def saveModel(self, modelDir, epoch=None, subdir="epoch_checkpoints"):
        from pathlib import Path

        # If epoch provided, save into epoch_N subfolder
        if epoch is not None:
            p = Path(modelDir)
            base_dir = p.parent
            # store epoched checkpoints under epoch_checkpoints/
            epoch_dir = base_dir / subdir / f"epoch_{epoch}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            target = epoch_dir / p.name
        else:
            target = modelDir

        torch.save(self.model, str(target))

    def inputPrep(self, listStrings):
        x = torch.from_numpy(self.notation.toOneHot(listStrings))
        return x[:, :-1, :]

    def targetPrep(self, listStrings):
        y = torch.from_numpy(self.notation.toOneHot(listStrings))
        return y[:, 1:, :]

    def epoch_train(self, training_generator, optimiser, criterion, epoch=0):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self.model
        assert model is not None

        model.train()
        b, sumLoss = [0] * 2
        for batch in training_generator:
            model.zero_grad()

            X = batch[0].to(device)
            Y = batch[1].to(device)

            out = model.forward(X)

            # loss = criterion(out , Y.view(self.batchSize * self.strLength).long())
            loss = -(Y * torch.log(torch.clamp(out, 1e-9, 1 - 1e-9))).sum(dim=2).mean()

            sumLoss += loss.item()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimiser.step()

            print(" " * 100, end="\r")
            print(
                "\t\tBatch:",
                b,
                b + self.batchSize,
                "Loss:",
                np.round(loss.item(), 3),
                " " * 25,
                end="\r",
            )
            b += self.batchSize

        return np.round(sumLoss / np.ceil(b / self.batchSize), 3)

    def epoch_eval(
        self,
        evaluate_generator,
        criterion,
        epoch=0,
        SMILES_eval="",
        eval_scheme=[],
        isFinalEpoch=False,
    ):

        losses = {}
        metricResults = {}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self.model
        assert model is not None

        model.eval()
        b, sumLoss = [0] * 2
        for batch in evaluate_generator:
            X = batch[0].to(device)
            Y = batch[1].to(device)

            out = model.forward(X)

            # loss = criterion(out , Y.view(self.batchSize * self.strLength).long())
            loss = -(Y * torch.log(torch.clamp(out, 1e-9, 1 - 1e-9))).sum(dim=2).mean()
            sumLoss += loss.item()
            b += self.batchSize

        losses["meanLoss"] = np.round(sumLoss / np.ceil(b / self.batchSize), 3)
        self.lastValLoss = float(losses["meanLoss"])

        for extraMetric in eval_scheme:
            metricResults[extraMetric.name()] = extraMetric.eval(
                epoch, self, SMILES_eval, isFinalEpoch=isFinalEpoch
            )

        return losses, metricResults

    def train(self, X_train, Y_train, X_eval=None, Y_eval=None, SMILES_eval="", **kwargs):

        eval_scheme = self.config["trainConfigs"]["metrics"]
        learn_rate = self.config["trainConfigs"]["learn_rate"]
        epocs = self.config["trainConfigs"]["epochs"]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self.model
        assert model is not None
        model.to(device)

        # Data loaders
        training_generator = DataLoader(
            TensorDataset(X_train, Y_train), batch_size=self.batchSize, shuffle=True, drop_last=True
        )
        evaluate_generator = None
        if X_eval is not None and Y_eval is not None:
            evaluate_generator = DataLoader(
                TensorDataset(X_eval, Y_eval),
                batch_size=self.batchSize,
                shuffle=False,
                drop_last=True,
            )

        # Optimizers
        optimiser = optim.Adam(model.parameters(), lr=learn_rate)

        # Loss
        criterion = nn.CrossEntropyLoss()

        # Results
        dicTrain = {
            "validation_valid": {"total": []},
            "validation_loss": {"total": []},
            "training_loss": {"total": []},
        }

        dicEvals = {epoc: {} for epoc in range(1, epocs + 1)}

        for epoch in range(1, epocs + 1):
            print("\tEpoch: ", epoch, "/", epocs, sep="", end="\n")

            ## Train ##
            meanLoss = self.epoch_train(training_generator, optimiser, criterion, epoch=epoch)

            dicTrain["training_loss"]["total"].append(meanLoss)

            print("\n\t\tTrain:\tMean loss:", meanLoss)

            ## Eval ##
            if X_eval is None:
                continue
            print("\t\tEval:", end="\r")

            losses, dicEvals[epoch] = self.epoch_eval(
                evaluate_generator,
                criterion,
                epoch=epoch,
                SMILES_eval=SMILES_eval,
                eval_scheme=eval_scheme,
                isFinalEpoch=(epoch == epocs),
            )

            dicTrain["validation_loss"]["total"].append(losses["meanLoss"])

            print("\t\tEval: \tMean loss:", dicTrain["validation_loss"]["total"][-1])

            # Checkpoint saving is handled by the checkpointSave metric callback
            print("")
        return dicTrain, dicEvals

    def generateMols(self, quantity, outFile=""):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        train_on_gpu = torch.cuda.is_available()
        model = self.model
        assert model is not None

        if train_on_gpu:
            model.cuda()

        totalMol = []

        while len(totalMol) < quantity:
            generMol = [self.notation.startToken for _ in range(self.batchSize)]

            for j in range(self.strLength):
                x = torch.from_numpy(self.notation.toOneHot(generMol)).to(device)

                pred = model(x)
                # pred = F.softmax(pred, dim=1)
                # pred = pred.view(self.batchSize, -1, self.charSetLength)
                if train_on_gpu:
                    pred = pred.cpu()

                # convert to string
                for k in range(self.batchSize):
                    char1Hot = pred[k, -1, :].detach().numpy()
                    sampled_idx = int(
                        smUtils.tempSample(np.reshape(char1Hot, (1, len(char1Hot))), 0.7)
                    )
                    generMol[k] += self.notation.intToChar[sampled_idx]

            totalMol.extend(generMol)

        totalMol = [
            molStr.replace(self.notation.padToken, "")
            .replace(self.notation.startToken, "")
            .split(self.notation.endToken)[0]
            for molStr in totalMol
        ]

        if outFile:
            with open(outFile, "w") as f:
                for mol in totalMol:
                    f.write(mol + "\n")

        return totalMol
