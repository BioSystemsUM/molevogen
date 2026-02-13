import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torch.utils.data.dataloader

from torch.utils.data import *

from rdkit import rdBase
rdBase.DisableLog('rdApp.error')





from .torch_aae import torchAAE

class mosesAAEori(torchAAE):
    def __init__(self, **kwargs):
        super(mosesAAEori, self).__init__(**kwargs)

    class encoder(torchAAE.encoder):
        def __init__(self, *args):
            super(mosesAAEori.encoder, self).__init__(*args)

            self.x_emb = nn.Embedding(
                self.charSetLength, 32, self.notation.padInt)

            self.encoder_rnn = nn.LSTM(
                32, 512, 1, batch_first=True, bidirectional=True)

            self.fc_1 = nn.Linear(512*2, 128)

        def forward(self, x, lengths):

            x = self.x_emb(x)

            x = torch.nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True)

            _, (_, x) = self.encoder_rnn(x)

            x = x.permute(1, 2, 0).contiguous().view(self.batchSize, -1)

            latent = self.fc_1(x)

            return latent

    class decoder(torchAAE.decoder):
        def __init__(self, *args):
            super(mosesAAEori.decoder, self).__init__(*args)

            self.fc_1 = nn.Linear(128, 512)

            self.embedding_layer = nn.Embedding(
                self.charSetLength, 32, self.notation.padInt)

            self.decoder_rnn = nn.LSTM(32, 512, 2, batch_first=True)

            self.fc_2 = nn.Linear(512, self.charSetLength)

        def forward(self, z, target, lengths, h_0=None, unrolled=False):
            if h_0 is None:
                c0 = self.fc_1(z)
                c0 = c0.unsqueeze(0).repeat(2, 1, 1)
                h0 = torch.zeros_like(c0)
                lstmH = (h0, c0)
            else:
                lstmH = h_0

            x = self.embedding_layer(target)

            x = torch.nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True)

            output, lstmH = self.decoder_rnn(x, lstmH)

            x, lengths = torch.nn.utils.rnn.pad_packed_sequence(
                output, batch_first=True)

            x = self.fc_2(x)

            if unrolled:
                return x, lengths, lstmH

            return x, lengths

    class discriminator(torchAAE.discriminator):
        def __init__(self, *args):
            super(mosesAAEori.discriminator, self).__init__(*args)

            layers = [640, 256]
            in_features = [128, 640, 256]  # [input_size] + layers
            out_features = [640, 256, 1]  # layers + [1]

            self.layers_seq = nn.Sequential()
            for k, (i, o) in enumerate(zip(in_features, out_features)):

                self.layers_seq.add_module(
                    'linear_{}'.format(k), nn.Linear(i, o))

                if k != len(layers):
                    self.layers_seq.add_module(
                        'activation_{}'.format(k), nn.ELU(inplace=True))

        def forward(self, z):
            return self.layers_seq(z)

    def inputPrep(self, listStrings):
        return [torch.from_numpy(self.notation.toIntVector([x.replace(self.notation.padToken, "")])[0]).long() for x in listStrings]

    def targetPrep(self, listStrings):
        if self.notation.tokenizerFlag:
            # For tokenized notations (SELFIES, tokenized SMILES), listStrings contains lists of tokens
            y = torch.from_numpy(self.notation.toOneHot(
                [mol + [self.notation.padToken] for mol in listStrings]))
        else:
            # For non-tokenized notations (regular SMILES), listStrings contains strings
            y = torch.from_numpy(self.notation.toOneHot(
                [mol + self.notation.padToken for mol in listStrings]))
        return y[:, 1:, :]

    def epoch_train(self, training_generator, autoEncodOptimizer, discrimOptimizer, epoch=0, pre_train=False):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.train()
        self.modelDecoder.train()
        self.modelDiscriminator.train()

        autoEncCriterion = nn.CrossEntropyLoss()
        discrimCriterion = nn.BCEWithLogitsLoss()

        b, sumRloss, sumLloss, sumTloss = [0]*4
        for i, (encoder_inputs, decoder_inputs, decoder_targets) in enumerate(training_generator):

            autoEncodOptimizer.zero_grad()
            discrimOptimizer.zero_grad()

            encoder_inputs = (data.to(device) for data in encoder_inputs)

            decoder_inputs = (data.to(device) for data in decoder_inputs)

            decoder_targets = (data.to(device) for data in decoder_targets)

            # Encoding
            z = self.modelEncoder(*encoder_inputs)

            if pre_train:
                i = 2

                # Decoding
                recon_x = self.modelDecoder(z, X)

                # Reconstruction loss
                loss = -(Y * torch.log(torch.clamp(recon_x,
                         1e-9, 1 - 1e-9))).sum(dim=2).mean()
                sumRloss += loss.detach().item()
                bceLoss = str(np.round(loss.detach().item(), 4))

                latLoss, lLoss, sumLloss, sumDloss = [0.0]*4

                # Total loss
                loss = loss.to(device)
                sumTloss += loss.detach().item()

            elif i % 2 == 0:  # Train AE
                # Decoding
                decoder_outputs, decoder_output_lengths = self.modelDecoder(
                    z, *decoder_inputs)

                decoder_outputs = torch.cat([t[:l] for t, l in zip(
                    decoder_outputs, decoder_output_lengths)], dim=0)

                decoder_targets = torch.cat(
                    [t[:l] for t, l in zip(*decoder_targets)], dim=0)

                # Reconstruction loss
                loss = autoEncCriterion(decoder_outputs, decoder_targets)
                sumRloss += loss.detach().item()
                bceLoss = str(np.round(loss.detach().item(), 4))

                # Pass latent into discriminator
                predDiscrim = self.modelDiscriminator(z)

                # Latent loss
                latLoss = discrimCriterion(
                    predDiscrim, torch.ones(z.shape[0], 1, device=device))
                sumLloss += latLoss.detach().item()
                lLoss = str(np.round(latLoss.detach().item(), 4))

                # Total loss
                loss = loss.to(device) + latLoss
                sumTloss += loss.detach().item()

            else:  # Train Discriminator

                # Pass latent into discriminator
                predDiscrim = self.modelDiscriminator(z)

                # Latent loss
                latLoss = discrimCriterion(
                    predDiscrim, torch.zeros(z.shape[0], 1, device=device))
                sumLloss += latLoss.detach().item()
                lLoss = str(np.round(latLoss.detach().item(), 4))

                # Pass prior sample into discriminator
                predDiscrim = self.modelDiscriminator(
                    torch.randn(z.shape[0], 128, device=device))

                # Discriminator loss
                discrmloss = discrimCriterion(
                    predDiscrim, torch.ones(z.shape[0], 1, device=device))

                # Total loss
                loss = 0.5*latLoss.to(device) + 0.5*discrmloss.to(device)
                bceLoss = 0.0

            loss.backward()

            nn.utils.clip_grad_norm_(self.modelEncoder.parameters(), 0.5)
            nn.utils.clip_grad_norm_(self.modelDecoder.parameters(), 0.5)
            nn.utils.clip_grad_norm_(self.modelDiscriminator.parameters(), 0.5)

            if i % 2 == 0:  # Train AE
                autoEncodOptimizer.step()

            else:  # Train Discriminator
                discrimOptimizer.step()

            print(" "*100, end="\r")
            print("\t\tBatch:", b, b+self.batchSize, "\tLoss:", np.round(loss.item(), 3),
                  "\tBCE:", bceLoss, "\tlat:", lLoss, "\t\t\t\t\t", " "*20, end="\r")
            b += self.batchSize

        autoEncodOptimizer.zero_grad()
        del loss, latLoss, z
        torch.cuda.empty_cache()

        meanRloss = np.round(sumRloss / np.ceil(b/self.batchSize), 3)
        meanTloss = np.round(sumTloss / np.ceil(b/self.batchSize), 3)
        meanLloss = np.round(sumLloss / np.ceil(b/self.batchSize), 3)

        return meanRloss, meanLloss, meanTloss

    def epoch_eval(self, evaluate_generator, epoch=0, SMILES_eval="", eval_scheme=[]):

        losses = {}
        metricResults = {}

        autoEncCriterion = nn.CrossEntropyLoss()
        discrimCriterion = nn.BCEWithLogitsLoss()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.eval()
        self.modelDecoder.eval()
        self.modelDiscriminator.eval()

        b, sumRloss, sumLloss, sumTloss, sumDzloss, sumDploss = [0]*6
        for (encoder_inputs, decoder_inputs, decoder_targets) in evaluate_generator:
            b += self.batchSize
            currBatch = len(encoder_inputs[0])

            encoder_inputs = (data.to(device) for data in encoder_inputs)

            decoder_inputs = (data.to(device) for data in decoder_inputs)

            decoder_targets = (data.to(device) for data in decoder_targets)

            decoder_targets = torch.cat(
                [t[:l] for t, l in zip(*decoder_targets)], dim=0)

            if currBatch != self.batchSize:
                tempBatchSize = self.batchSize
                self.batchSize = currBatch
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

                z = self.modelEncoder(*encoder_inputs)
                decoder_outputs, decoder_output_lengths = self.modelDecoder(
                    z, *decoder_inputs)

                self.batchSize = tempBatchSize
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

            else:
                z = self.modelEncoder(*encoder_inputs)
                decoder_outputs, decoder_output_lengths = self.modelDecoder(
                    z, *decoder_inputs)

            decoder_outputs = torch.cat([t[:l] for t, l in zip(
                decoder_outputs, decoder_output_lengths)], dim=0)

            # Rec loss
            loss = autoEncCriterion(decoder_outputs, decoder_targets)
            sumRloss += loss.item()

            # Pass latent into discriminator
            predDiscrim = self.modelDiscriminator(z)

            # Latent loss
            latLoss = discrimCriterion(
                predDiscrim, torch.ones(z.shape[0], 1, device=device))
            sumLloss += latLoss.detach().item()

            # Discriminator loss
            # Z
            discrmZloss = discrimCriterion(
                predDiscrim, torch.zeros(z.shape[0], 1, device=device))
            sumDzloss += discrmZloss.detach().item()

            # prior
            predDiscrim = self.modelDiscriminator(
                torch.randn(z.shape[0], 128, device=device))

            discrmPloss = discrimCriterion(
                predDiscrim, torch.ones(z.shape[0], 1, device=device))
            sumDploss += discrmPloss.detach().item()

            loss = loss.to(device) + latLoss
            sumTloss += loss.item()

            del loss, latLoss, z
            torch.cuda.empty_cache()

        torch.cuda.empty_cache()

        losses["meanRloss"] = np.round(sumRloss / np.ceil(b/self.batchSize), 3)
        losses["meanTloss"] = np.round(sumTloss / np.ceil(b/self.batchSize), 3)
        losses["meanLloss"] = np.round(sumLloss / np.ceil(b/self.batchSize), 3)
        losses["meanDzloss"] = np.round(
            sumDzloss / np.ceil(b/self.batchSize), 3)
        losses["meanDploss"] = np.round(
            sumDploss / np.ceil(b/self.batchSize), 3)

        for extraMetric in eval_scheme:
            metricResults[extraMetric.name()] = extraMetric.eval(
                epoch, self, SMILES_eval)

        return losses, metricResults

    def collate(self, data):
        device = "cuda"

        data.sort(key=lambda x: len(x), reverse=True)

        lengths = torch.tensor([len(t) for t in data],
                               dtype=torch.long, device=device)

        encoder_inputs = torch.nn.utils.rnn.pad_sequence(
            data, batch_first=True, padding_value=self.notation.padInt)
        encoder_input_lengths = lengths - 2

        decoder_inputs = torch.nn.utils.rnn.pad_sequence(
            [t[:-1] for t in data], batch_first=True, padding_value=self.notation.padInt)
        decoder_input_lengths = lengths - 1

        decoder_targets = torch.nn.utils.rnn.pad_sequence(
            [t[1:] for t in data], batch_first=True, padding_value=self.notation.padInt)
        decoder_target_lengths = lengths - 1

        return (encoder_inputs, encoder_input_lengths), \
            (decoder_inputs, decoder_input_lengths), \
            (decoder_targets, decoder_target_lengths)

    def train(self, X_train, Y_train, X_eval="", Y_eval="", SMILES_eval=""):

        eval_scheme = self.config["trainConfigs"]["metrics"]
        epochs = self.config["trainConfigs"]["epochs"]
        learn_rate = 0.001
        pre_train = 0

        if torch.cuda.is_available():
            self.modelEncoder.cuda()
            self.modelDecoder.cuda()
            self.modelDiscriminator.cuda()

        # Data loaders
        training_generator = DataLoader(
            X_train, batch_size=self.batchSize, shuffle=True, drop_last=True, collate_fn=self.collate)
        if X_eval != "":
            evaluate_generator = DataLoader(
                X_eval, batch_size=self.batchSize, shuffle=False, collate_fn=self.collate)

        # Optimizers
        autoEncodOptimizer = optim.Adam(list(self.modelEncoder.parameters(
        )) + list(self.modelDecoder.parameters()), lr=learn_rate)
        discrimOptimizer = optim.Adam(
            self.modelDiscriminator.parameters(), lr=learn_rate)

        autoEncodScheduler = torch.optim.lr_scheduler.StepLR(
            autoEncodOptimizer, 20, 0.5)
        discrimScheduler = torch.optim.lr_scheduler.StepLR(
            discrimOptimizer, 20, 0.5)

        # Results
        dicTrain = {"validation_loss": {"total": [], "recon": [], "lat": [], "discr": []},
                    "training_loss": {"total": [], "recon": [], "lat": []}}

        dicEvals = {epoc: [] for epoc in range(1, epochs+1)}

        if pre_train > 0:
            for preEpoch in range(1, pre_train+1):
                print("\tPre-train epoch: ", preEpoch,
                      "/", pre_train, sep="", end="\n")

                ## Pre-train ##
                meanRloss, meanLloss, meanTloss = self.epoch_train(
                    training_generator, autoEncodOptimizer, discrimOptimizer, epoch=preEpoch, pre_train=True)
                print("\n\t\tPre-train:\tMean loss:", meanTloss,
                      "\tBCE:", meanRloss, "lat:", meanLloss)

                ## Eval ##
                if X_eval == "":
                    continue
                print("\t\tEval:", end="\r")
                losses, _ = self.epoch_eval(
                    evaluate_generator, epoch=preEpoch, SMILES_eval=SMILES_eval, eval_scheme=eval_scheme)
                print("\t\tEval: \tMean loss:", losses["meanTloss"], "\tBCE:", losses["meanRloss"],
                      "lat:", losses["meanLloss"], losses["meanDzloss"], "discrP:", losses["meanDploss"], "\n")

        for epoch in range(1, epochs+1):
            print("\tEpoch: ", epoch, "/", epochs, sep="", end="\n")

            ## Train ##
            meanRloss, meanLloss, meanTloss = self.epoch_train(
                training_generator, autoEncodOptimizer, discrimOptimizer, epoch=epoch)

            dicTrain["training_loss"]["recon"].append(meanRloss)
            dicTrain["training_loss"]["lat"].append(meanLloss)
            dicTrain["training_loss"]["total"].append(meanTloss)

            print("\n\t\tTrain:\tMean loss:", meanTloss,
                  "\tBCE:", meanRloss, "lat:", meanLloss)

            ## Eval ##
            if X_eval == "":
                continue
            print("\t\tEval:", end="\r")

            losses, dicEvals[epoch] = self.epoch_eval(
                evaluate_generator, epoch=epoch, SMILES_eval=SMILES_eval, eval_scheme=eval_scheme)

            dicTrain["validation_loss"]["recon"].append(losses["meanRloss"])
            dicTrain["validation_loss"]["lat"].append(losses["meanLloss"])
            dicTrain["validation_loss"]["discr"].append(
                0.5*losses["meanDzloss"]+losses["meanDploss"]*0.5)
            dicTrain["validation_loss"]["total"].append(losses["meanTloss"])

            print("\t\tEval: \tMean loss:", losses["meanTloss"], "\tBCE:", losses["meanRloss"], "lat:",
                  losses["meanLloss"], "discrZ:", losses["meanDzloss"], "discrP:", losses["meanDploss"])

            if "reconstruction" in dicEvals[epoch]:
                print("\t\t\tmean char reconstruction:\t",
                      dicEvals[epoch]["reconstruction"][0], "%")
                print("\t\t\ttotal valid reconstructed:\t",
                      dicEvals[epoch]["reconstruction"][1], "%")

            autoEncodScheduler.step()
            # encoderScheduler.step()
            # decoderScheduler.step()
            discrimScheduler.step()

            print("")

        return dicTrain, dicEvals

    def perturbMols(self, data, noise=False, stds=None):

        if not isinstance(data, DataLoader):
            data = DataLoader(data, batch_size=self.batchSize,
                              collate_fn=self.collate)
        if stds is None:
            stds = [0.00, 0.01, 0.10, 0.20, 0.3, 0.4]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.eval()
        self.modelDecoder.eval()

        generSMILES = {x: [] for x in stds}

        for std in stds:
            b = 0
            revertBatch = False

            for (encoder_inputs, _, _) in data:

                if len(encoder_inputs[0]) != self.batchSize:
                    tempBatchSize = self.batchSize
                    self.batchSize = len(encoder_inputs[0])
                    self.modelEncoder.batchSize = self.batchSize
                    self.modelDecoder.batchSize = self.batchSize
                    revertBatch = True

                encoder_inputs = (data.to(device) for data in encoder_inputs)

                if noise:
                    z = torch.zeros(self.batchSize, self.latentSize).to(device)
                else:
                    z = self.modelEncoder(*encoder_inputs)

                # perturb a latent point near the molecule by distance (std)
                z_samp = (z + torch.from_numpy(np.random.normal(loc=0.0, scale=std,
                          size=(self.batchSize, self.latentSize))).to(device)).float()

                # decode to string
                generSMILES[std].extend(self.generateMols(latents=z_samp))

                if revertBatch:
                    revertBatch = False
                    self.batchSize = tempBatchSize
                    self.modelEncoder.batchSize = self.batchSize
                    self.modelDecoder.batchSize = self.batchSize

                b += self.batchSize

        del z, encoder_inputs
        torch.cuda.empty_cache()

        return generSMILES

    def generateMols(self, quantity=0, outFile="", latents=""):

        if outFile != "":
            with open(outFile, "w") as f:
                pass

        if latents != "":
            quantity = len(latents)

        device = "cuda" if torch.cuda.is_available() else "cpu"

        with torch.no_grad():

            b = 0
            generMol = []
            while b < quantity:

                if latents != "":
                    # load latent vectors suplied
                    z_samp = latents[b:b+self.batchSize]
                    z_samp = z_samp.to(device)

                else:
                    # Create random latent point
                    z_samp = torch.randn(
                        self.batchSize, self.latentSize, device=device)

                # Initial values
                h = None
                w = torch.tensor(self.notation.startInt,
                                 device="cuda").repeat(self.batchSize)
                x = torch.tensor([self.notation.padInt],
                                 device="cuda").repeat(self.batchSize, 100)
                x[:, 0] = self.notation.startInt

                for i in range(100):

                    y, _, h = self.modelDecoder(
                        z_samp, w.unsqueeze(-1), torch.ones(z_samp.shape[0], device="cuda"), h_0=h, unrolled=True)
                    y = F.softmax(y, dim=-1).squeeze(1)

                    w = torch.multinomial(y, 1)[:, 0]
                    x[:, i] = w

                generMol.extend(x.tolist())
                b += len(z_samp)

        generMol = self.notation.fromIntVector(generMol)
        generMol = [molStr.replace(self.notation.padToken, "").replace(
            self.notation.startToken, "").split(self.notation.endToken)[0] for molStr in generMol]

        if outFile != "":
            with open(outFile, "a") as f:
                for mol in generMol:
                    f.write(mol + "\n")

        return generMol
