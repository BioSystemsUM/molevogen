from molevogen.deepmolgen.representations import smUtils
from molevogen.deepmolgen.torcha.models.VAE.moses_vae import mosesVAE
from molevogen.deepmolgen.torcha.models.VAE.torch_vae import torchVAE
from molevogen.deepmolgen.torcha.models.models_utils import CosineAnnealingLRWithRestart

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data.dataloader
from torch.utils.data import DataLoader

import random


from rdkit import rdBase

rdBase.DisableLog("rdApp.error")


class mosesVAEori(mosesVAE):
    def __init__(self, **kwargs):
        super(mosesVAEori, self).__init__(**kwargs)

    class encoder(torchVAE.encoder):
        def __init__(self, *args):
            super(mosesVAEori.encoder, self).__init__(*args)

            self.x_emb = nn.Embedding(self.charSetLength, 30, self.notation.padInt)

            self.encoder_rnn = nn.GRU(
                input_size=30, hidden_size=256, num_layers=1, batch_first=True, bidirectional=True
            )

            self.mu = nn.Linear(256 * 2, 128)
            self.logvar = nn.Linear(256 * 2, 128)

        def forward(self, x):

            x = [self.x_emb(i_x) for i_x in x]

            x = torch.nn.utils.rnn.pack_sequence(x)

            _, h = self.encoder_rnn(x, None)

            h = h[-2:]

            h = torch.cat(h.split(1), dim=-1).squeeze(0)

            mu = self.mu(h)
            logvar = self.logvar(h)

            # if self.training:
            return mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar), mu, logvar
            # else:
            #     return mu, logvar

    class decoder(torchVAE.decoder):
        def __init__(self, *args):
            super(mosesVAEori.decoder, self).__init__(*args)

            self.x_emb = nn.Embedding(self.charSetLength, 30, self.notation.padInt)

            self.decoder_rnn = nn.GRU(30 + 128, 512, num_layers=3, batch_first=True, dropout=0.5)

            self.decoder_lat = nn.Linear(128, 512)
            self.decoder_fc = nn.Linear(512, self.charSetLength)

        def forward(self, z, x=None, teacher=False, h_0=None):
            if x is None:
                raise ValueError("x cannot be None in decoder forward method")

            lengths = [len(i_x) for i_x in x]

            x = nn.utils.rnn.pad_sequence(x, batch_first=True, padding_value=self.notation.padInt)

            x_emb = self.x_emb(x)

            z_0 = z.unsqueeze(1).repeat(1, x_emb.size(1), 1)

            x_input = torch.cat([x_emb, z_0], dim=-1)

            x_input = torch.nn.utils.rnn.pack_padded_sequence(
                x_input, lengths, batch_first=True, enforce_sorted=False
            )

            if h_0 is None:
                h = self.decoder_lat(z)
                h = h.unsqueeze(0).repeat(3, 1, 1)
            else:
                h = h_0

            output, h = self.decoder_rnn(x_input, h)

            output, _ = torch.nn.utils.rnn.pad_packed_sequence(
                output, batch_first=True, padding_value=self.notation.padInt
            )

            y0 = self.decoder_fc(output)

            return y0.contiguous().view(z.size(0), -1, self.charSetLength), h

    def inputPrep(self, listStrings):
        return [
            torch.from_numpy(
                self.notation.toIntVector([x.replace(self.notation.padToken, "")])[0]
            ).long()
            for x in listStrings
        ]

    def collate(self, data):
        data.sort(key=len, reverse=True)
        return data

    def _set_batch_size(self, n: int) -> None:
        """Set batchSize on self and sub-modules bypassing nn.Module typed __setattr__."""
        object.__setattr__(self, "batchSize", n)
        object.__setattr__(self.modelEncoder, "batchSize", n)
        object.__setattr__(self.modelDecoder, "batchSize", n)

    def epoch_train(
        self, training_generator, encoderOptimizer, decoderOptimizer, epoch=0, teacher_force=False
    ):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.train()
        self.modelDecoder.train()

        if teacher_force:
            tf_anneal = smUtils.inverse_sigmoid(epoch)
            print("\t\t\t\t\t\t\t\t\t\t\t\t\t\t\ttf_anneal:", np.round(tf_anneal, 3), end="\r")

        else:
            tf_anneal = -1  # No tf

        kl_anneal = smUtils.incremental(epoch)

        b, sumRloss, sumKloss, sumTloss = [0] * 4
        for batch in training_generator:
            encoderOptimizer.zero_grad()
            decoderOptimizer.zero_grad()

            X = [data.to(device) for data in batch]

            # Encoding
            z, mu, logvar = self.modelEncoder(X)

            # Decoding
            recon_x, _ = self.modelDecoder(z, x=X)

            # Reconstruction loss
            loss = F.cross_entropy(
                recon_x[:, :-1].contiguous().view(-1, recon_x.size(-1)),
                nn.utils.rnn.pad_sequence(X, batch_first=True, padding_value=self.notation.padInt)[
                    :, 1:
                ]
                .contiguous()
                .view(-1),
            )

            sumRloss += loss.detach().item()
            bceLoss = str(np.round(loss.detach().item(), 4))

            # Kullback–Leibler divergence loss
            KLD = 0.5 * (logvar.exp() + mu**2 - 1 - logvar).sum(1).mean() * kl_anneal
            sumKloss += KLD.detach().item() / kl_anneal
            kldLoss = str(np.round(KLD.detach().item(), 4))

            # Total loss
            if epoch > 1:
                loss = loss.to(device) + KLD
            else:
                loss = loss.to(device)

            sumTloss += loss.detach().item()

            loss.backward()

            nn.utils.clip_grad_norm_(self.modelEncoder.parameters(), 50.0)
            nn.utils.clip_grad_norm_(self.modelDecoder.parameters(), 50.0)

            encoderOptimizer.step()
            decoderOptimizer.step()

            print(" " * 100, end="\r")
            print(
                "\t\tBatch:",
                b,
                b + self.batchSize,
                "\tLoss:",
                np.round(loss.item(), 3),
                "\tBCE:",
                bceLoss,
                "\tKLD:",
                kldLoss,
                "/",
                str(np.round(KLD.detach().item() / kl_anneal, 4)),
                "\tkl_anneal:",
                np.round(kl_anneal, 4),
                "\t\t\t\t\t",
                " " * 20,
                end="\r",
            )
            b += self.batchSize

        encoderOptimizer.zero_grad()
        decoderOptimizer.zero_grad()
        del loss, KLD, recon_x, z, mu, logvar, X, batch
        torch.cuda.empty_cache()

        meanRloss = np.round(sumRloss / np.ceil(b / self.batchSize), 3)
        meanTloss = np.round(sumTloss / np.ceil(b / self.batchSize), 3)
        meanKloss = np.round(sumKloss / np.ceil(b / self.batchSize), 3)

        return meanRloss, meanKloss, meanTloss

    def epoch_eval(
        self, evaluate_generator, epoch=0, SMILES_eval="", eval_scheme=None, isFinalEpoch=False
    ):

        if eval_scheme is None:
            eval_scheme = []

        losses = {}
        metricResults = {}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.eval()
        self.modelDecoder.eval()

        b, sumRloss, sumKloss, sumTloss = [0] * 4
        for batch in evaluate_generator:
            b += self.batchSize

            X = [data.to(device) for data in batch]

            if len(X) != self.batchSize:
                tempBatchSize = self.batchSize
                self._set_batch_size(len(X))

                z, mu, logvar = self.modelEncoder(X)
                recon_x, _ = self.modelDecoder(z, x=X)

                self._set_batch_size(tempBatchSize)

            else:
                z, mu, logvar = self.modelEncoder(X)
                recon_x, _ = self.modelDecoder(z, x=X)

            loss = F.cross_entropy(
                recon_x[:, :-1].contiguous().view(-1, recon_x.size(-1)),
                nn.utils.rnn.pad_sequence(X, batch_first=True, padding_value=self.notation.padInt)[
                    :, 1:
                ]
                .contiguous()
                .view(-1),
            )

            sumRloss += loss.item()

            KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            sumKloss += KLD.item()

            loss = loss.to(device) + KLD
            sumTloss += loss.item()

            del loss, KLD, recon_x, mu, logvar
            torch.cuda.empty_cache()

        del X
        torch.cuda.empty_cache()

        losses["meanRloss"] = np.round(sumRloss / np.ceil(b / self.batchSize), 3)
        losses["meanTloss"] = np.round(sumTloss / np.ceil(b / self.batchSize), 3)
        losses["meanKloss"] = np.round(sumKloss / np.ceil(b / self.batchSize), 3)
        self.lastValLoss = float(losses["meanTloss"])

        for extraMetric in eval_scheme:
            metricResults[extraMetric.name()] = extraMetric.eval(
                epoch, self, SMILES_eval, isFinalEpoch=isFinalEpoch
            )

        return losses, metricResults

    def train(self, X_train, Y_train, X_eval=None, Y_eval=None, SMILES_eval=""):

        teacher_force = False
        eval_scheme = self.config["trainConfigs"].get(
            "metrics", self.config["trainConfigs"].get("eval_scheme", [])
        )
        learn_rate = 3 * 1e-4
        kl_anneal = self.config["trainConfigs"].get("latAnneal", True)
        epochs = self.config["trainConfigs"].get("epochs", 1)

        if torch.cuda.is_available():
            self.modelEncoder.cuda()
            self.modelDecoder.cuda()

        # Data loaders
        training_generator = DataLoader(
            X_train,
            batch_size=self.batchSize,
            shuffle=True,
            drop_last=True,
            collate_fn=self.collate,
        )
        if X_eval is not None and Y_eval is not None:
            evaluate_generator = DataLoader(
                X_eval, batch_size=self.batchSize, shuffle=False, collate_fn=self.collate
            )

        # Optimizers
        encoderOptimizer = optim.Adam(self.modelEncoder.parameters(), lr=learn_rate)
        decoderOptimizer = optim.Adam(self.modelDecoder.parameters(), lr=learn_rate)

        lr_enc_annealer = CosineAnnealingLRWithRestart(encoderOptimizer)
        lr_dec_annealer = CosineAnnealingLRWithRestart(decoderOptimizer)

        # Results
        dicTrain = {
            "validation_loss": {"total": [], "recon": [], "KLD": []},
            "training_loss": {"total": [], "recon": [], "KLD": []},
        }

        dicEvals = {epoc: {} for epoc in range(1, epochs + 1)}

        for epoch in range(1, epochs + 1):
            print("\tEpoch: ", epoch, "/", epochs, sep="", end="\n")

            ## Train ##
            meanRloss, meanKloss, meanTloss = self.epoch_train(
                training_generator,
                encoderOptimizer,
                decoderOptimizer,
                epoch=epoch if kl_anneal else 0,
                teacher_force=teacher_force,
            )

            dicTrain["training_loss"]["recon"].append(meanRloss)
            dicTrain["training_loss"]["KLD"].append(meanKloss)
            dicTrain["training_loss"]["total"].append(meanTloss)

            lr = encoderOptimizer.param_groups[0]["lr"]

            print(
                "\n\t\tTrain:\tMean loss:",
                meanTloss,
                "\tBCE:",
                meanRloss,
                "KLD:",
                np.round(meanKloss * smUtils.sigmoid(epoch), 3),
                "/",
                meanKloss,
                "LR:",
                np.round(lr, 5),
            )

            ## Eval ##
            if X_eval is not None and Y_eval is not None:
                print("\t\tEval:", end="\r")

                losses, dicEvals[epoch] = self.epoch_eval(
                    evaluate_generator,
                    epoch=epoch,
                    SMILES_eval=SMILES_eval,
                    eval_scheme=eval_scheme,
                    isFinalEpoch=(epoch == epochs),
                )

                dicTrain["validation_loss"]["recon"].append(losses["meanRloss"])
                dicTrain["validation_loss"]["KLD"].append(losses["meanKloss"])
                dicTrain["validation_loss"]["total"].append(losses["meanTloss"])

                print(
                    "\t\tEval: \tMean loss:",
                    losses["meanTloss"],
                    "\tBCE:",
                    losses["meanRloss"],
                    "KLD:",
                    losses["meanKloss"],
                )

            lr_enc_annealer.step()
            lr_dec_annealer.step()
            print("")

        return dicTrain, dicEvals

    def perturbMols(self, data, noise=False, stds=None):

        if not isinstance(data, DataLoader):
            data = DataLoader(data, batch_size=self.batchSize, collate_fn=self.collate)
        if stds is None:
            stds = [0.00, 0.01, 0.10, 0.20, 0.3, 0.4]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.eval()
        self.modelDecoder.eval()

        generSMILES = {x: [] for x in stds}

        for std in stds:
            b = 0
            revertBatch = False
            tempBatchSize = self.batchSize

            for batch in data:
                X = [data.to(device) for data in batch]

                if len(X) != self.batchSize:
                    tempBatchSize = self.batchSize
                    self._set_batch_size(len(X))
                    revertBatch = True

                if noise:
                    z = torch.zeros(self.batchSize, 128).float().to(device)
                else:
                    z, _, _ = self.modelEncoder(X)

                # perturb a latent point near the molecule by distance (std)
                latent = z + torch.from_numpy(
                    np.random.normal(loc=0.0, scale=std, size=(self.batchSize, 128))
                ).float().to(device)

                # convert to string
                generSMILES[std].extend(self.generateMols(latents=latent))

                if revertBatch:
                    revertBatch = False
                    self._set_batch_size(tempBatchSize)

                b += self.batchSize

        del z, X
        torch.cuda.empty_cache()

        return generSMILES

    def generateMols(self, quantity=0, outFile="", latents=None):

        if outFile:
            with open(outFile, "w", encoding="utf-8") as f:
                pass

        if latents is not None:
            quantity = len(latents)

        device = "cuda" if torch.cuda.is_available() else "cpu"

        with torch.no_grad():
            b = 0
            generMol = []
            while b < quantity:
                if latents is not None:
                    # load latent vectors suplied
                    z_samp = latents[b : b + self.batchSize]
                    z_samp = z_samp.to(device)

                else:
                    # Create random latent point
                    z_samp = torch.randn(self.batchSize, self.latentSize, device=device)

                # Initial values
                h = None
                w = torch.tensor(self.notation.startInt, device="cuda").repeat(self.batchSize)
                x = torch.tensor([self.notation.padInt], device="cuda").repeat(self.batchSize, 100)
                x[:, 0] = self.notation.startInt

                for i in range(100):
                    y, h = self.modelDecoder(z_samp, x=w.unsqueeze(-1), h_0=h)
                    y = F.softmax(y, dim=-1).squeeze(1)

                    w = torch.multinomial(y, 1)[:, 0]
                    x[:, i] = w

                generMol.extend(x.tolist())
                b += len(z_samp)

        generMol = self.notation.fromIntVector(generMol)
        generMol = [
            smi.replace(self.notation.padToken, "")
            .replace(self.notation.startToken, "")
            .split(self.notation.endToken)[0]
            for smi in generMol
        ]

        if outFile:
            with open(outFile, "a", encoding="utf-8") as f:
                for mol in generMol:
                    f.write(mol + "\n")

        return generMol

    def samplePrior(self, n_batch):
        """Sampling z ~ p(z) = N(0, I)
        :param n_batch: number of batches
        :return: (n_batch, d_z) of floats, sample of latent z
        """

        mu_layer: nn.Linear = self.modelEncoder.mu  # type: ignore[assignment]
        return torch.randn(n_batch, mu_layer.out_features, device="cuda")

    def sample(self, n_batch, max_len=100, z=None, temp=1.0):
        """Generating n_batch samples in eval mode (`z` could be
        not on same device)
        :param n_batch: number of sentences to generate
        :param max_len: max len of samples
        :param z: (n_batch, d_z) of floats, latent vector z or None
        :param temp: temperature of softmax
        :return: list of tensors of strings, samples sequence x
        """

        bos: int = int(self.notation.startInt)
        pad: int = int(self.notation.padInt)

        with torch.no_grad():
            if z is None:
                z = self.samplePrior(n_batch)
            z = z.to("cuda")

            # Initial values
            decoder_lat: nn.Linear = self.modelDecoder.decoder_lat  # type: ignore[assignment]
            decoder_rnn: nn.GRU = self.modelDecoder.decoder_rnn  # type: ignore[assignment]
            h = decoder_lat(z)
            h = h.unsqueeze(0).repeat(decoder_rnn.num_layers, 1, 1)
            w = torch.tensor(bos, device="cuda").repeat(n_batch)
            x = torch.tensor([pad], device="cuda").repeat(n_batch, max_len)
            x[:, 0] = bos

            # Generating cycle
            for i in range(1, max_len):
                # x_emb = self.modelDecoder.x_emb(w).unsqueeze(1)
                # x_input = torch.cat([x_emb, z_0], dim=-1)

                # o, h = self.modelDecoder.decoder_rnn(x_input, h)
                # y = self.modelDecoder.decoder_fc(o.squeeze(1))
                # y = F.softmax(y / temp, dim=-1)

                # w = torch.multinomial(y, 1)[:, 0]
                # x[:, i] = w

                y, h = self.modelDecoder(z, x=w.unsqueeze(-1), h_0=h)
                y = F.softmax(y / temp, dim=-1).squeeze(1)

                w = torch.multinomial(y, 1)[:, 0]
                x[:, i] = w

            return x.tolist()
