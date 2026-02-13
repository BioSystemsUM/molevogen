from ..AE.torch_ae import torchAE
from molevogen.deepmolgen.representations import smUtils
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset


import random


from rdkit import rdBase
rdBase.DisableLog('rdApp.error')


class torchAAE(torchAE):
    def __init__(self, latentSize=128, **kwargs):
        super(torchAAE, self).__init__(latentSize=128, **kwargs)
        self.latentSize = latentSize

    class encoder(torchAE.encoder):
        def __init__(self, *args):
            super(torchAAE.encoder, self).__init__(*args)

        def forward(self, x):
            raise NotImplementedError

    class decoder(torchAE.decoder):
        def __init__(self, *args):
            super(torchAAE.decoder, self).__init__(*args)

        def forward(self, z, target=None, teacher=False):
            raise NotImplementedError

    class discriminator(nn.Module):
        def __init__(self, batchSize, latentSize):
            super(torchAAE.discriminator, self).__init__()
            self.batchSize = batchSize
            self.latentSize = latentSize

        def forward(self, z, target=None, teacher=False):
            raise NotImplementedError

    def createModel(self, modelDir=None, justDecoder=False):
        import json
        from pathlib import Path

        def _state_and_meta_paths(pth_str):
            p = Path(pth_str)
            base = p.with_suffix('')
            return base.with_suffix('.state.pt'), base.with_suffix('.meta.json')

        if isinstance(modelDir, str):
            encodDir = modelDir.split(
                "TORCH")[0] + "TORCH_enc" + modelDir.split("TORCH")[-1]
            decodDir = modelDir.split(
                "TORCH")[0] + "TORCH_dec" + modelDir.split("TORCH")[-1]
            discrDir = modelDir.split(
                "TORCH")[0] + "TORCH_dis" + modelDir.split("TORCH")[-1]

            enc_state, enc_meta = _state_and_meta_paths(encodDir)
            dec_state, dec_meta = _state_and_meta_paths(decodDir)
            dis_state, dis_meta = _state_and_meta_paths(discrDir)

            if justDecoder:
                if dec_state.exists() and dec_meta.exists():
                    meta = json.load(open(dec_meta, encoding='utf-8'))
                    self.notation.charToInt = meta['charToInt']
                    self.modelDecoder = self.decoder(
                        self.batchSize, self.strLength, self.notation, self.latentSize)
                    self.modelDecoder.load_state_dict(
                        torch.load(dec_state, map_location='cpu'))
                    self.validate_decoder_vocab_strict()
                    return
                else:
                    self.modelDecoder = torch.load(decodDir)
                    self.validate_decoder_vocab_strict()
                    return

            if enc_state.exists() and enc_meta.exists() and dec_state.exists() and dec_meta.exists() and dis_state.exists() and dis_meta.exists():
                dec_meta_d = json.load(open(dec_meta, encoding='utf-8'))
                self.notation.charToInt = dec_meta_d['charToInt']
                self.modelEncoder = self.encoder(
                    self.batchSize, self.strLength, self.notation, self.latentSize)
                self.modelDecoder = self.decoder(
                    self.batchSize, self.strLength, self.notation, self.latentSize)
                self.modelDiscriminator = self.discriminator(
                    self.batchSize, self.latentSize)
                self.modelEncoder.load_state_dict(
                    torch.load(enc_state, map_location='cpu'))
                self.modelDecoder.load_state_dict(
                    torch.load(dec_state, map_location='cpu'))
                self.modelDiscriminator.load_state_dict(
                    torch.load(dis_state, map_location='cpu'))
                self.validate_decoder_vocab_strict()
            else:
                self.modelEncoder = torch.load(encodDir)
                self.modelDecoder = torch.load(decodDir)
                self.modelDiscriminator = torch.load(discrDir)

        elif isinstance(modelDir, list):
            if justDecoder:
                self.modelDecoder = torch.load(modelDir[1])
                return

            self.modelEncoder = torch.load(modelDir[0])
            self.modelDecoder = torch.load(modelDir[1])
            self.modelDiscriminator = torch.load(modelDir[2])

        elif modelDir is None:
            self.modelEncoder = self.encoder(
                self.batchSize, self.strLength, self.notation, self.latentSize)
            self.modelDecoder = self.decoder(
                self.batchSize, self.strLength, self.notation, self.latentSize)
            self.modelDiscriminator = self.discriminator(
                self.batchSize, self.latentSize)

        else:
            raise ValueError("Invalid modelDir provided")

    def getModel(self):
        return self.modelEncoder, self.modelDecoder, self.modelDiscriminator

    def saveModel(self, modelDir, epoch=None):
        from pathlib import Path
        import json
        # If epoch is provided, save in subfolder
        if epoch is not None:
            base_dir = Path(modelDir).parent if isinstance(
                modelDir, str) else Path(modelDir[0]).parent
            # store epoched checkpoints under an `epoch_checkpoints/` folder
            epoch_dir = base_dir / "epoch_checkpoints" / f"epoch_{epoch}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(modelDir, str):
                encodDir = epoch_dir / \
                    (Path(modelDir.split("TORCH")[
                     0] + "TORCH_enc" + modelDir.split("TORCH")[-1]).name)
                decodDir = epoch_dir / \
                    (Path(modelDir.split("TORCH")[
                     0] + "TORCH_dec" + modelDir.split("TORCH")[-1]).name)
                discrDir = epoch_dir / \
                    (Path(modelDir.split("TORCH")[
                     0] + "TORCH_dis" + modelDir.split("TORCH")[-1]).name)
            else:
                encodDir = epoch_dir / Path(modelDir[0]).name
                decodDir = epoch_dir / Path(modelDir[1]).name
                discrDir = epoch_dir / Path(modelDir[2]).name
        else:
            if isinstance(modelDir, str):
                encodDir = modelDir.split(
                    "TORCH")[0] + "TORCH_enc" + modelDir.split("TORCH")[-1]
                decodDir = modelDir.split(
                    "TORCH")[0] + "TORCH_dec" + modelDir.split("TORCH")[-1]
                discrDir = modelDir.split(
                    "TORCH")[0] + "TORCH_dis" + modelDir.split("TORCH")[-1]
            else:
                encodDir = modelDir[0]
                decodDir = modelDir[1]
                discrDir = modelDir[2]

        torch.save(self.modelEncoder, str(encodDir))
        torch.save(self.modelDecoder, str(decodDir))
        torch.save(self.modelDiscriminator, str(discrDir))

        def _write_state_and_meta(module, target_path):
            base = Path(target_path).with_suffix('')
            state_path = base.with_suffix('.state.pt')
            meta_path = base.with_suffix('.meta.json')
            torch.save(module.state_dict(), state_path)
            meta = {
                'charToInt': self.notation.charToInt,
                'intToChar': self.notation.intToChar,
                'charSetLength': self.notation.charSetLength,
                'startToken': getattr(self.notation, 'startToken', None),
                'endToken': getattr(self.notation, 'endToken', None),
                'padToken': getattr(self.notation, 'padToken', None),
                'notation': self.notation.__class__.__name__,
            }
            json.dump(meta, open(meta_path, 'w', encoding='utf-8'))

        _write_state_and_meta(self.modelEncoder, encodDir)
        _write_state_and_meta(self.modelDecoder, decodDir)
        _write_state_and_meta(self.modelDiscriminator, discrDir)

    def epoch_pretrain(self, training_generator, encoderOptimizer, decoderOptimizer, epoch=0):
        pass

    def epoch_train(self, training_generator, autoEncodOptimizer, discrimOptimizer, generatorOptimizer, epoch=0, disc_anneal=True, pre_train=False):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.train()
        self.modelDecoder.train()
        self.modelDiscriminator.train()

        discrimCriterion = nn.BCEWithLogitsLoss()
        if disc_anneal:
            disc_anneal = smUtils.sigmoid(epoch)
            disc_anneal = disc_anneal if disc_anneal > 0.1 else 0.1
        else:
            disc_anneal = 0.5

        b, sumRloss, sumLloss, sumTloss = [0]*4
        for i, batch in enumerate(training_generator):
            aeTrain = random.random()
            autoEncodOptimizer.zero_grad()
            # generatorOptimizer.zero_grad()
            discrimOptimizer.zero_grad()

            X = batch[0].to(device)
            Y = batch[1].to(device)

            # Encoding
            z = self.modelEncoder(X)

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

            elif aeTrain > disc_anneal:  # Train AE
                i = 2
                # Decoding
                recon_x = self.modelDecoder(z, X)

                # Reconstruction loss
                loss = -(Y * torch.log(torch.clamp(recon_x,
                         1e-9, 1 - 1e-9))).sum(dim=2).mean()

                sumRloss += loss.detach().item()
                bceLoss = str(np.round(loss.detach().item(), 4))

                # Regularization loss
                predDiscrim = self.modelDiscriminator(
                    z)  # Pass latent to discriminator
                latLoss = discrimCriterion(predDiscrim, torch.ones(
                    z.shape[0], 1, device=device))  # Train generator to fool discriminator
                sumLloss += latLoss.detach().item()
                lLoss = str(np.round(latLoss.detach().item(), 4))

                # Total loss
                loss = loss.to(device) + latLoss.to(device)
                sumTloss += loss.detach().item()

            else:  # Train Discriminator
                i = 3

                # Train discriminator to class generated samples as fake
                predDiscrim = self.modelDiscriminator(z)
                latLoss = discrimCriterion(
                    predDiscrim, torch.zeros(z.shape[0], 1, device=device))

                # Train discriminator to class prior samples as real
                predDiscrim = self.modelDiscriminator(
                    torch.randn(z.shape[0], 128, device=device))
                discrmloss = discrimCriterion(
                    predDiscrim, torch.ones(z.shape[0], 1, device=device))

                # Total loss
                loss = 0.5*latLoss.to(device) + 0.5*discrmloss.to(device)
                bceLoss = 0.0
                latLoss = 0.0
                lLoss = 0.0
                recon_x = 0.0

            loss.backward()

            if i == 2:  # Train AE
                nn.utils.clip_grad_norm_(self.modelEncoder.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.modelDecoder.parameters(), 0.5)
                autoEncodOptimizer.step()

            else:  # Train Discriminator
                nn.utils.clip_grad_norm_(
                    self.modelDiscriminator.parameters(), 0.5)
                discrimOptimizer.step()

                # Regularize encoder/generator
                # z = self.modelEncoder(X)
                # predDiscrim = self.modelDiscriminator(z) # Pass latent to newly updated discriminator
                # regLoss = discrimCriterion( predDiscrim, torch.ones( z.shape[0], 1, device=device) ) # Train generator to fool discriminator
                # sumLloss += regLoss.detach().item()
                # lLoss = str(np.round(regLoss.detach().item(), 4))
                # regLoss.backward()
                # nn.utils.clip_grad_norm_(self.modelEncoder.parameters(), 0.5)
                # generatorOptimizer.step()

            print(" "*100, end="\r")
            print("\t\tBatch:", b, b+self.batchSize, "\tLoss:", np.round(loss.item(), 3), "\tBCE:", bceLoss, "\tlat:",
                  lLoss, "\tAnneal:", np.round(disc_anneal, 3), np.round(aeTrain, 3), "\t\t\t\t\t", " "*20, end="\r")
            b += self.batchSize

        autoEncodOptimizer.zero_grad()
        del loss, latLoss, recon_x, z, X, Y, batch
        torch.cuda.empty_cache()

        meanRloss = np.round(sumRloss / np.ceil(b/self.batchSize)/2, 3)
        meanTloss = np.round(sumTloss / np.ceil(b/self.batchSize), 3)
        meanLloss = np.round(sumLloss / np.ceil(b/self.batchSize)/2, 3)

        return meanRloss, meanLloss, meanTloss

    def epoch_eval(self, evaluate_generator, epoch=0, SMILES_eval="", eval_scheme=None):
        if eval_scheme is None:
            eval_scheme = []

        losses = {}
        metricResults = {}

        discrimCriterion = nn.BCEWithLogitsLoss()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.eval()
        self.modelDecoder.eval()
        self.modelDiscriminator.eval()

        b, sumRloss, sumLloss, sumTloss, sumDzloss, sumDploss = [0]*6
        for batch in evaluate_generator:
            b += self.batchSize

            X = batch[0].to(device)
            Y = batch[1].to(device)

            if X.shape[0] != self.batchSize:
                tempBatchSize = self.batchSize
                self.batchSize = X.shape[0]
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

                z = self.modelEncoder(X)
                recon_x = self.modelDecoder(z, X)

                self.batchSize = tempBatchSize
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

            else:
                z = self.modelEncoder(X)
                recon_x = self.modelDecoder(z, X)

            loss = -(Y * torch.log(torch.clamp(recon_x, 1e-9, 1 - 1e-9))
                     ).sum(dim=2).mean()
            # loss = F.cross_entropy( recon_x[:, :-1].contiguous().view(-1, recon_x.size(-1)),
            #                        nn.utils.rnn.pad_sequence(X, batch_first=True, padding_value=38)[:, 1:].contiguous().view(-1))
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

            del loss, latLoss, recon_x, z
            torch.cuda.empty_cache()

        del X, Y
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

    def train(self, X_train, Y_train, X_eval=None, Y_eval=None, SMILES_eval=""):

        pre_train = self.config["trainConfigs"]["pre_train"]
        eval_scheme = self.config["trainConfigs"]["metrics"]
        learn_rate = self.config["trainConfigs"]["learn_rate"]
        epochs = self.config["trainConfigs"]["epochs"]
        disc_anneal = self.config["trainConfigs"]["latAnneal"]

        if torch.cuda.is_available() and self.modelEncoder is not None and self.modelDecoder is not None and self.modelDiscriminator is not None:
            # Enable multi-GPU if configured
            if self.config.get("use_multi_gpu", False):
                gpu_ids = self.config.get("gpu_ids", None)
                if gpu_ids and len(gpu_ids) > 0:
                    # When CUDA_VISIBLE_DEVICES is set, PyTorch renumbers GPUs to [0, 1, 2...]
                    num_gpus = len(gpu_ids)
                    remapped_ids = list(range(num_gpus))
                    print(
                        f"Using multi-GPU training with {num_gpus} GPUs (original IDs: {gpu_ids}, remapped: {remapped_ids})")
                    self.modelEncoder = self.modelEncoder.cuda()
                    self.modelDecoder = self.modelDecoder.cuda()
                    self.modelDiscriminator = self.modelDiscriminator.cuda()
                    self.modelEncoder = torch.nn.DataParallel(
                        self.modelEncoder, device_ids=remapped_ids)
                    self.modelDecoder = torch.nn.DataParallel(
                        self.modelDecoder, device_ids=remapped_ids)
                    self.modelDiscriminator = torch.nn.DataParallel(
                        self.modelDiscriminator, device_ids=remapped_ids)
                else:
                    self.modelEncoder.cuda()
                    self.modelDecoder.cuda()
                    self.modelDiscriminator.cuda()
            else:
                # Single GPU mode
                self.modelEncoder.cuda()
                self.modelDecoder.cuda()
                self.modelDiscriminator.cuda()

        # Data loaders
        training_generator = DataLoader(TensorDataset(
            X_train, Y_train), batch_size=self.batchSize, shuffle=True, drop_last=True)
        if X_eval is not None and Y_eval is not None:
            evaluate_generator = DataLoader(TensorDataset(
                X_eval, Y_eval), batch_size=self.batchSize, shuffle=False)

        # Optimizers
        autoEncodOptimizer = optim.Adam(list(self.modelEncoder.parameters(
        )) + list(self.modelDecoder.parameters()), lr=learn_rate)
        # generatorOptimizer = optim.Adam(self.modelEncoder.parameters(), lr=learn_rate)
        # decoderOptimizer = optim.Adam(self.modelDecoder.parameters(), lr=learn_rate)
        discrimOptimizer = optim.Adam(
            self.modelDiscriminator.parameters(), lr=learn_rate)

        autoEncodScheduler = torch.optim.lr_scheduler.StepLR(
            autoEncodOptimizer, 20, 0.5)
        # generatorScheduler = torch.optim.lr_scheduler.StepLR(generatorOptimizer, 20, 0.5)
        # decoderScheduler = torch.optim.lr_scheduler.StepLR(decoderOptimizer, 20, 0.5)
        discrimScheduler = torch.optim.lr_scheduler.StepLR(
            discrimOptimizer, 20, 0.5)

        # Results
        dicTrain = {"validation_loss": {"total": [], "recon": [], "lat": [], "discr": []},
                    "training_loss": {"total": [], "recon": [], "lat": []}}

        dicEvals = {epoc: {} for epoc in range(1, epochs+1)}

        if pre_train > 0:
            for preEpoch in range(1, pre_train+1):
                print("\tPre-train epoch: ", preEpoch,
                      "/", pre_train, sep="", end="\n")

                ## Pre-train ##
                meanRloss, meanLloss, meanTloss = self.epoch_train(
                    training_generator, autoEncodOptimizer, discrimOptimizer, None, epoch=preEpoch, pre_train=True)
                print("\n\t\tPre-train:\tMean loss:", meanTloss,
                      "\tBCE:", meanRloss, "lat:", meanLloss)

                ## Eval ##
                if X_eval is not None and Y_eval is not None:
                    print("\t\tEval:", end="\r")
                    losses, _ = self.epoch_eval(
                        evaluate_generator, epoch=preEpoch, SMILES_eval=SMILES_eval, eval_scheme=eval_scheme)
                    print("\t\tEval: \tMean loss:", losses["meanTloss"], "\tBCE:", losses["meanRloss"],
                          "lat:", losses["meanLloss"], losses["meanDzloss"], "discrP:", losses["meanDploss"], "\n")

        for epoch in range(1, epochs+1):
            print("\tEpoch: ", epoch, "/", epochs, sep="", end="\n")

            ## Train ##
            meanRloss, meanLloss, meanTloss = self.epoch_train(
                training_generator, autoEncodOptimizer, discrimOptimizer, None, epoch=epoch, disc_anneal=disc_anneal)

            dicTrain["training_loss"]["recon"].append(meanRloss)
            dicTrain["training_loss"]["lat"].append(meanLloss)
            dicTrain["training_loss"]["total"].append(meanTloss)

            print("\n\t\tTrain:\tMean loss:", meanTloss,
                  "\tBCE:", meanRloss, "lat:", meanLloss)

            ## Eval ##
            if X_eval is not None and Y_eval is not None:
                print("\t\tEval:", end="\r")

                losses, dicEvals[epoch] = self.epoch_eval(
                    evaluate_generator, epoch=epoch, SMILES_eval=SMILES_eval, eval_scheme=eval_scheme)

                dicTrain["validation_loss"]["recon"].append(
                    losses["meanRloss"])
                dicTrain["validation_loss"]["lat"].append(losses["meanLloss"])
                dicTrain["validation_loss"]["discr"].append(
                    0.5*losses["meanDzloss"]+losses["meanDploss"]*0.5)
                dicTrain["validation_loss"]["total"].append(
                    losses["meanTloss"])

                print("\t\tEval: \tMean loss:", losses["meanTloss"], "\tBCE:", losses["meanRloss"], "lat:",
                      losses["meanLloss"], "discrZ:", losses["meanDzloss"], "discrP:", losses["meanDploss"])

                if "reconstruction" in dicEvals[epoch]:
                    print("\t\t\tmean char reconstruction:\t",
                          dicEvals[epoch]["reconstruction"][0], "%")
                    print("\t\t\ttotal valid reconstructed:\t",
                          dicEvals[epoch]["reconstruction"][1], "%")

            autoEncodScheduler.step()
            # generatorScheduler.step()
            # decoderScheduler.step()
            discrimScheduler.step()

            print("")

            # Checkpoint saving is handled by the checkpointSave metric callback

        return dicTrain, dicEvals

    def reconstructLatent(self, latentVectors, maxLen=100, device="cuda"):
        # Initial values
        h = None
        w = torch.tensor(self.notation.startInt,
                         device=device).repeat(self.batchSize)
        x = torch.tensor([self.notation.padInt],
                         device=device).repeat(self.batchSize, 100)
        x[:, 0] = self.notation.startInt

        for i in range(100):

            pred, h = self.modelDecoder(
                latentVectors, w.unsqueeze(-1), h_0=h, unrolled=True)

            exp_preds = torch.exp(torch.log(pred.detach()[:, -1, :]) / 0.5)
            y = exp_preds / torch.sum(exp_preds, dim=-1, keepdim=True)

            w = torch.multinomial(y, 1)[:, 0]
            x[:, i] = w

        return x.tolist()
