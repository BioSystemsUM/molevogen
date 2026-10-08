from molevogen.deepmolgen.torcha.base_model import baseModel

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import one_hot
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset


from rdkit import rdBase

rdBase.DisableLog("rdApp.error")


class torchAE(baseModel):
    def __init__(self, latentSize=64, **kwargs):
        super(torchAE, self).__init__(**kwargs)
        self.latentSize = latentSize

    class encoder(nn.Module):
        def __init__(self, batchSize, strLength, notation, latentSize):
            super(torchAE.encoder, self).__init__()
            self.strLength = strLength
            self.notation = notation
            self.charSetLength = notation.charSetLength
            self.batchSize = batchSize
            self.latentSize = latentSize

        def forward(self, x):
            raise NotImplementedError

    class decoder(nn.Module):
        def __init__(self, batchSize, strLength, notation, latentSize):
            super(torchAE.decoder, self).__init__()
            self.strLength = strLength
            self.notation = notation
            self.charSetLength = notation.charSetLength
            self.batchSize = batchSize
            self.latentSize = latentSize

        def forward(self, z, target=None, teacher=False):
            raise NotImplementedError

    def createModel(self, modelDir=None, justDecoder=False):
        import json
        from pathlib import Path

        def _state_and_meta_paths(pth_str):
            p = Path(pth_str)
            base = p.with_suffix("")
            return base.with_suffix(".state.pt"), base.with_suffix(".meta.json")

        if isinstance(modelDir, str):
            encodDir = modelDir.split("TORCH")[0] + "TORCH_enc" + modelDir.split("TORCH")[-1]
            decodDir = modelDir.split("TORCH")[0] + "TORCH_dec" + modelDir.split("TORCH")[-1]

            # Prefer new state_dict+meta format if present
            enc_state, enc_meta = _state_and_meta_paths(encodDir)
            dec_state, dec_meta = _state_and_meta_paths(decodDir)

            if justDecoder:
                if dec_state.exists() and dec_meta.exists():
                    with open(dec_meta, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    # build decoder with saved vocab size
                    self.notation.charToInt = meta["charToInt"]
                    self.modelDecoder = self.decoder(
                        self.batchSize, self.strLength, self.notation, self.latentSize
                    )
                    self.modelDecoder.load_state_dict(torch.load(dec_state, map_location="cpu"))
                    self.validate_decoder_vocab_strict()
                    return
                else:
                    self.modelDecoder = torch.load(decodDir)
                    self.validate_decoder_vocab_strict()
                    return

            # Full model: try to load both encoder and decoder in state/meta form
            if (
                enc_state.exists()
                and enc_meta.exists()
                and dec_state.exists()
                and dec_meta.exists()
            ):
                with open(dec_meta, "r", encoding="utf-8") as f:
                    dec_meta_d = json.load(f)
                # assume notation info consistent between encoder/decoder
                self.notation.charToInt = dec_meta_d["charToInt"]
                self.modelEncoder = self.encoder(
                    self.batchSize, self.strLength, self.notation, self.latentSize
                )
                self.modelDecoder = self.decoder(
                    self.batchSize, self.strLength, self.notation, self.latentSize
                )
                self.modelEncoder.load_state_dict(torch.load(enc_state, map_location="cpu"))
                self.modelDecoder.load_state_dict(torch.load(dec_state, map_location="cpu"))
                self.validate_decoder_vocab_strict()
            else:
                self.modelEncoder = torch.load(encodDir)
                self.modelDecoder = torch.load(decodDir)
                self.validate_decoder_vocab_strict()

        elif isinstance(modelDir, list):
            enc_path, dec_path = modelDir[0], modelDir[1]
            enc_state, enc_meta = _state_and_meta_paths(enc_path)
            dec_state, dec_meta = _state_and_meta_paths(dec_path)

            # Detect state_dict format: path itself is .state.pt or companion files exist
            use_state = (str(enc_path).endswith(".state.pt") or enc_state.exists()) and (
                str(dec_path).endswith(".state.pt") or dec_state.exists()
            )
            # If the path IS the .state.pt, adjust to find companion .meta.json
            if str(enc_path).endswith(".state.pt"):
                enc_state = Path(enc_path)
                enc_meta = Path(str(enc_path).replace(".state.pt", ".meta.json"))
            if str(dec_path).endswith(".state.pt"):
                dec_state = Path(dec_path)
                dec_meta = Path(str(dec_path).replace(".state.pt", ".meta.json"))

            if justDecoder:
                if use_state and dec_state.exists() and dec_meta.exists():
                    with open(dec_meta, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    self.notation.charToInt = meta["charToInt"]
                    self.modelDecoder = self.decoder(
                        self.batchSize, self.strLength, self.notation, self.latentSize
                    )
                    self.modelDecoder.load_state_dict(torch.load(dec_state, map_location="cpu"))
                    self.validate_decoder_vocab_strict()
                else:
                    self.modelDecoder = torch.load(dec_path)
                    self.validate_decoder_vocab_strict()
                return

            if (
                use_state
                and enc_state.exists()
                and enc_meta.exists()
                and dec_state.exists()
                and dec_meta.exists()
            ):
                with open(dec_meta, "r", encoding="utf-8") as f:
                    dec_meta_d = json.load(f)
                self.notation.charToInt = dec_meta_d["charToInt"]
                self.modelEncoder = self.encoder(
                    self.batchSize, self.strLength, self.notation, self.latentSize
                )
                self.modelDecoder = self.decoder(
                    self.batchSize, self.strLength, self.notation, self.latentSize
                )
                self.modelEncoder.load_state_dict(torch.load(enc_state, map_location="cpu"))
                self.modelDecoder.load_state_dict(torch.load(dec_state, map_location="cpu"))
                self.validate_decoder_vocab_strict()
            else:
                self.modelEncoder = torch.load(enc_path)
                self.modelDecoder = torch.load(dec_path)
                self.validate_decoder_vocab_strict()

        elif modelDir is None:
            self.modelEncoder = self.encoder(
                self.batchSize, self.strLength, self.notation, self.latentSize
            )
            self.modelDecoder = self.decoder(
                self.batchSize, self.strLength, self.notation, self.latentSize
            )

        else:
            raise ValueError("Invalid modelDir provided")

        # Strict sanity-check: ensure decoder output dim matches current notation vocab size.
        # Use the strict validator so loading incompatible decoders fails with a clear error.
        self.validate_decoder_vocab_strict()

    def getModel(self):
        return self.modelEncoder, self.modelDecoder

    def saveModel(self, modelDir, epoch=None, subdir="epoch_checkpoints"):
        from pathlib import Path
        import json

        # If epoch is provided, save in subfolder
        if epoch is not None:
            base_dir = (
                Path(modelDir).parent if isinstance(modelDir, str) else Path(modelDir[0]).parent
            )
            # store epoched checkpoints under an `epoch_checkpoints/` folder
            epoch_dir = base_dir / subdir / f"epoch_{epoch}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            if isinstance(modelDir, str):
                encodDir = epoch_dir / (
                    Path(
                        modelDir.split("TORCH")[0] + "TORCH_enc" + modelDir.split("TORCH")[-1]
                    ).name
                )
                decodDir = epoch_dir / (
                    Path(
                        modelDir.split("TORCH")[0] + "TORCH_dec" + modelDir.split("TORCH")[-1]
                    ).name
                )
            else:
                encodDir = epoch_dir / Path(modelDir[0]).name
                decodDir = epoch_dir / Path(modelDir[1]).name
        else:
            if isinstance(modelDir, str):
                encodDir = modelDir.split("TORCH")[0] + "TORCH_enc" + modelDir.split("TORCH")[-1]
                decodDir = modelDir.split("TORCH")[0] + "TORCH_dec" + modelDir.split("TORCH")[-1]
            else:
                encodDir = modelDir[0]
                decodDir = modelDir[1]

        def _write_state_and_meta(module, target_path):
            base = Path(target_path).with_suffix("")
            state_path = base.with_suffix(".state.pt")
            meta_path = base.with_suffix(".meta.json")
            torch.save(module.state_dict(), state_path)
            meta = {
                "charToInt": self.notation.charToInt,
                "intToChar": self.notation.intToChar,
                "charSetLength": self.notation.charSetLength,
                "startToken": getattr(self.notation, "startToken", None),
                "endToken": getattr(self.notation, "endToken", None),
                "padToken": getattr(self.notation, "padToken", None),
                "notation": self.notation.__class__.__name__,
            }
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f)

        _write_state_and_meta(self.modelEncoder, encodDir)
        _write_state_and_meta(self.modelDecoder, decodDir)

    def inputPrep(self, listStrings):
        return torch.from_numpy(self.notation.toOneHot(listStrings))[:, :-1, :]

    def targetPrep(self, listStrings):
        return torch.from_numpy(self.notation.toOneHot(listStrings))[:, 1:, :]

    def epoch_train(self, training_generator, autoEncodOptimizer, epoch=0):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.train()
        self.modelDecoder.train()

        b, sumTloss = [0] * 2
        for batch in training_generator:
            autoEncodOptimizer.zero_grad()

            X = batch[0].to(device)
            Y = batch[1].to(device)

            # Encoding
            z = self.modelEncoder(X)

            # Decoding
            recon_x = self.modelDecoder(z, X)

            # Reconstruction loss
            loss = -(Y * torch.log(torch.clamp(recon_x, 1e-9, 1 - 1e-9))).sum(dim=2).mean()
            sumTloss += loss.detach().item()

            loss.backward()

            nn.utils.clip_grad_norm_(self.modelEncoder.parameters(), 0.5)
            nn.utils.clip_grad_norm_(self.modelDecoder.parameters(), 0.5)

            autoEncodOptimizer.step()

            print(" " * 100, end="\r")
            print(
                "\t\tBatch:",
                b,
                b + self.batchSize,
                "\tLoss:",
                np.round(loss.item(), 3),
                " " * 20,
                end="\r",
            )
            b += self.batchSize

        autoEncodOptimizer.zero_grad()
        del loss, recon_x, z, X, Y
        torch.cuda.empty_cache()

        meanTloss = np.round(sumTloss / np.ceil(b / self.batchSize), 3)

        return meanTloss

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

        b, sumTloss = [0] * 2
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
                recon_x = self.modelDecoder(z, target=X)

                self.batchSize = tempBatchSize
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

            else:
                z = self.modelEncoder(X)
                recon_x = self.modelDecoder(z, X)

            loss = -(Y * torch.log(torch.clamp(recon_x, 1e-9, 1 - 1e-9))).sum(dim=2).mean()
            sumTloss += loss.item()

            del loss, recon_x
            torch.cuda.empty_cache()

        del X, Y
        torch.cuda.empty_cache()

        losses["meanTloss"] = np.round(sumTloss / np.ceil(b / self.batchSize), 3)
        self.lastValLoss = float(losses["meanTloss"])

        for extraMetric in eval_scheme:
            metricResults[extraMetric.name()] = extraMetric.eval(
                epoch, self, SMILES_eval, isFinalEpoch=isFinalEpoch
            )

        return losses, metricResults

    def train(self, X_train, Y_train, X_eval=None, Y_eval=None, SMILES_eval=""):

        eval_scheme = self.config["trainConfigs"]["metrics"]
        learn_rate = self.config["trainConfigs"]["learn_rate"]
        epochs = self.config["trainConfigs"]["epochs"]

        if (
            torch.cuda.is_available()
            and self.modelEncoder is not None
            and self.modelDecoder is not None
        ):
            # Enable multi-GPU if configured
            if self.config.get("use_multi_gpu", False):
                gpu_ids = self.config.get("gpu_ids", None)
                if gpu_ids and len(gpu_ids) > 0:
                    # When CUDA_VISIBLE_DEVICES is set, PyTorch renumbers GPUs to [0, 1, 2...]
                    num_gpus = len(gpu_ids)
                    remapped_ids = list(range(num_gpus))
                    print(
                        f"Using multi-GPU training with {num_gpus} GPUs (original IDs: {gpu_ids}, remapped: {remapped_ids})"
                    )
                    self.modelEncoder = self.modelEncoder.cuda()
                    self.modelDecoder = self.modelDecoder.cuda()
                    self.modelEncoder = torch.nn.DataParallel(
                        self.modelEncoder, device_ids=remapped_ids
                    )
                    self.modelDecoder = torch.nn.DataParallel(
                        self.modelDecoder, device_ids=remapped_ids
                    )
                else:
                    self.modelEncoder.cuda()
                    self.modelDecoder.cuda()
            else:
                # Single GPU mode
                self.modelEncoder.cuda()
                self.modelDecoder.cuda()

        # Data loaders
        training_generator = DataLoader(
            TensorDataset(X_train, Y_train), batch_size=self.batchSize, shuffle=True, drop_last=True
        )
        if X_eval is not None and Y_eval is not None:
            evaluate_generator = DataLoader(
                TensorDataset(X_eval, Y_eval), batch_size=self.batchSize, shuffle=False
            )

        # Optimizers
        autoEncodOptimizer = optim.Adam(
            list(self.modelEncoder.parameters()) + list(self.modelDecoder.parameters()),
            lr=learn_rate,
        )

        # Results
        dicTrain = {"validation_loss": {"total": []}, "training_loss": {"total": []}}

        dicEvals = {epoc: {} for epoc in range(1, epochs + 1)}

        for epoch in range(1, epochs + 1):
            print("\tEpoch: ", epoch, "/", epochs, sep="", end="\n")

            ## Train ##
            meanTloss = self.epoch_train(training_generator, autoEncodOptimizer, epoch=epoch)

            dicTrain["training_loss"]["total"].append(meanTloss)

            print("\n\t\tTrain:\tMean loss:", meanTloss)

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

                dicTrain["validation_loss"]["total"].append(losses["meanTloss"])

                print("\t\tEval: \tMean loss:", losses["meanTloss"])

            print("")

            # Checkpoint saving is handled by the checkpointSave metric callback

        return dicTrain, dicEvals

    def samplePrior(self, device="cuda"):
        # Create random latent point
        return torch.randn(self.batchSize, self.latentSize, device=device).to(device)

    def reconstructMols(self, data):
        return self.perturbMols(data, stds=[0.0])[0.0]

    def perturbMols(self, data, noise=False, stds=None):

        if not isinstance(data, DataLoader):
            data = DataLoader(TensorDataset(data), batch_size=self.batchSize)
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
                X = batch[0].to(device)

                if X.shape[0] != self.batchSize:
                    tempBatchSize = self.batchSize
                    self.batchSize = X.shape[0]
                    self.modelEncoder.batchSize = self.batchSize
                    self.modelDecoder.batchSize = self.batchSize
                    revertBatch = True

                if noise:
                    z = torch.zeros(self.batchSize, self.latentSize).to(device)
                else:
                    z = self.mols2latent(X)

                z_samp = (
                    z
                    + torch.from_numpy(
                        np.random.normal(loc=0.0, scale=std, size=(self.batchSize, self.latentSize))
                    ).to(device)
                ).float()

                generSMILES[std].extend(self.generateMols(latents=z_samp))

                if revertBatch:
                    revertBatch = False
                    self.batchSize = tempBatchSize
                    self.modelEncoder.batchSize = self.batchSize
                    self.modelDecoder.batchSize = self.batchSize

                b += self.batchSize

        return generSMILES

    def generateMols(self, quantity=0, outFile="", latents=None, temperature=1.0):

        self.modelEncoder.eval()
        self.modelDecoder.eval()

        if outFile:
            with open(outFile, "w", encoding="utf-8") as f:
                pass  # Empty file

        if latents is not None:
            quantity = len(latents)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        generMol = []

        with torch.no_grad():
            b = 0
            while b < quantity:
                tempBatchSize = self.batchSize
                revertBatch = False

                if latents is not None:
                    z_samp = latents[b : b + self.batchSize].to(device)

                    if z_samp.shape[0] != self.batchSize:
                        tempBatchSize = self.batchSize
                        self.batchSize = z_samp.shape[0]
                        self.modelEncoder.batchSize = self.batchSize
                        self.modelDecoder.batchSize = self.batchSize
                        revertBatch = True
                    else:
                        revertBatch = False

                else:
                    z_samp = self.samplePrior(device)
                    revertBatch = False

                batchMol = self.reconstructLatent(z_samp, temperature=temperature)
                batchMol = self.notation.fromIntVector(batchMol)  # Clean strings returned

                generMol.extend(batchMol)
                b += len(z_samp)

                if revertBatch:
                    self.batchSize = tempBatchSize
                    self.modelEncoder.batchSize = self.batchSize
                    self.modelDecoder.batchSize = self.batchSize

        if outFile:
            with open(outFile, "a", encoding="utf-8") as f:
                for mol in generMol:
                    if len(mol) > 2:
                        f.write(mol + "\n")

        return generMol

    def reconstructLatent(self, latentVectors, maxLen=-1, temperature=1.0, device="cuda"):
        if maxLen < 0:
            maxLen = self.strLength

        h = None
        w = torch.tensor(self.notation.startInt, device="cuda").repeat(self.batchSize)
        x = torch.tensor([self.notation.padInt], device="cuda").repeat(self.batchSize, maxLen)
        x[:, 0] = self.notation.startInt
        for i in range(maxLen):
            w = one_hot(w, self.notation.charSetLength).float()  # pylint: disable=not-callable

            pred, h = self.modelDecoder(latentVectors, w.unsqueeze(1), lstm_0=h, unrolled=True)

            exp_preds = torch.exp(torch.log(pred.detach()[:, -1, :]) / temperature)
            y = exp_preds / torch.sum(exp_preds, dim=-1, keepdim=True)

            w = torch.multinomial(y, 1)[:, 0]
            x[:, i] = w

        return x.tolist()

    def latent2smiles(self, c, temperature=1.0):
        if c.shape[0] != self.batchSize:
            tempBatchSize = self.batchSize
            self.batchSize = c.shape[0]
            self.modelDecoder.batchSize = self.batchSize

            c = torch.from_numpy(c).float()
            listMols = self.generateMols(latents=c, temperature=temperature)
            self.batchSize = tempBatchSize
            self.modelDecoder.batchSize = self.batchSize

        else:
            c = torch.from_numpy(c).float()
            listMols = self.generateMols(latents=c, temperature=temperature)

        return self.notation.toSMILES(listMols)

    def mols2latent(self, data):
        return self.modelEncoder(data)
