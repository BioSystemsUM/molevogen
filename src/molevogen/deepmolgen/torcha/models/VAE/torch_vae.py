from molevogen.deepmolgen.representations import smUtils
import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data.dataloader
from torch.utils.data import DataLoader, TensorDataset

import random

from rdkit import rdBase

rdBase.DisableLog("rdApp.error")


try:
    from ..AE.torch_ae import torchAE

except ImportError:
    from molevogen.deepmolgen.torcha.models.AE.torch_ae import torchAE


class torchVAE(torchAE):
    def __init__(self, latentSize=196, **kwargs):
        super(torchVAE, self).__init__(latentSize=latentSize, **kwargs)

    class encoder(torchAE.encoder):
        def __init__(self, *args):
            super(torchVAE.encoder, self).__init__(*args)

        def forward(self, x):
            raise NotImplementedError

    class decoder(torchAE.decoder):
        def __init__(self, *args):
            super(torchVAE.decoder, self).__init__(*args)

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

            enc_state, enc_meta = _state_and_meta_paths(encodDir)
            dec_state, dec_meta = _state_and_meta_paths(decodDir)

            if justDecoder:
                if dec_state.exists() and dec_meta.exists():
                    with open(dec_meta, "r", encoding="utf-8") as f:
                        meta = json.load(f)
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

            if (
                enc_state.exists()
                and enc_meta.exists()
                and dec_state.exists()
                and dec_meta.exists()
            ):
                with open(enc_meta, "r", encoding="utf-8") as f:
                    enc_meta_d = json.load(f)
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
                self.modelEncoder = torch.load(encodDir)
                self.modelDecoder = torch.load(decodDir)
                self.validate_decoder_vocab_strict()

        elif isinstance(modelDir, list):
            enc_path, dec_path = modelDir[0], modelDir[1]
            enc_state, enc_meta = _state_and_meta_paths(enc_path)
            dec_state, dec_meta = _state_and_meta_paths(dec_path)

            use_state = (str(enc_path).endswith(".state.pt") or enc_state.exists()) and (
                str(dec_path).endswith(".state.pt") or dec_state.exists()
            )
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
                self.modelEncoder = torch.load(enc_path, weights_only=False)
                self.modelDecoder = torch.load(dec_path, weights_only=False)

        elif modelDir is None:
            self.modelEncoder = self.encoder(
                self.batchSize, self.strLength, self.notation, self.latentSize
            )
            self.modelDecoder = self.decoder(
                self.batchSize, self.strLength, self.notation, self.latentSize
            )

        else:
            raise ValueError("Invalid modelDir provided")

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
        return torch.from_numpy(self.notation.toOneHot(listStrings))

    def targetPrep(self, listStrings):
        return self.inputPrep(listStrings)

    def epoch_train(
        self,
        training_generator,
        encoderOptimizer,
        decoderOptimizer,
        epoch=0,
        kl_anneal=True,
        teacher_force=False,
    ):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modelEncoder.train()
        self.modelDecoder.train()

        if teacher_force:
            tf_anneal = smUtils.inverse_sigmoid(epoch)
            print("\t\t\t\t\t\t\t\t\t\t\t\t\t\t\ttf_anneal:", np.round(tf_anneal, 3), end="\r")

        else:
            tf_anneal = -1  # No tf

        if kl_anneal:
            kl_anneal = smUtils.sigmoid(epoch)
        else:
            kl_anneal = 0.5

        free_bits = self.config["trainConfigs"].get("free_bits", 0.0)
        word_dropout = self.config["trainConfigs"].get("word_dropout", 0.0)

        b, sumRloss, sumKloss, sumTloss = [0] * 4
        n_batches = len(training_generator)
        print_every = max(1, n_batches // 20)
        for batch in training_generator:
            encoderOptimizer.zero_grad()
            decoderOptimizer.zero_grad()

            X = batch[0].to(device)
            Y = batch[1].to(device)

            # Encoding
            z, mu, logvar = self.modelEncoder(X)

            # Word dropout: randomly zero-out decoder input tokens to force z usage
            # (Bowman et al. 2016 — "Generating Sentences from a Continuous Space")
            if word_dropout > 0:
                X_dec = X.clone()
                # For one-hot (B, seq, vocab): zero-out entire token positions
                if X_dec.dim() == 3:
                    mask = torch.rand(X_dec.size(0), X_dec.size(1), 1, device=device) < word_dropout
                    X_dec = X_dec.masked_fill(mask, 0.0)
                # For integer indices (B, seq): replace with padInt
                elif X_dec.dim() == 2:
                    mask = torch.rand_like(X_dec.float()) < word_dropout
                    X_dec = X_dec.masked_fill(mask, self.notation.padInt)
            else:
                X_dec = X

            # Decoding
            if random.random() < tf_anneal:
                recon_x = self.modelDecoder(z, target=Y, teacher=True)  # Teacher forcing
            else:
                recon_x = self.modelDecoder(z, target=X_dec)

            # Reconstruction loss
            loss = -(Y * torch.log(torch.clamp(recon_x, 1e-9, 1 - 1e-9))).sum(dim=2).mean()
            sumRloss += loss.detach().item()
            bceLoss = str(np.round(loss.detach().item(), 4))

            # Kullback–Leibler divergence loss
            if free_bits > 0:
                kld_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)
                KLD = kld_per_dim.clamp(min=free_bits).mean() * kl_anneal
            else:
                KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()) * kl_anneal
            sumKloss += KLD.detach().item() / kl_anneal
            kldLoss = str(np.round(KLD.detach().item(), 4))

            # Total loss
            loss = loss.to(device) + KLD
            sumTloss += loss.detach().item()

            loss.backward()

            nn.utils.clip_grad_norm_(self.modelEncoder.parameters(), 0.5)
            nn.utils.clip_grad_norm_(self.modelDecoder.parameters(), 0.5)

            encoderOptimizer.step()
            decoderOptimizer.step()

            b += self.batchSize
            batch_num = b // self.batchSize
            if batch_num % print_every == 0 or batch_num == n_batches:
                pct = 100.0 * batch_num / n_batches
                print(
                    f"\t\t  [{batch_num}/{n_batches} {pct:.0f}%]  loss={np.round(loss.item(), 4)}  recon={bceLoss}  KLD={kldLoss}  β={np.round(kl_anneal, 3)}",
                    end="\r",
                )

        encoderOptimizer.zero_grad()
        decoderOptimizer.zero_grad()
        del loss, KLD, recon_x, z, mu, logvar, X, Y, batch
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

            X = batch[0].to(device)
            Y = batch[1].to(device)

            if X.shape[0] != self.batchSize:
                tempBatchSize = self.batchSize
                self.batchSize = X.shape[0]
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

                mu, logvar = self.modelEncoder(X)
                recon_x = self.modelDecoder(mu, target=X)

                self.batchSize = tempBatchSize
                self.modelEncoder.batchSize = self.batchSize
                self.modelDecoder.batchSize = self.batchSize

            else:
                mu, logvar = self.modelEncoder(X)
                recon_x = self.modelDecoder(mu, target=X)

            loss = -(Y * torch.log(torch.clamp(recon_x, 1e-9, 1 - 1e-9))).sum(dim=2).mean()
            sumRloss += loss.item()

            KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            sumKloss += KLD.item()

            loss = loss.to(device) + KLD
            sumTloss += loss.item()

            del loss, KLD, recon_x, mu, logvar
            torch.cuda.empty_cache()

        del X, Y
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
        teacher_force = self.config["trainConfigs"]["teacher"]
        eval_scheme = self.config["trainConfigs"]["metrics"]
        learn_rate = self.config["trainConfigs"]["learn_rate"]
        kl_anneal = self.config["trainConfigs"]["latAnneal"]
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
                    # So we use remapped indices for DataParallel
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
        encoderOptimizer = optim.Adam(self.modelEncoder.parameters(), lr=learn_rate)
        decoderOptimizer = optim.Adam(self.modelDecoder.parameters(), lr=learn_rate)

        # LR warmup: ramp from learn_rate/10 to learn_rate over warmup_epochs
        warmup_epochs = self.config["trainConfigs"].get("warmup_epochs", 0)
        if warmup_epochs > 0:
            enc_warmup = torch.optim.lr_scheduler.LinearLR(
                encoderOptimizer, start_factor=0.1, total_iters=warmup_epochs
            )
            dec_warmup = torch.optim.lr_scheduler.LinearLR(
                decoderOptimizer, start_factor=0.1, total_iters=warmup_epochs
            )
        else:
            enc_warmup = None
            dec_warmup = None

        # Results
        dicTrain = {
            "validation_loss": {"total": [], "recon": [], "KLD": []},
            "training_loss": {"total": [], "recon": [], "KLD": []},
        }

        dicEvals = {epoc: {} for epoc in range(1, epochs + 1)}

        for epoch in range(1, epochs + 1):
            print(f"\tEpoch {epoch}/{epochs}")
            t_epoch = time.perf_counter()

            ## Train ##
            meanRloss, meanKloss, meanTloss = self.epoch_train(
                training_generator,
                encoderOptimizer,
                decoderOptimizer,
                epoch=epoch,
                kl_anneal=kl_anneal,
                teacher_force=teacher_force,
            )

            dicTrain["training_loss"]["recon"].append(meanRloss)
            dicTrain["training_loss"]["KLD"].append(meanKloss)
            dicTrain["training_loss"]["total"].append(meanTloss)

            lr = encoderOptimizer.param_groups[0]["lr"]
            beta = np.round(smUtils.sigmoid(epoch), 3)
            t_train = time.perf_counter() - t_epoch
            print(
                f"\n\t\tTrain:  loss={meanTloss}  recon={meanRloss}  KLD={meanKloss} (β={beta})  lr={lr:.2e}  [{t_train:.0f}s]"
            )

            ## Eval ##
            if X_eval is not None and Y_eval is not None:
                print("\t\tEval:", end="\r")

                t_eval = time.perf_counter()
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

                t_eval = time.perf_counter() - t_eval
                print(
                    f"\t\tEval:   loss={losses['meanTloss']}  recon={losses['meanRloss']}  KLD={losses['meanKloss']}  [{t_eval:.0f}s]"
                )

            # Step LR warmup schedulers
            if enc_warmup is not None and dec_warmup is not None:
                enc_warmup.step()
                dec_warmup.step()

            print("")

        return dicTrain, dicEvals

    def mols2latent(self, data):
        return self.modelEncoder(data)[0]
