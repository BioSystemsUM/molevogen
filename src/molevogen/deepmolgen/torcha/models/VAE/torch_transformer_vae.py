import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import rdBase

rdBase.DisableLog("rdApp.error")

try:
    from .torch_vae import torchVAE
except ImportError:
    from molevogen.deepmolgen.torcha.models.VAE.torch_vae import torchVAE


class torchTransformerVAE(torchVAE):
    """Transformer-based Variational Autoencoder for molecular generation.

    Uses a TransformerEncoder for encoding SMILES token sequences into a
    latent space (mu, logvar) and a TransformerDecoder for autoregressive
    reconstruction of token sequences conditioned on the latent vector.

    Inherits from torchVAE: KL divergence loss, reparameterization trick,
    teacher forcing annealing, and all save/load/train infrastructure.
    """

    modelEncoder: "torchTransformerVAE.encoder"  # type: ignore[assignment]
    modelDecoder: "torchTransformerVAE.decoder"  # type: ignore[assignment]

    def __init__(
        self,
        latentSize=128,
        d_model=256,
        nhead=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        **kwargs,
    ):
        # Store transformer hyperparams before super().__init__ so they're
        # available when encoder/decoder are instantiated in createModel
        configs = kwargs.get("configs", {}) or {}
        train_configs = configs.get("trainConfigs", {}) or {}
        n_memory_tokens = train_configs.get("n_memory_tokens", 1)
        self._transformer_hparams = {
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "n_memory_tokens": n_memory_tokens,
        }
        super(torchTransformerVAE, self).__init__(latentSize=latentSize, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        z = self.modelEncoder(x)
        if self.training:
            z = z[0]  # take z from (z, mu, logvar)
        else:
            z = z[0]  # take mu from (mu, logvar)
        return self.modelDecoder(z, target=x)

    # ------------------------------------------------------------------
    # Positional encoding (shared helper)
    # ------------------------------------------------------------------
    class PositionalEncoding(nn.Module):
        pe: torch.Tensor

        def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
            super().__init__()
            self.dropout = nn.Dropout(p=dropout)
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0)  # (1, max_len, d_model)
            self.register_buffer("pe", pe)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (batch, seq_len, d_model)
            x = x + self.pe[:, : x.size(1)]
            return self.dropout(x)

    # ------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------
    class encoder(torchVAE.encoder):
        def __init__(
            self,
            batchSize,
            strLength,
            notation,
            latentSize,
            d_model=256,
            nhead=8,
            num_layers=4,
            dim_feedforward=512,
            dropout=0.1,
        ):
            super(torchTransformerVAE.encoder, self).__init__(
                batchSize, strLength, notation, latentSize
            )

            self.d_model = d_model

            # Token embedding
            self.embedding = nn.Embedding(
                self.charSetLength, d_model, padding_idx=self.notation.padInt
            )

            # Positional encoding
            self.pos_enc = torchTransformerVAE.PositionalEncoding(
                d_model, max_len=strLength + 10, dropout=dropout
            )

            # Transformer encoder stack
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

            # Projection to latent space
            self.mu = nn.Linear(d_model, latentSize)
            self.logvar = nn.Linear(d_model, latentSize)

        def forward(self, x):
            # x: (batch, seq_len) integer token indices
            pad_mask = x == self.notation.padInt  # True where pad

            x = self.embedding(x) * math.sqrt(self.d_model)
            x = self.pos_enc(x)

            # Transformer encoder
            x = self.transformer_encoder(x, src_key_padding_mask=pad_mask)

            # Mean-pool over non-pad positions
            mask_expanded = (~pad_mask).unsqueeze(-1).float()  # (B, S, 1)
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)

            mu = self.mu(x)
            logvar = self.logvar(x)

            if self.training:
                z = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)
                return z, mu, logvar
            else:
                return mu, logvar

    # ------------------------------------------------------------------
    # Decoder
    # ------------------------------------------------------------------
    class decoder(torchVAE.decoder):
        def __init__(
            self,
            batchSize,
            strLength,
            notation,
            latentSize,
            d_model=256,
            nhead=8,
            num_layers=4,
            dim_feedforward=512,
            dropout=0.1,
            n_memory_tokens=1,
        ):
            super(torchTransformerVAE.decoder, self).__init__(
                batchSize, strLength, notation, latentSize
            )

            self.d_model = d_model
            self.n_memory_tokens = n_memory_tokens

            # Token embedding (decoder side)
            self.embedding = nn.Embedding(
                self.charSetLength, d_model, padding_idx=self.notation.padInt
            )

            # Positional encoding
            self.pos_enc = torchTransformerVAE.PositionalEncoding(
                d_model, max_len=strLength + 10, dropout=dropout
            )

            # Project latent z → memory tokens for cross-attention
            self.z_to_memory = nn.Linear(latentSize, d_model * n_memory_tokens)

            # Transformer decoder stack
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
            )
            self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

            # Output projection
            self.fc_out = nn.Linear(d_model, self.charSetLength)

        def forward(self, z, target=None, teacher=False):
            # z: (batch, latentSize)
            # target: (batch, seq_len) integer token indices
            # Returns: (batch, seq_len, charSetLength) softmax probabilities
            assert target is not None

            # Build memory from latent vector: (batch, n_memory_tokens, d_model)
            memory = self.z_to_memory(z).view(z.size(0), self.n_memory_tokens, self.d_model)

            # Embed target tokens (must be integer indices).
            # Support both one-hot float (batch, seq, vocab) and integer (batch, seq).
            if target.dim() == 3:
                target = target.argmax(dim=-1)  # one-hot → integer indices
            tgt = self.embedding(target.long()) * math.sqrt(self.d_model)
            tgt = self.pos_enc(tgt)

            # Causal mask to prevent attending to future tokens
            seq_len = tgt.size(1)
            causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=tgt.device)

            # Decode
            out = self.transformer_decoder(tgt, memory, tgt_mask=causal_mask)

            logits = self.fc_out(out)
            return F.softmax(logits, dim=-1)

    # ------------------------------------------------------------------
    # Override createModel to pass transformer hparams to encoder/decoder
    # ------------------------------------------------------------------
    def createModel(self, modelDir=None, justDecoder=False):
        import json
        from pathlib import Path

        hparams = getattr(self, "_transformer_hparams", {})

        def _make_encoder():
            return torchTransformerVAE.encoder(
                self.batchSize,
                self.strLength,
                self.notation,
                self.latentSize,
                d_model=hparams.get("d_model", 256),
                nhead=hparams.get("nhead", 8),
                num_layers=hparams.get("num_encoder_layers", 4),
                dim_feedforward=hparams.get("dim_feedforward", 512),
                dropout=hparams.get("dropout", 0.1),
            )

        def _make_decoder():
            return torchTransformerVAE.decoder(
                self.batchSize,
                self.strLength,
                self.notation,
                self.latentSize,
                d_model=hparams.get("d_model", 256),
                nhead=hparams.get("nhead", 8),
                num_layers=hparams.get("num_decoder_layers", 4),
                dim_feedforward=hparams.get("dim_feedforward", 512),
                dropout=hparams.get("dropout", 0.1),
                n_memory_tokens=hparams.get("n_memory_tokens", 1),
            )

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
                    self.modelDecoder = _make_decoder()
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
                with open(dec_meta, "r", encoding="utf-8") as f:
                    dec_meta_d = json.load(f)
                self.notation.charToInt = dec_meta_d["charToInt"]
                self.modelEncoder = _make_encoder()
                self.modelDecoder = _make_decoder()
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
                    self.modelDecoder = _make_decoder()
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
                self.modelEncoder = _make_encoder()
                self.modelDecoder = _make_decoder()
                self.modelEncoder.load_state_dict(torch.load(enc_state, map_location="cpu"))
                self.modelDecoder.load_state_dict(torch.load(dec_state, map_location="cpu"))
                self.validate_decoder_vocab_strict()
            else:
                self.modelEncoder = torch.load(enc_path, weights_only=False)
                self.modelDecoder = torch.load(dec_path, weights_only=False)

        elif modelDir is None:
            self.modelEncoder = _make_encoder()
            self.modelDecoder = _make_decoder()

        else:
            raise ValueError("Invalid modelDir provided")

    # ------------------------------------------------------------------
    # Data preparation: integer tokens (same as mosesVAE)
    # ------------------------------------------------------------------
    def inputPrep(self, listStrings):
        return torch.from_numpy(self.notation.toIntVector(listStrings)).long()

    def targetPrep(self, listStrings):
        if isinstance(listStrings[0], list):
            paddedList = [mol + [self.notation.padToken] for mol in listStrings]
        else:
            paddedList = [mol + self.notation.padToken for mol in listStrings]

        y = torch.from_numpy(self.notation.toOneHot(paddedList))
        return y[:, 1:, :]

    # ------------------------------------------------------------------
    # Autoregressive generation from latent vectors
    # ------------------------------------------------------------------
    def reconstructLatent(
        self,
        latentVectors: torch.Tensor,
        maxLen: int = -1,
        device: str = "cuda",
        temperature: float = 1.0,
    ) -> list:  # type: ignore[override]
        if maxLen < 0:
            maxLen = self.strLength
        dev = (
            torch.device(device)
            if not isinstance(latentVectors, torch.Tensor)
            else latentVectors.device
        )

        batch_size = latentVectors.size(0)
        dec = self.modelDecoder

        # Ensure eval mode (no dropout) for generation
        dec.eval()

        # Build memory from latent (cached for all steps)
        # Must match decoder.forward(): (B, n_memory_tokens, d_model)
        memory = dec.z_to_memory(latentVectors).view(batch_size, dec.n_memory_tokens, dec.d_model)

        # Start with the start token
        generated = torch.full(
            (batch_size, 1), self.notation.startInt, dtype=torch.long, device=dev
        )
        # Track which sequences are still active (haven't emitted pad/end token)
        active = torch.ones(batch_size, dtype=torch.bool, device=dev)

        for _ in range(maxLen - 1):
            if not active.any():
                break

            # Embed current sequence
            tgt = dec.embedding(generated) * math.sqrt(float(dec.d_model))
            tgt = dec.pos_enc(tgt)

            # Causal mask
            seq_len = tgt.size(1)
            causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=dev)

            # Decode
            out = dec.transformer_decoder(tgt, memory, tgt_mask=causal_mask)

            # Get logits for last position only
            logits = dec.fc_out(out[:, -1, :])

            # Temperature sampling
            exp_preds = torch.exp(
                torch.log(F.softmax(logits, dim=-1).clamp(min=1e-9)) / temperature
            )
            probs = exp_preds / exp_preds.sum(dim=-1, keepdim=True)
            next_token = torch.multinomial(probs, 1)  # (B, 1)

            # Inactive sequences continue to emit padInt
            next_token[~active] = self.notation.padInt

            generated = torch.cat([generated, next_token], dim=1)

            # Mark sequences that just emitted pad or end token as inactive
            emitted = next_token.squeeze(1)
            active = active & (emitted != self.notation.padInt) & (emitted != self.notation.endInt)

        # Pad result to maxLen and return as list of lists
        result = torch.full(
            (batch_size, maxLen), self.notation.padInt, dtype=torch.long, device=dev
        )
        # Skip the leading start token
        out_len = min(generated.size(1) - 1, maxLen)
        result[:, :out_len] = generated[:, 1 : 1 + out_len]
        return result.tolist()

    # ------------------------------------------------------------------
    # Latent encoding (inference)
    # ------------------------------------------------------------------
    def mols2latent(self, data):
        return self.modelEncoder(data)[0]
