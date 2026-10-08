from molevogen.deepmolgen import representations as molReps
import torch.nn as nn

from typing import Any, Optional, cast


from rdkit import rdBase

rdBase.DisableLog("rdApp.error")


class baseModel(nn.Module):  # Explicitly inherit from nn.Module
    def __init__(self, batchSize: int, notation: molReps.baseNotation, strLength: int, configs):
        super(baseModel, self).__init__()
        self.batchSize = batchSize
        self.notation = notation
        self.strLength = strLength
        self.config = configs
        self.charToInt = self.notation.charToInt
        self.charSetLength = self.notation.charSetLength
        self.model: Optional[nn.Module] = None
        self.modelEncoder: Any = None
        self.modelDecoder: Any = None
        self.latentSize: int = 16  # Default value, subclasses should override
        self.lastValLoss: Optional[float] = None  # set by epoch_eval; read by checkpointSave

    def getShape(self):
        return self.batchSize, self.strLength, self.charSetLength

    def createModel(self, modelDir=""):
        raise NotImplementedError

    def getModel(self):
        return self.model

    def validate_decoder_vocab(self):
        """Sanity-check decoder output dimensionality matches notation vocab size.

        Runs a tiny forward pass with zeros through the decoder to inspect the last
        dimension (vocab dimension). Raises a ValueError with actionable message
        if sizes mismatch. This helps catch cases where a saved decoder was
        built with a different vocabulary size than the current notation.
        """
        if not hasattr(self, "modelDecoder") or self.modelDecoder is None:
            return

        # Create a small dummy latent batch
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            latent = torch.zeros((1, getattr(self, "latentSize", 16))).to(device)

            if not callable(self.modelDecoder):
                raise TypeError(f"modelDecoder is not callable (type={type(self.modelDecoder)})")

            if hasattr(self.modelDecoder, "eval"):
                self.modelDecoder.eval()

            with torch.no_grad():
                # Different decoders expect different call signatures. Try several common ones.
                out = None
                try:
                    out = self.modelDecoder(latent, target=None)
                except TypeError:
                    try:
                        out = self.modelDecoder(latent)
                    except Exception:
                        # Some decoders require additional args; skip strict check in that case
                        out = None

                if out is not None:
                    # Output is expected to be (batch, seq_len, vocab)
                    if hasattr(out, "shape"):
                        out_t = cast(Any, out)
                        vocab_dim = out_t.shape[-1]
                        if vocab_dim != self.notation.charSetLength:
                            raise ValueError(
                                f"Decoder output vocab size ({vocab_dim}) does not match notation.charSetLength ({self.notation.charSetLength}).\n"
                                "This often happens when loading a saved decoder trained with a different vocabulary.\n"
                                "Recommended fixes: (1) Rebuild decoder with current notation and load state_dict, or (2) ensure the notation used at load time matches the model's original vocabulary."
                            )
        except Exception:
            # Do not fail hard on validation; just emit a warning.
            import warnings

            warnings.warn(
                "Could not fully validate decoder vocab size; model may still be incompatible."
            )

    def validate_decoder_vocab_strict(self):
        """Strict validation of decoder output dimensionality.

        This method performs the same runtime forward-pass inspection as
        `validate_decoder_vocab` but is strict: any failure or mismatch
        raises an exception (ValueError or RuntimeError). Use this when
        loading a model where we must ensure the decoder and notation are
        exactly compatible.
        """
        if not hasattr(self, "modelDecoder") or self.modelDecoder is None:
            raise ValueError("No modelDecoder available for strict validation")

        import torch

        # Detect actual device from the decoder's parameters rather than assuming CUDA
        try:
            device = next(self.modelDecoder.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Tiny latent vector for a forward pass
        latent = torch.zeros((1, getattr(self, "latentSize", 16))).to(device)

        if not callable(self.modelDecoder):
            raise TypeError(f"modelDecoder is not callable (type={type(self.modelDecoder)})")

        if hasattr(self.modelDecoder, "eval"):
            self.modelDecoder.eval()

        # Temporarily set batchSize=1 for decoders that hardcode it in reshape
        orig_batch_size = getattr(self.modelDecoder, "batchSize", None)
        if orig_batch_size is not None:
            self.modelDecoder.batchSize = 1

        with torch.no_grad():
            out = None
            # Build a dummy target in case the decoder needs teacher-forcing input.
            # Shape: (1, strLength) filled with padding index (or 0).
            str_len = getattr(self, "strLength", 64)
            dummy_target = torch.zeros((1, str_len), dtype=torch.long, device=device)

            # Try common call signatures; if none work, raise
            try:
                out = self.modelDecoder(latent, target=dummy_target)
            except TypeError:
                try:
                    out = self.modelDecoder(latent, target=None)
                except TypeError:
                    try:
                        out = self.modelDecoder(latent)
                    except Exception as e:
                        raise RuntimeError(f"Decoder forward failed during strict validation: {e}")

            if out is None or not hasattr(out, "shape"):
                raise RuntimeError(
                    "Decoder forward returned non-tensor or no output; cannot validate strictly"
                )

            out_t = cast(Any, out)
            vocab_dim = out_t.shape[-1]
            if vocab_dim != self.notation.charSetLength:
                raise ValueError(
                    f"Decoder output vocab size ({vocab_dim}) does not match notation.charSetLength ({self.notation.charSetLength}).\n"
                    "This indicates the decoder was built for a different vocabulary.\n"
                    "Fixes: (1) rebuild the decoder with the saved notation and load state_dict, or (2) load the original notation mapping used at training time."
                )

        # Restore original batchSize
        if orig_batch_size is not None:
            self.modelDecoder.batchSize = orig_batch_size

    def saveModel(self, modelDir, epoch=None, subdir="epoch_checkpoints"):
        raise NotImplementedError

    def inputPrep(self, listStrings):
        raise NotImplementedError

    def targetPrep(self, listStrings):
        raise NotImplementedError

    def train(self, X_train, Y_train, epocs, initialEpoch=0, optim=""):
        raise NotImplementedError

    def generateMols(self, quantity, outFile, **kwargs):
        raise NotImplementedError
