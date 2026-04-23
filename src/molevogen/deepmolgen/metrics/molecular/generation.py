from __future__ import annotations

import contextlib
from typing import List, Optional

import numpy as np
import torch
from rdkit import Chem, rdBase

from ..base import baseMetric
from ..utils import cleanGeneratedMol
from ...torcha.base_model import baseModel


rdBase.DisableLog('rdApp.error')


class latentSpaceMetric(baseMetric):
    """
    Analyzes latent space properties for autoencoder models.
    Uses the entire training set (or a deterministic subsample) for latent-space analysis.
    Safe to run between epochs on the same GPU as training.
    """

    def __init__(self, sampleQuantity: int = 1024, epochTrigger: int = 10, finalOnly: bool = False, **kwargs):
        super(latentSpaceMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly

    def eval(self, currentEpoch: int, model: "baseModel", listMolecules: Optional[List] = None, isFinalEpoch: bool = False):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        if not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        return self._eval(currentEpoch, model, listMolecules)

    def _encode_latents_chunked(
        self,
        model,
        seqs,
        batch_size: int = 256,
        device: Optional[torch.device] = None,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        verbose: bool = False,
    ):
        """
        Encode latent means (μ) in small batches on the model's device (or CPU).
        Returns (N, latent_dim) float32 numpy array.
        """
        if device is None:
            try:
                dev = next(model.parameters()).device
            except Exception:
                dev = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        enc_mod = None
        for name in ("encoder", "modelEncoder", "enc", "vae_encoder"):
            if hasattr(model, name) and isinstance(getattr(model, name), torch.nn.Module):
                enc_mod = getattr(model, name)
                break
        dec_mod = None
        for name in ("decoder", "modelDecoder", "dec", "vae_decoder"):
            if hasattr(model, name) and isinstance(getattr(model, name), torch.nn.Module):
                dec_mod = getattr(model, name)
                break

        prev_enc_mode = enc_mod.training if (
            enc_mod is not None and hasattr(enc_mod, "training")) else None
        prev_dec_mode = dec_mod.training if (
            dec_mod is not None and hasattr(dec_mod, "training")) else None
        if enc_mod is not None and hasattr(enc_mod, "train"):
            enc_mod.train(False)
        if dec_mod is not None and hasattr(dec_mod, "train"):
            dec_mod.train(False)

        outs = []

        def _to_dev(obj, device):
            if torch.is_tensor(obj):
                return obj.to(device, non_blocking=True)
            if isinstance(obj, (list, tuple)):
                if len(obj) > 0 and all(torch.is_tensor(t) for t in obj):
                    try:
                        return torch.cat([t.to(device, non_blocking=True) for t in obj], dim=0)
                    except Exception:
                        return torch.stack([t.to(device, non_blocking=True) for t in obj], dim=0)
                items = [_to_dev(x, device) for x in obj]
                return tuple(items) if isinstance(obj, tuple) else items
            if isinstance(obj, dict):
                return {k: _to_dev(v, device) for k, v in obj.items()}
            return obj

        use_amp = use_amp and (dev.type == "cuda")
        # type: ignore[attr-defined]
        from torch.amp import autocast as _autocast # type: ignore[import]
        amp_ctx = _autocast(
            "cuda", dtype=amp_dtype) if use_amp else contextlib.nullcontext()

        try:
            with torch.inference_mode(), amp_ctx:
                for s in range(0, len(seqs), batch_size):
                    batch = seqs[s:s + batch_size]
                    current_batch_size = len(batch)

                    x_prep = model.inputPrep(batch)
                    x = _to_dev(x_prep, dev)

                    original_bs = getattr(model, "batchSize", None)
                    need_fix = (original_bs is not None and isinstance(
                        x, torch.Tensor) and current_batch_size != original_bs)
                    if need_fix:
                        model.batchSize = current_batch_size
                        if hasattr(model, "modelEncoder") and hasattr(model.modelEncoder, "batchSize"):
                            model.modelEncoder.batchSize = current_batch_size
                        if hasattr(model, "modelDecoder") and hasattr(model.modelDecoder, "batchSize"):
                            model.modelDecoder.batchSize = current_batch_size

                    try:
                        lat = model.mols2latent(x)
                    finally:
                        if need_fix:
                            model.batchSize = original_bs
                            if hasattr(model, "modelEncoder") and hasattr(model.modelEncoder, "batchSize"):
                                model.modelEncoder.batchSize = original_bs
                            if hasattr(model, "modelDecoder") and hasattr(model.modelDecoder, "batchSize"):
                                model.modelDecoder.batchSize = original_bs

                    if isinstance(lat, (tuple, list)):
                        lat = lat[0]

                    if verbose:
                        try:
                            print(f"\t\t\t[Latent] batch {s//batch_size}: x "
                                  f"{tuple(x.shape) if torch.is_tensor(x) else type(x)}, "
                                  f"z {tuple(lat.shape)}")
                        except Exception:
                            pass

                    outs.append(lat.detach().to("cpu", dtype=torch.float32))
                    del x, lat

                    if use_amp and (s // batch_size) % 4 == 0:
                        torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:
            print(
                "\t\t\t[Latent] CUDA OOM → falling back to CPU with smaller batch.")
            torch.cuda.empty_cache()
            return self._encode_latents_chunked(
                model,
                seqs,
                batch_size=max(64, batch_size // 2),
                device=torch.device("cpu"),
                use_amp=False,
                amp_dtype=torch.float16,
                verbose=verbose,
            )
        finally:
            if enc_mod is not None and prev_enc_mode is not None and hasattr(enc_mod, "train"):
                enc_mod.train(prev_enc_mode)
            if dec_mod is not None and prev_dec_mode is not None and hasattr(dec_mod, "train"):
                dec_mod.train(prev_dec_mode)

        if not outs:
            return np.zeros((0, 0), dtype=np.float32)
        Z = torch.cat(outs, dim=0).numpy() if len(
            outs) > 1 else outs[0].numpy()
        return Z

    def _eval(self, currentEpoch: int, model: "baseModel", listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        if not hasattr(model, 'mols2latent'):
            return {"message": "Model doesn't support latent encoding"}

        analysis_mols: list
        if hasattr(model, 'listMOLStrain') and model.listMOLStrain is not None:
            analysis_mols = list(model.listMOLStrain)  # type: ignore[arg-type]
            print(
                f"\t\t\tUsing FULL training set (model-native repr) for latent analysis: {len(analysis_mols)} molecules")
        elif hasattr(model, 'listSMILEStrain') and model.listSMILEStrain is not None:
            train_smiles: list = list(model.listSMILEStrain) if isinstance(model.listSMILEStrain, (list, tuple)) else []
            print(
                f"\t\t\tConverting FULL training SMILES -> model notation for latent analysis: {len(train_smiles)} molecules")
            try:
                analysis_mols = list(model.notation.fromSMILES(train_smiles))
            except Exception:
                analysis_mols = train_smiles
        else:
            analysis_mols = listMolecules if listMolecules is not None else []
            print(
                f"\t\t\tFALLBACK: Using validation set for latent analysis: {len(analysis_mols)} molecules")
            if len(analysis_mols) > 0 and isinstance(analysis_mols[0], str):
                try:
                    analysis_mols = model.notation.fromSMILES(analysis_mols)
                except Exception:
                    pass

        max_latent_samples = 5000
        n_all = len(analysis_mols)
        if n_all > max_latent_samples:
            step = max(1, n_all // max_latent_samples)
            sample_mols = [analysis_mols[i]
                           for i in range(0, n_all, step)][:max_latent_samples]
            print(
                f"\t\t\tSampling {len(sample_mols)} molecules from {n_all} for memory efficiency")
        else:
            sample_mols = analysis_mols
            print(
                f"\t\t\tUsing all {len(sample_mols)} molecules for latent analysis")

        try:
            latent_vectors = self._encode_latents_chunked(
                model,
                sample_mols,
                batch_size=256,
                device=None,
                use_amp=True
            )
        except Exception as e:
            print(f"\t\t\tLatent encoding failed: {e}")
            return {"error": str(e)}

        if latent_vectors.size == 0 or latent_vectors.ndim != 2:
            return {"error": "No latent vectors produced"}

        latent_mean = np.mean(latent_vectors, axis=0)
        latent_std = np.std(latent_vectors, axis=0)
        latent_norm = np.linalg.norm(latent_vectors, axis=1)

        results = {
            'latent_dim_mean': float(np.mean(latent_mean)),
            'latent_dim_std':  float(np.mean(latent_std)),
            'latent_norm_mean': float(np.mean(latent_norm)),
            'latent_norm_std':  float(np.std(latent_norm)),
            'latent_sparsity':  float(np.mean(np.abs(latent_vectors) < 0.01)),
            'latent_dimensions': int(latent_vectors.shape[1]),
            'molecules_analyzed': int(len(sample_mols)),
        }
        results['explanation'] = {
            'purpose': 'Monitor latent space quality and structure during training',
            'latent_norm': 'Magnitude of latent vectors; should be stable',
            'sparsity': 'Fraction of near-zero activations; too high → unused capacity',
            'dimension_stats': 'Mean activation across latent dimensions',
            'sample_size': f'Analysis based on {len(sample_mols)} training molecules',
        }

        print(f"\t\t\tLatent Space Analysis (Epoch {currentEpoch}):")
        print(
            f"\t\t\t\tLatent Norm Mean: {results['latent_norm_mean']:.3f} ± {results['latent_norm_std']:.3f}")
        print(f"\t\t\t\tSparsity: {results['latent_sparsity']*100:.1f}%")
        print(f"\t\t\t\tDimensions: {results['latent_dimensions']}")

        return results

    def name(self):
        return "latent_space_analysis"


def latentSpaceEvery10():
    """Latent space analysis every 10 epochs using full training set"""
    return latentSpaceMetric(epochTrigger=10, finalOnly=False)


def latentSpaceFinalOnly():
    """Latent space analysis only at final epoch using full training set"""
    return latentSpaceMetric(finalOnly=True)


class generationQualityMetric(baseMetric):
    """
    Tracks generation quality metrics (valid, unique, novel) during training.
    Provides evolution of generation quality over epochs.
    """

    def __init__(self, sampleQuantity=1024, epochTrigger=5, finalOnly=False, **kwargs):
        super(generationQualityMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly

        self._cached_train_smiles_full = None
        self._cache_initialized = False

    def _initialize_training_cache(self, model, listMolecules):
        if self._cache_initialized:
            return

        print("\t\t\tInitializing FULL training set cache for generation quality...")

        if hasattr(model, 'listSMILEStrain') and model.listSMILEStrain is not None:
            all_train_smiles: list = list(
                model.listSMILEStrain)  # type: ignore[arg-type]
            print(
                f"\t\t\tUsing FULL training SMILES: {len(all_train_smiles)} molecules")
        elif hasattr(model, 'listMOLStrain') and model.listMOLStrain is not None:
            all_train_smiles = list(model.notation.toSMILES(
                model.listMOLStrain))  # type: ignore[arg-type]
            print(
                f"\t\t\tConverted FULL training set: {len(all_train_smiles)} molecules")
        else:
            all_train_smiles = model.notation.toSMILES(listMolecules)
            print(
                f"\t\t\tWARNING: Using validation set: {len(all_train_smiles)} molecules")

        self._cached_train_smiles_full = set(all_train_smiles)
        self._cache_initialized = True

        print(
            f"\t\t\tFull training cache initialized: {len(self._cached_train_smiles_full)} unique molecules")
        print(
            f"\t\t\tOriginal training set size: {len(all_train_smiles)} molecules")

    def eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None, isFinalEpoch=False):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        elif not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        else:
            return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model: baseModel, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []
        try:
            self._initialize_training_cache(model, listMolecules)
            assert self._cached_train_smiles_full is not None

            generatedMOLS = model.generateMols(
                self.sampleQuantity, outFile=None)

            cleanedMOLS = []
            for mol in generatedMOLS:
                cleanedMol = cleanGeneratedMol(mol, model.notation)
                cleanedMOLS.append(cleanedMol)

            generatedSMILES = model.notation.toSMILES(cleanedMOLS)

            results = self._calculate_generation_quality(
                generatedSMILES, self._cached_train_smiles_full)

            results['epoch'] = currentEpoch
            results['total_generated'] = len(generatedSMILES)
            results['training_set_size'] = len(self._cached_train_smiles_full)
            results['explanation'] = {
                'purpose': 'Track generation quality evolution during training',
                'validity': 'Percentage of chemically valid SMILES generated',
                'uniqueness': 'Percentage of unique molecules (no duplicates)',
                'novelty': f'Percentage of molecules NOT in full training set ({len(self._cached_train_smiles_full)} molecules)',
                'sample_size': self.sampleQuantity
            }

            print(f"\t\t\tGeneration Quality Analysis (Epoch {currentEpoch}):")
            print(f"\t\t\t\tValid: {results['valid']:.1f}%")
            print(f"\t\t\t\tUnique: {results['unique']:.1f}%")
            print(
                f"\t\t\t\tNovel: {results['novel']:.1f}% (vs {len(self._cached_train_smiles_full)} training molecules)")
            print(f"\t\t\t\tScaffold diversity: {results['scaffold_diversity']:.3f}")

            return results

        except Exception as e:
            print(f"\t\t\tGeneration quality analysis failed: {str(e)}")
            return {"error": str(e)}

    def _calculate_generation_quality(self, generatedSMILES, full_trainSMILES_set):
        validMol = []
        rdBase.DisableLog('rdApp.error')
        for smi in generatedSMILES:
            if smi is not None:
                mol_obj = Chem.MolFromSmiles(smi)
                if mol_obj is not None:
                    validMol.append(smi)

        totalGenerated = len(generatedSMILES)
        validGenerated = len(validMol)
        valid_percent = (validGenerated / totalGenerated *
                         100) if totalGenerated > 0 else 0

        uniqueMol = set(validMol)
        unique_percent = (len(uniqueMol) / validGenerated *
                          100) if validGenerated > 0 else 0

        copyNumber = len(uniqueMol) - len(uniqueMol - full_trainSMILES_set)
        novel_count = len(uniqueMol) - copyNumber
        novel_percent = (novel_count / len(uniqueMol) *
                         100) if len(uniqueMol) > 0 else 0

        # Scaffold diversity: fraction of unique Murcko scaffolds among unique valid molecules
        scaffold_diversity = 0.0
        if uniqueMol:
            try:
                from rdkit.Chem.Scaffolds import MurckoScaffold
                scaffolds = set()
                for smi in uniqueMol:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                            mol=mol, includeChirality=False)
                        scaffolds.add(scaffold)
                scaffold_diversity = len(scaffolds) / len(uniqueMol)
            except Exception:
                pass

        return {
            'valid': valid_percent,
            'unique': unique_percent,
            'novel': novel_percent,
            'valid_count': validGenerated,
            'unique_count': len(uniqueMol),
            'novel_count': novel_count,
            'copied_from_training': copyNumber,
            'scaffold_diversity': scaffold_diversity,
        }

    def name(self):
        return "generation_quality"


def generationQualityEvery5():
    """Generation quality analysis every 5 epochs"""
    return generationQualityMetric(epochTrigger=5, finalOnly=False)


def generationQualityEvery10():
    """Generation quality analysis every 10 epochs"""
    return generationQualityMetric(epochTrigger=10, finalOnly=False)


def generationQualityFinalOnly():
    """Generation quality analysis only at final epoch"""
    return generationQualityMetric(finalOnly=True)


class temperatureSweepMetric(baseMetric):
    """
    Evaluates generation quality across a range of temperatures at the final epoch.
    Produces a table of validity, uniqueness, novelty, and scaffold diversity per temperature.
    """

    DEFAULT_TEMPERATURES = [0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5]

    def __init__(self, sampleQuantity=1024, temperatures=None,
                 finalOnly=True, epochTrigger=1, **kwargs):
        super(temperatureSweepMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.temperatures = temperatures or self.DEFAULT_TEMPERATURES
        self.finalOnly = finalOnly
        self._cached_train_smiles_full = None
        self._cache_initialized = False

    def _initialize_training_cache(self, model, listMolecules):
        if self._cache_initialized:
            return
        if hasattr(model, 'listSMILEStrain') and model.listSMILEStrain is not None:
            all_train = list(model.listSMILEStrain)
        elif hasattr(model, 'listMOLStrain') and model.listMOLStrain is not None:
            all_train = list(model.notation.toSMILES(model.listMOLStrain))
        else:
            all_train = model.notation.toSMILES(listMolecules) if listMolecules else []
        self._cached_train_smiles_full = set(all_train)
        self._cache_initialized = True

    def eval(self, currentEpoch: int, model, listMolecules=None,
             isFinalEpoch=False):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        if not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model, listMolecules=None):
        if listMolecules is None:
            listMolecules = []

        self._initialize_training_cache(model, listMolecules)
        assert self._cached_train_smiles_full is not None

        print(f"\t\t\tTemperature Sweep (Epoch {currentEpoch}): "
              f"T = {self.temperatures}")

        sweep_results = []
        for temp in self.temperatures:
            try:
                generated = model.generateMols(
                    self.sampleQuantity, outFile=None, temperature=temp)
                cleaned = [cleanGeneratedMol(m, model.notation) for m in generated]
                smiles = model.notation.toSMILES(cleaned)

                # Validity
                valid = [s for s in smiles if s and Chem.MolFromSmiles(s) is not None]
                n_total = len(smiles)
                n_valid = len(valid)
                valid_pct = (n_valid / n_total * 100) if n_total > 0 else 0.0

                # Uniqueness
                unique = set(valid)
                unique_pct = (len(unique) / n_valid * 100) if n_valid > 0 else 0.0

                # Novelty
                copies = len(unique & self._cached_train_smiles_full)
                novel_pct = ((len(unique) - copies) / len(unique) * 100) if unique else 0.0

                # Scaffold diversity
                scaffold_div = 0.0
                if unique:
                    try:
                        from rdkit.Chem.Scaffolds import MurckoScaffold
                        scaffolds = set()
                        for smi in unique:
                            mol = Chem.MolFromSmiles(smi)
                            if mol is not None:
                                scaffolds.add(MurckoScaffold.MurckoScaffoldSmiles(
                                    mol=mol, includeChirality=False))
                        scaffold_div = len(scaffolds) / len(unique)
                    except Exception:
                        pass

                row = {
                    'temperature': temp,
                    'valid': round(valid_pct, 2),
                    'unique': round(unique_pct, 2),
                    'novel': round(novel_pct, 2),
                    'scaffold_diversity': round(scaffold_div, 3),
                    'valid_count': n_valid,
                    'total_generated': n_total,
                }
                sweep_results.append(row)

                print(f"\t\t\t\tT={temp:.1f}  valid={valid_pct:5.1f}%  "
                      f"unique={unique_pct:5.1f}%  novel={novel_pct:5.1f}%  "
                      f"scaff_div={scaffold_div:.3f}")

            except Exception as e:
                print(f"\t\t\t\tT={temp:.1f}  ERROR: {e}")
                sweep_results.append({
                    'temperature': temp, 'error': str(e)})

        return {
            'epoch': currentEpoch,
            'temperatures': self.temperatures,
            'sweep': sweep_results,
            'sample_size': self.sampleQuantity,
            'training_set_size': len(self._cached_train_smiles_full),
        }

    def name(self):
        return "temperature_sweep"


class fcdMetric(baseMetric):
    """
    Fréchet ChemNet Distance (FCD) between generated and training distributions.
    Uses fcd-torch with graceful fallback if unavailable.
    FCD lower is better; 0 = identical distributions.
    Reference stats are cached after the first epoch to avoid recomputation.
    """

    def __init__(self, sampleQuantity: int = 2048, epochTrigger: int = 10,
                 finalOnly: bool = True, device: str = 'cpu', **kwargs):
        super(fcdMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly
        self.device = device
        self._fcd = None
        self._ref_stats = None
        self._cache_initialized = False

    def _try_load_fcd(self) -> bool:
        if self._fcd is not None:
            return True
        try:
            from fcd_torch import FCD
            self._fcd = FCD(device=self.device, n_jobs=1)
            return True
        except ImportError:
            print("\t\t\t[FCD] fcd-torch not installed; skipping FCD metric.")
            return False

    def _initialize_reference_cache(self, model, listMolecules):
        if self._cache_initialized:
            return
        self._cache_initialized = True  # set early to avoid retry on failure

        if not self._try_load_fcd():
            return
        assert self._fcd is not None

        if hasattr(model, 'listSMILEStrain') and model.listSMILEStrain is not None:
            ref_smiles = list(model.listSMILEStrain)
        elif hasattr(model, 'listMOLStrain') and model.listMOLStrain is not None:
            ref_smiles = list(model.notation.toSMILES(model.listMOLStrain))
        else:
            ref_smiles = list(model.notation.toSMILES(listMolecules))

        # Filter to valid canonical SMILES
        ref_smiles = [s for s in ref_smiles
                      if s and Chem.MolFromSmiles(s) is not None]

        if len(ref_smiles) < 100:
            print(f"\t\t\t[FCD] Too few reference molecules ({len(ref_smiles)}); skipping FCD.")
            return

        print(f"\t\t\t[FCD] Pre-computing reference ChemNet stats from {len(ref_smiles)} molecules...")
        try:
            self._ref_stats = self._fcd.precalc(ref_smiles)
            print("\t\t\t[FCD] Reference stats cached.")
        except Exception as e:
            print(f"\t\t\t[FCD] Failed to compute reference stats: {e}")

    def eval(self, currentEpoch: int, model, listMolecules: Optional[List] = None,
             isFinalEpoch: bool = False):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        if not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []

        self._initialize_reference_cache(model, listMolecules)

        if self._fcd is None or self._ref_stats is None:
            return {"error": "FCD not available (fcd-torch not installed or reference stats failed)"}

        try:
            generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
            cleanedMOLS = [cleanGeneratedMol(m, model.notation) for m in generatedMOLS]
            genSMILES = model.notation.toSMILES(cleanedMOLS)
        except Exception as e:
            return {"error": f"Generation failed: {e}"}

        valid_smiles = [s for s in genSMILES
                        if s and Chem.MolFromSmiles(s) is not None]

        if len(valid_smiles) < 10:
            return {"error": f"Too few valid generated molecules for FCD: {len(valid_smiles)}"}

        try:
            fcd_score = float(self._fcd(gen=valid_smiles, pref=self._ref_stats))
            print(f"\t\t\t[FCD] Epoch {currentEpoch}: FCD = {fcd_score:.4f} "
                  f"({len(valid_smiles)} valid generated)")
            return {
                'fcd_score': fcd_score,
                'generated_valid': len(valid_smiles),
                'epoch': currentEpoch,
                'explanation': {
                    'purpose': 'Fréchet ChemNet Distance between generated and training distributions',
                    'fcd_score': 'Lower is better; 0 = identical distributions',
                },
            }
        except Exception as e:
            print(f"\t\t\t[FCD] Computation failed: {e}")
            return {"error": f"FCD computation failed: {e}"}

    def name(self):
        return "fcd"


def fcdEvery10(**kwargs):
    """FCD metric evaluated every 10 epochs"""
    return fcdMetric(epochTrigger=10, finalOnly=False, **kwargs)


def fcdFinalOnly(**kwargs):
    """FCD metric evaluated only at the final epoch"""
    return fcdMetric(finalOnly=True, **kwargs)


class mosesMetric(baseMetric):
    """
    Full MOSES benchmarking suite (Validity, Uniqueness, Novelty, FCD, SNN,
    Frag, Scaf, IntDiv, Filters, QED, SA, logP, weight, ...) evaluated against
    the validation set specified in model.config["validationPath"].

    Very slow for large sample quantities — best used only at the final epoch.
    Requires: pip install molsets
    """

    def __init__(self, sampleQuantity: int = 10000, epochTrigger: int = 10,
                 finalOnly: bool = True, n_jobs: int = 1, **kwargs):
        super(mosesMetric, self).__init__(epochTrigger, **kwargs)
        self.sampleQuantity = sampleQuantity
        self.finalOnly = finalOnly
        self.n_jobs = n_jobs
        self._test_smiles_cache: Optional[List[str]] = None

    def _load_test_smiles(self, model) -> Optional[List[str]]:
        if self._test_smiles_cache is not None:
            return self._test_smiles_cache

        val_path = model.config.get("validationPath")
        if not val_path:
            print("\t\t\t[MOSES] No validationPath in model config; skipping.")
            return None

        try:
            from ...representations import smUtils
            raw = smUtils.readSmilesFile(val_path)
            cleaned = smUtils.unpadSMILES(raw)
            valid = [s for s in cleaned if s and Chem.MolFromSmiles(s) is not None]
            if len(valid) < 100:
                print(f"\t\t\t[MOSES] Too few test molecules ({len(valid)}); skipping.")
                return None
            self._test_smiles_cache = valid
            print(f"\t\t\t[MOSES] Loaded {len(valid)} test SMILES from {val_path}")
            return self._test_smiles_cache
        except Exception as e:
            print(f"\t\t\t[MOSES] Failed to load test SMILES: {e}")
            return None

    def eval(self, currentEpoch: int, model, listMolecules: Optional[List] = None,
             isFinalEpoch: bool = False):
        if listMolecules is None:
            listMolecules = []
        if self.finalOnly and not isFinalEpoch:
            return None
        if not self.finalOnly and (currentEpoch % self.epochTrigger) != 0:
            return None
        return self._eval(currentEpoch, model, listMolecules)

    def _eval(self, currentEpoch: int, model, listMolecules: Optional[List] = None):
        if listMolecules is None:
            listMolecules = []

        try:
            import moses
        except ImportError:
            print("\t\t\t[MOSES] moses (molsets) not installed; skipping MOSES metrics.")
            return {"error": "moses not installed"}

        test_smiles = self._load_test_smiles(model)
        if test_smiles is None:
            return {"error": "Could not load test SMILES"}

        try:
            generatedMOLS = model.generateMols(self.sampleQuantity, outFile=None)
            cleanedMOLS = [cleanGeneratedMol(m, model.notation) for m in generatedMOLS]
            genSMILES = model.notation.toSMILES(cleanedMOLS)
        except Exception as e:
            return {"error": f"Generation failed: {e}"}

        valid_smiles = [s for s in genSMILES
                        if s and Chem.MolFromSmiles(s) is not None]

        if len(valid_smiles) < 10:
            return {"error": f"Too few valid generated molecules: {len(valid_smiles)}"}

        print(f"\t\t\t[MOSES] Computing MOSES metrics (epoch {currentEpoch}), "
              f"{len(valid_smiles)} valid generated vs {len(test_smiles)} test molecules...")
        try:
            report = moses.get_all_metrics(
                gen=valid_smiles,
                test=test_smiles,
                n_jobs=self.n_jobs,
            )
            for k, v in report.items():
                print(f"\t\t\t\t{k}: {v:.4f}" if isinstance(v, float) else f"\t\t\t\t{k}: {v}")
            report['epoch'] = currentEpoch
            report['generated_valid'] = len(valid_smiles)
            return report
        except Exception as e:
            print(f"\t\t\t[MOSES] Failed: {e}")
            return {"error": str(e)}

    def name(self):
        return "moses"


def mosesFinalOnly(**kwargs):
    """MOSES benchmarking metrics evaluated only at the final epoch"""
    return mosesMetric(finalOnly=True, **kwargs)
