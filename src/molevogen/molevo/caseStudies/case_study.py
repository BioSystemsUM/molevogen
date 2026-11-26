"""
Base class for case studies.
"""

import copy
import os
import numpy as np
from datetime import datetime
from rdkit import Chem

from molevogen.molevo.ea_utils import run_EA_pipeline
from molevogen.molevo.utils.loadModels import save_config_to_json
from molevogen.molevo.utils.utilities import DrawMolsZoomed, set_global_seed


class caseStudy:
    def __init__(self, configs):
        self.configs = copy.deepcopy(configs)
        self.name = None
        self.bestScores = []
        self.bestSMILES = []
        self.mean = None
        self.std = None
        self.resNames = ""

        # Set GPU configuration if specified
        if "gpu" in configs:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(configs["gpu"])
            print(f"GPU Configuration: CUDA_VISIBLE_DEVICES = {configs['gpu']}")
            print(
                f"Verification: Current CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES')}"
            )
        else:
            print("No GPU specified in config, using default CUDA device visibility")

    def objective(self, configInsi, multiObjective=False):
        raise NotImplementedError

    def prepDirectory(self):
        # make a new directory to hold the results
        # resultsPath is relative to the molevo package root (parent of basePath/utils/)
        _m = self.configs["model"]
        _mname = (_m[0] if isinstance(_m, list) else str(_m)).replace("_prior", "")
        molevo_root = os.path.dirname(self.configs["basePath"].rstrip("/")) + "/"
        self.configs["resultsPath"] = (
            molevo_root
            + self.configs["resultsPath"]
            + self.configs["time"]
            + "_"
            + self.name
            + "_"
            + _mname
            + "/"
        )
        os.makedirs(self.configs["resultsPath"], exist_ok=True)

    def repeatOptimization(self):
        # Repeat optimization the defined number of times
        self.results = []
        startTime = self.configs["time"]

        for i in range(self.configs["repeats"]):
            print("Model:", self.configs["model"])
            print(
                "Case Study: ",
                self.name,
                "\t iteration: ",
                i + 1,
                "\t in ",
                self.configs["repeats"],
            )
            self.configs["time"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.configs["run_seed"] = int(self.configs.get("seed", 42)) + i
            set_global_seed(self.configs["run_seed"])
            print(f"Seed: {self.configs['run_seed']}")
            destFile = run_EA_pipeline(self.configs, self.objective)
            self.results.append(destFile)

        self.configs["time"] = startTime

    def parseResults(self):
        raise NotImplementedError

    def computeMetrics(self):
        singleScore = np.array(self.bestScores)[:, 0]
        self.mean = np.round(np.mean(singleScore), 4)
        self.std = np.round(np.std(singleScore), 4)
        print("\nRESULTS:", str(self.mean) + " +/- " + str(self.std))

        self.resTuple = list(zip(self.bestScores, self.bestSMILES))
        self.resTuple.sort(key=lambda tup: tup[0][0], reverse=True)

    def saveResults(self):
        with open(self.configs["resultsPath"] + "results.txt", "w") as f:
            f.write(str(self.mean) + " +/- " + str(self.std) + "\n\n")
            f.write(self.resNames)
            for i in range(self.configs["repeats"]):
                for score in self.resTuple[i][0]:
                    f.write("\t" + str(round(score, 5)))
                f.write("\t" + str(self.resTuple[i][1]) + "\n")

        listMols = [Chem.MolFromSmiles(str(ith_smi)) for ith_smi in list(zip(*self.resTuple))[1]]
        legends = [
            " ".join([str(round(score, 3)) for score in scores])
            for scores in list(zip(*self.resTuple))[0]
        ]

        if len(listMols) > 100:
            for batch in range(0, len(listMols), 100):
                img = DrawMolsZoomed(
                    mols=listMols[batch : batch + 100],
                    molsPerRow=4,
                    subImgSize=(250, 150),
                    legends=legends[batch : batch + 100],
                )
                img.save(
                    self.configs["resultsPath"] + "bestIMG_part_" + str(int(batch / 100)) + ".bmp"
                )

        img = DrawMolsZoomed(mols=listMols, molsPerRow=4, subImgSize=(250, 150), legends=legends)
        img.save(self.configs["resultsPath"] + "bestIMG.bmp")

        save_config_to_json(self.configs, self.configs["resultsPath"] + "configs.json")
        self.configs["resultsPath"] = self.origResultsPath

    def run_case(self):
        _m = self.configs["model"]
        models = list(_m) if isinstance(_m, list) else [_m]
        self.origResultsPath = self.configs["resultsPath"]

        # Check if using new deepmolgen_results_dir mode
        if "deepmolgen_results_dir" in self.configs:
            # New mode: model paths resolved automatically from results dir
            for model in models:
                self.configs["model"] = model
                self.configs["resultsPath"] = self.origResultsPath
                self.prepDirectory()
                self.repeatOptimization()
                self.parseResults()
                self.computeMetrics()
                self.saveResults()
            self.configs["model"] = models
            self.configs["resultsPath"] = self.origResultsPath
        else:
            # Legacy mode: explicit modelPath and modelConfigs lists
            modelPaths = self.configs["modelPath"].copy()
            modelConfigs = self.configs["modelConfigs"].copy()
            for model, modelPath, modelConfig in zip(models, modelPaths, modelConfigs):
                self.configs["model"] = model
                self.configs["modelPath"] = modelPath
                self.configs["resultsPath"] = self.origResultsPath
                self.configs["modelConfigs"] = modelConfig
                self.prepDirectory()
                self.repeatOptimization()
                self.parseResults()
                self.computeMetrics()
                self.saveResults()

            self.configs["model"] = models
            self.configs["modelPath"] = modelPaths
            self.configs["resultsPath"] = self.origResultsPath
            self.configs["modelConfigs"] = modelConfigs
