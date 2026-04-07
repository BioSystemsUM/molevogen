from .case_study import caseStudy
from .evolveTartarus import evolveTartarus
from datetime import datetime
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs
from molevogen.deepmolgen import smUtils
from molevogen.molevo.utils.loadModels import loadGenerativeModels


class directSample(caseStudy):
    def __init__(self, configs):
        super(directSample, self).__init__(configs)
        self.name = "directSample"
        self.resNames = "\ttSMILES\tdocking\tQED\tSA\tMW\tlopP\n"
        _, self.objectiveFuncNames, self.objectiveFunctions = evolveTartarus(
            self.configs).objective(self.configs, multiObjective=False)

    def repeatOptimization(self):

        # Generate Molecules
        print("\tgenerating...")
        modelGener = loadGenerativeModels(self.configs)
        modelGener.batchSize = 512
        modelGener.modelDecoder.batchSize = modelGener.batchSize
        generSMILES = modelGener.notation.toSMILES(
            modelGener.generateMols(quantity=self.configs["sampleQuantity"]))

        # Score Molecules
        print("\tscoring...")
        evals = []
        listMols = [Chem.MolFromSmiles(smi) for smi in generSMILES]
        total_functions = len(self.objectiveFunctions)
        for i, f in enumerate(self.objectiveFunctions, start=1):
            print(f"Scoring with function {i}/{total_functions}...")
            evals.append(f(listMols, batched=True))
        listScores = list(zip(*evals))

        # Write Results
        print("\tsaving...")
        destFile = self.configs["resultsPath"] + "{:s}_FINAL_{:s}.csv".format(
            self.configs["model"], datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
        with open(destFile, 'w') as f:
            f.write("SMILES;"+self.objectiveFuncNames+"\n")

            for smi, scores in zip(generSMILES, listScores):
                scores = [str(score) for score in scores]
                f.write(str(smi)+";"+";".join(scores)+"\n")

        self.results = [destFile]

    def parseResults(self):
        self.filteredResults = pd.read_csv(
            self.results[0], sep=";", header=0, index_col=False)
        # mask = (self.filteredResults.to_numpy()[:,1:]>=[0.75,1.0,0.6,-4]).sum(axis=1)==4
        # mask = (self.filteredResults.to_numpy()[:,1:-2]>=[0.6,1.0,0.5,1.0])
        # mask = np.hstack( (mask, self.filteredResults.to_numpy()[:,-2:]<=[0.0, 5.0]) )
        # mask = mask.sum(axis=1)==6
        # self.filteredResults = self.filteredResults[mask]

    def computeMetrics(self):

        listSMILES = self.filteredResults["SMILES"].to_list()
        if len(listSMILES) > 1024:
            listSMILES = random.sample(listSMILES, 1024)
        all_fingerprints = smUtils.SMILEStoFingerprints(listSMILES)

        all_sims = np.zeros((len(all_fingerprints), len(all_fingerprints)))
        for i, fps_1 in enumerate(all_fingerprints[:-1]):
            all_sims[i, i+1:] = DataStructs.BulkTanimotoSimilarity(
                fps_1, all_fingerprints[i+1:])
            all_sims[:, i] = all_sims[i, :]

        if len(all_sims) > 0:
            binss = [x/1000 for x in range(25, 1000, 50)]
            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(20, 10))
            fig.subplots_adjust(top=0.995, bottom=0.07,
                                left=0.045, right=0.99, hspace=0.0, wspace=0.0)
            ax.hist(np.max(all_sims, axis=0), rwidth=0.7, bins=binss)
            ax.set_xticks(binss)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontsize(15)

            plt.savefig(
                self.configs["resultsPath"] + "nearestNeighbourSimilarity.jpg")

    def saveResults(self):
        self.filteredResults.to_csv(
            self.configs["resultsPath"]+"allFiltered.csv", sep=";")
