from os import sys, path
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler
import torch.utils.data.dataloader
from torch.nn.utils.rnn import pack_padded_sequence
#import torch.utils.data.TensorDataset
from torch.utils.data import *

from torch.autograd import Variable
import random
import math


from rdkit import rdBase
rdBase.DisableLog('rdApp.error')

from .torch_ae import torchAE



class joaoAE(torchAE):
    def __init__(self, **kwargs):
        super(joaoAE, self).__init__(**kwargs)

    class encoder(torchAE.encoder):
        def __init__(self, *args):
            super(joaoAE.encoder, self).__init__(*args)

            self.encoderLSTM = nn.LSTM(
                input_size=self.charSetLength, hidden_size=64, num_layers=1, batch_first=True)

            self.fc1 = nn.Linear(128, self.latentSize)

        def forward(self, x):

            _, (h, c) = self.encoderLSTM(x)

            x = torch.cat([h, c], dim=-1).squeeze()

            x = self.fc1(x)

            x = F.relu(x)

            return x

    class decoder(torchAE.decoder):
        def __init__(self, *args):
            super(joaoAE.decoder, self).__init__(*args)

            self.fc1_1 = nn.Linear(self.latentSize, 64)
            self.fc1_2 = nn.Linear(self.latentSize, 64)

            self.decoderLSTM = nn.LSTM(
                input_size=self.charSetLength, hidden_size=64, num_layers=1, batch_first=True)

            self.fc2 = nn.Linear(64, self.charSetLength)

        def forward(self, z, target, lstm_0=None, unrolled=False):

            if lstm_0 is None:
                h_0 = F.relu(self.fc1_1(z)).unsqueeze(0)
                c_0 = F.relu(self.fc1_2(z)).unsqueeze(0)
                lstm_0 = (h_0, c_0)

            output, lstmH = self.decoderLSTM(target, lstm_0)

            y0 = F.softmax(
                self.fc2(output.contiguous().view(-1, output.size(-1))), dim=1)

            if unrolled:
                return y0.contiguous().view(self.batchSize, -1, self.charSetLength), lstmH

            return y0.contiguous().view(self.batchSize, -1, self.charSetLength)

    def samplePrior(self, device="cuda"):
        # Create random latent point
        return torch.from_numpy(np.random.normal(loc=2.0, scale=1.5, size=(self.batchSize, self.latentSize))).to(device).float()
