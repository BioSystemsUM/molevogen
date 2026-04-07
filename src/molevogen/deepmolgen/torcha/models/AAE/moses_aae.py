import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.utils.data.dataloader

from torch.utils.data import *

from rdkit import rdBase
rdBase.DisableLog('rdApp.error')





from .torch_aae import torchAAE

class mosesAAE(torchAAE):
    def __init__(self, **kwargs):
        super(mosesAAE, self).__init__(**kwargs)

    class encoder(torchAAE.encoder):
        def __init__(self, *args):
            super(mosesAAE.encoder, self).__init__(*args)

            self.x_emb = nn.Embedding(
                self.charSetLength, 32, self.notation.padInt)

            self.encoder_rnn = nn.LSTM(
                32, 512, 1, batch_first=True, bidirectional=True)

            self.fc_1 = nn.Linear(512*2, 128)

        def forward(self, x):

            x = self.x_emb(x)

            _, (h, _) = self.encoder_rnn(x, None)

            x = h.permute(1, 2, 0).contiguous().view(self.batchSize, -1)

            latent = self.fc_1(x)

            return latent

    class decoder(torchAAE.decoder):
        def __init__(self, *args):
            super(mosesAAE.decoder, self).__init__(*args)

            self.fc_1 = nn.Linear(128, 512)

            self.embedding_layer = nn.Embedding(
                self.charSetLength, 32, self.notation.padInt)

            self.decoder_rnn = nn.LSTM(32, 512, 2, batch_first=True)

            self.fc_2 = nn.Linear(512, self.charSetLength)

        def forward(self, z, target, h_0=None, unrolled=False):
            if h_0 is None:
                c0 = self.fc_1(z)
                c0 = c0.unsqueeze(0).repeat(2, 1, 1)
                h0 = torch.zeros_like(c0)
                lstmH = (h0, c0)
            else:
                lstmH = h_0

            x = self.embedding_layer(target)

            output, lstmH = self.decoder_rnn(x, lstmH)

            y0 = F.softmax(
                self.fc_2(output.contiguous().view(-1, output.size(-1))), dim=1)

            a = y0.contiguous().view(self.batchSize, -1, self.charSetLength)

            if unrolled:
                return a, lstmH

            return y0.contiguous().view(self.batchSize, -1, self.charSetLength)

    class discriminator(torchAAE.discriminator):
        def __init__(self, *args):
            super(mosesAAE.discriminator, self).__init__(*args)

            layers = [640, 256]
            in_features = [self.latentSize, 640, 256]  # [input_size] + layers
            out_features = [640, 256, 1]  # layers + [1]

            self.layers_seq = nn.Sequential()
            for k, (i, o) in enumerate(zip(in_features, out_features)):

                self.layers_seq.add_module(
                    'linear_{}'.format(k), nn.Linear(i, o))

                if k != len(layers):
                    self.layers_seq.add_module(
                        'activation_{}'.format(k), nn.ELU(inplace=True))

        def forward(self, z):
            return self.layers_seq(z)

    def inputPrep(self, listStrings):
        return torch.from_numpy(self.notation.toIntVector(listStrings)).long()

    def targetPrep(self, listStrings):
        if hasattr(self.notation, 'tokenizerFlag') and self.notation.tokenizerFlag:
            # For tokenized notations, listStrings now contains lists of tokens
            y = torch.from_numpy(self.notation.toOneHot(
                [mol + [self.notation.padToken] for mol in listStrings]))
        else:
            # For non-tokenized notations, listStrings contains strings
            y = torch.from_numpy(self.notation.toOneHot(
                [mol + self.notation.padToken for mol in listStrings]))
        return y[:, 1:, :]