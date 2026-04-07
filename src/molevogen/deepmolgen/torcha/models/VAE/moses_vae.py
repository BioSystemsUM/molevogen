import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.utils.data.dataloader
from torch.utils.data import *

from rdkit import rdBase
rdBase.DisableLog('rdApp.error')

try:
    from .torch_vae import torchVAE
except ImportError:
    from molevogen.deepmolgen.torcha.models.VAE.torch_vae import torchVAE


class mosesVAE(torchVAE):
    def __init__(self, **kwargs):
        kwargs["latentSize"] = kwargs.get("latentSize", 128)
        super(mosesVAE, self).__init__(**kwargs)

    class encoder(torchVAE.encoder):
        def __init__(self, *args):
            super(mosesVAE.encoder, self).__init__(*args)

            self.x_emb = nn.Embedding(
                self.charSetLength, 30, self.notation.padInt)

            self.encoder_rnn = nn.GRU(
                input_size=30, hidden_size=256, num_layers=1, batch_first=True, bidirectional=True)

            self.mu = nn.Linear(256*2, 128)
            self.logvar = nn.Linear(256*2, 128)

        def forward(self, x):

            x = self.x_emb(x)

            _, h = self.encoder_rnn(x, None)

            h = torch.cat(h.split(1), dim=-1).squeeze(0)

            mu = self.mu(h)
            logvar = self.logvar(h)

            if self.training:
                return mu + torch.randn_like(logvar) * torch.exp(0.5*logvar), mu, logvar
            else:
                return mu, logvar

    class decoder(torchVAE.decoder):
        def __init__(self, *args):
            super(mosesVAE.decoder, self).__init__(*args)

            self.x_emb = nn.Embedding(
                self.charSetLength, 30, self.notation.padInt)

            self.decoder_rnn = nn.GRU(
                30 + 128, 512, num_layers=3, batch_first=True, dropout=0.5)

            self.decoder_lat = nn.Linear(128, 512)
            self.decoder_fc = nn.Linear(512, self.charSetLength)

        def forward(self, z, target=None, teacher=False, h_0=None):

            x_emb = self.x_emb(target)

            z_0 = z.unsqueeze(1).repeat(1, x_emb.size(1), 1)

            if h_0 is None:
                h = self.decoder_lat(z)
                h = h.unsqueeze(0).repeat(3, 1, 1)
            else:
                h = h_0

            x_input = torch.cat([x_emb, z_0], dim=-1)

            output, h = self.decoder_rnn(x_input, h)

            # if self.training:
            #    return self.decoder_fc(output)#.contiguous().view(-1, output.size(-1)))
            # else:
            y0 = F.softmax(self.decoder_fc(
                output.contiguous().view(-1, output.size(-1))), dim=1)

            if teacher:
                return y0.contiguous().view(z.size(0), -1, self.charSetLength), h

            return y0.contiguous().view(z.size(0), -1, self.charSetLength)

    def inputPrep(self, listStrings):
        return torch.from_numpy(self.notation.toIntVector(listStrings)).long()

    def targetPrep(self, listStrings):
        if isinstance(listStrings[0], list):  # Already tokenized
            paddedList = [mol + [self.notation.padToken]
                          for mol in listStrings]
        else:
            paddedList = [mol + self.notation.padToken for mol in listStrings]

        y = torch.from_numpy(self.notation.toOneHot(paddedList))
        return y[:, 1:, :]

    def reconstructLatent(self, latentVectors, maxLen=-1, temperature=1.0):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if maxLen < 0:
            maxLen = self.strLength
        h = None
        w = torch.tensor(self.notation.startInt,
                         device=device).repeat(self.batchSize)
        x = torch.tensor([self.notation.padInt],
                         device=device).repeat(self.batchSize, maxLen)
        x[:, 0] = self.notation.startInt
        for i in range(maxLen):

            pred, h = self.modelDecoder(latentVectors, target=w.unsqueeze(
                1), teacher=True, h_0=h)  # .numpy()

            exp_preds = torch.exp(torch.log(pred.detach()[:, -1, :]) / temperature)
            y = exp_preds / torch.sum(exp_preds, dim=-1, keepdim=True)

            w = torch.multinomial(y, 1)[:, 0]
            x[:, i] = w
        return x.tolist()
