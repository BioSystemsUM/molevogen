import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.utils.data.dataloader

from torch.utils.data import *



from rdkit import rdBase
rdBase.DisableLog('rdApp.error')


from .torch_vae import torchVAE

class torchBlaschke(torchVAE):
    def __init__(self, **kwargs):
        super(torchBlaschke, self).__init__(**kwargs)

    class encoder(torchVAE.encoder):
        def __init__(self, *args):
            super(torchBlaschke.encoder, self).__init__(*args)

            self.conv1 = nn.Conv1d(
                in_channels=self.charSetLength, kernel_size=9, out_channels=9, stride=1)
            self.bn1 = nn.BatchNorm1d(9)

            self.conv2 = nn.Conv1d(
                in_channels=9, kernel_size=9, out_channels=9, stride=1)
            self.bn2 = nn.BatchNorm1d(9)

            self.conv3 = nn.Conv1d(
                in_channels=9, kernel_size=11, out_channels=10, stride=1)
            self.bn3 = nn.BatchNorm1d(10)

            self.fc1 = nn.Linear(10*(self.strLength-8-8-10), self.latentSize)

            self.bn4 = nn.BatchNorm1d(self.latentSize)

            self.fc2_1 = nn.Linear(self.latentSize, self.latentSize)
            self.fc2_2 = nn.Linear(self.latentSize, self.latentSize)

            # self.init_weights()

        def init_weights(self):

            for layer in [self.conv1, self.conv2, self.conv3, self.fc1, self.fc2_1, self.fc2_2]:
                for name, param in layer.named_parameters():
                    if 'weight' in name:
                        torch.nn.init.xavier_uniform(param)
                    elif 'bias' in name:
                        torch.nn.init.zeros_(param)
            """
            torch.nn.init.xavier_uniform(self.conv1.weight)
            torch.nn.init.xavier_uniform(self.conv2.weight)
            torch.nn.init.xavier_uniform(self.conv3.weight)

            torch.nn.init.xavier_uniform(self.fc1.weight)

            torch.nn.init.xavier_uniform(self.fc2_1.weight)
            torch.nn.init.xavier_uniform(self.fc2_2.weight)
            """

        def forward(self, x):

            x = torch.tanh(self.conv1(x.permute(0, 2, 1)))
            x = self.bn1(x)

            x = torch.tanh(self.conv2(x))
            x = self.bn2(x)

            x = torch.tanh(self.conv3(x))
            x = self.bn3(x)

            x = x.contiguous().view(x.size(0), -1)

            middle = F.dropout(torch.tanh(self.fc1(x)), 0.08)
            middle = self.bn4(middle)

            mu = self.fc2_1(middle)
            logvar = self.fc2_2(middle)

            if self.training:
                return mu + torch.randn_like(logvar) * torch.exp(0.5*logvar), mu, logvar
            else:
                return mu, logvar

    class decoder(torchVAE.decoder):
        def __init__(self, *args):
            super(torchBlaschke.decoder, self).__init__(*args)

            self.fc3 = nn.Linear(self.latentSize, self.latentSize)
            self.bn5 = nn.BatchNorm1d(self.latentSize)

            self.gru1 = nn.GRU(self.latentSize, 488, batch_first=True)

            self.gru2 = nn.GRU(488, 488, batch_first=True)

            self.gru3 = nn.GRU(488, self.charSetLength, batch_first=True)

            self.fc4 = nn.Linear(self.charSetLength, self.charSetLength)

            # self.init_weights()

        def init_weights(self):

            for dense in [self.fc3, self.fc3]:
                for name, param in dense.named_parameters():
                    if 'weight' in name:
                        torch.nn.init.xavier_uniform(param)
                    elif 'bias' in name:
                        torch.nn.init.zeros_(param)
            """
            torch.nn.init.xavier_uniform(self.fc3.weight)

            torch.nn.init.xavier_uniform(self.fc4.weight)
            """

            for gru in [self.gru1, self.gru2, self.gru3]:
                for name, param in gru.named_parameters():
                    if 'weight_ih_l' in name:
                        torch.nn.init.xavier_uniform(param)
                    elif 'weight_hh_l' in name:
                        torch.nn.init.orthogonal(param)
                    elif 'bias' in name:
                        torch.nn.init.uniform(param)

        def init_hidden(self):
            weight = next(self.parameters()).data
            if torch.cuda.is_available():
                return [weight.new_zeros(1, self.batchSize, 488).cuda(),  weight.new_zeros(1, self.batchSize, 488).cuda(),  weight.new_zeros(1, self.batchSize, self.charSetLength).cuda()]
            else:
                return (weight.new_zeros(1, self.batchSize, 488),  weight.new_zeros(1, self.batchSize, 488),  weight.new_zeros(1, self.batchSize, self.charSetLength))

        def forward_step(self, z, h):
            z = torch.tanh(F.dropout(self.fc3(z), 0.08))
            z = self.bn5(z).unsqueeze(dim=1)

            z, h_0 = self.gru1(z, h[0])

            z, h_1 = self.gru2(F.dropout(z, 0.2), h[1])

            x, h_2 = self.gru3(F.dropout(z, 0.2), h[2])

            x = F.dropout(x, 0.2)

            y0 = F.softmax(
                self.fc4(x.contiguous().view(-1, x.size(-1))), dim=1)

            return y0.contiguous().view(x.size(0), -1, y0.size(-1)), [h_0, h_1, h_2]

        def forward(self, z, target=None, teacher=False):

            self.batchSize = z.shape[0]

            pred = torch.zeros((self.batchSize, self.strLength, self.charSetLength)).to(
                z.device)  # 100 -> self.strLength
            h = self.init_hidden()
            for hidden in h:
                hidden.detach_()

            for i in range(self.strLength):  # 100 -> self.strLength

                recon_x, h = self.forward_step(z, h)

                # Teacher forcing
                if target is not None and teacher:
                    h[2] = target[:, i, :].unsqueeze(dim=0).contiguous()

                pred[:, i, :] = recon_x[:, 0, :]

            return pred
