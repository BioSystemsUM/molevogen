"""
LEGACY: Keras/TensorFlow-based LSTM autoencoder for SMILES.

This implementation has been superseded by the PyTorch-based models in:
    molevogen.deepmolgen.torcha

"""


import pandas as pd
import numpy as np
import random
from time import time

from rdkit import Chem
from rdkit.Chem import MolToSmiles

from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split


# Import Keras objects
from keras.models import Model
from keras.layers import Input
from keras.layers import LSTM
from keras.layers import Dense
from keras.layers import Concatenate

from keras.callbacks import History, ReduceLROnPlateau, ModelCheckpoint
from keras.optimizers import  Adam

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from keras.optimizers import Optimizer
from keras.models import load_model


class EncoderDecoderModel():

    def __init__(self, vmObject, config):
        self.vm = vmObject
        self.input_shape = (self.vm.maxlen, self.vm.nchars)
        self.char2int, self.int2char = self.vm.conversors()
        self.output_dim = vmObject.nchars
        self.config = config

        self.encoder_prop = {}
        self.decoder_prop = {}
        self.runEncoder()
        self.runDecoder()

    def runEncoder(self):
        # encoder
        encoder_inputs = Input(shape=self.input_shape)
        encoder = LSTM(self.config.lstm_dim, return_state=True, )
        encoder_outputs, state_h, state_c = encoder(encoder_inputs)
        states = Concatenate(axis=-1)([state_h, state_c])
        neck = Dense(self.config.latent_dim, activation="relu")
        neck_outputs = neck(states)
        self.encoder_prop['encoder_inputs'] = encoder_inputs
        self.encoder_prop['encoder_neck_outputs'] = neck_outputs

    def runDecoder(self):
        # decoder
        decode_h = Dense(self.config.lstm_dim, activation="relu")
        decode_c = Dense(self.config.lstm_dim, activation="relu")
        state_h_decoded = decode_h(self.encoder_prop['encoder_neck_outputs'])
        state_c_decoded = decode_c(self.encoder_prop['encoder_neck_outputs'])
        encoder_states = [state_h_decoded, state_c_decoded]
        decoder_inputs = Input(shape=self.input_shape)
        decoder_lstm = LSTM(self.config.lstm_dim,
                            return_sequences=True)
        decoder_outputs = decoder_lstm(
            decoder_inputs, initial_state=encoder_states)
        decoder_dense = Dense(self.output_dim, activation='softmax')
        decoder_outputs = decoder_dense(decoder_outputs)
        self.decoder_prop['decode_h'] = decode_h
        self.decoder_prop['decode_c'] = decode_c
        self.decoder_prop['decoder_inputs'] = decoder_inputs
        self.decoder_prop['decoder_outputs'] = decoder_outputs

        self.model = Model([self.encoder_prop['encoder_inputs'], self.decoder_prop['decoder_inputs']],
                           self.decoder_prop['decoder_outputs'])
        print(self.model.summary())

    def trainModel(self, X_train, Y_train, X_test, Y_test):
        h = History()
        rlr = ReduceLROnPlateau(monitor=self.config.lrmonitor, factor=self.config.factor, patience=self.config.factor,
                                min_lr=self.config.min_lr, verbose=self.config.verbose, epsilon=self.config.epsilon)
        checkpoint = ModelCheckpoint(self.config.modelCheckpointPath, monitor=self.config.checkmonitor,
                                     verbose=self.config.verbose, save_best_only=True, mode=self.config.mode)
        # tensorboard = TensorBoard(log_dir='logs/{}'.format(time()))
        opt: Optimizer = Adam(lr=self.config.traininglr)  # type: ignore
        self.model.compile(optimizer=opt, loss=self.config.training_loss) # type: ignore
        self.model.fit([X_train, X_train], Y_train,
                       epochs=self.config.epochs_training,
                       batch_size=self.config.batch_size_training,
                       shuffle=self.config.shuffle,
                       callbacks=[h, rlr, checkpoint],  # , tensorboard],
                       validation_data=[[X_test, X_test], Y_test])

        print(self.model.summary())
        if self.config.plot_training:
            plt.plot(h.history["loss"], label="Loss")
            plt.plot(h.history["val_loss"], label="Val_Loss")
            plt.yscale("log")
            plt.legend()

        self.model.save(self.config.modelPath)

    def smiles2latent(self, save=True):
        self.smiles2latent_model = Model(self.encoder_prop['encoder_inputs'],
                                         self.encoder_prop['encoder_neck_outputs'])
        if save:
            self.smiles2latent_model.save(self.config.sm2lat_path)
        return self.smiles2latent_model

    def latent2states(self, save=True):
        latent_input = Input(shape=(self.config.latent_dim,))
        # reuse_layers
        state_h_decoded_2 = self.decoder_prop['decode_h'](latent_input)
        state_c_decoded_2 = self.decoder_prop['decode_c'](latent_input)
        self.latent2states_model = Model(
            latent_input, [state_h_decoded_2, state_c_decoded_2])
        if save:
            self.latent2states_model.save(self.config.lat2states_path)
        return self.latent2states_model

    def sample_Model(self, save=True):
        # Last one is special, we need to change it to stateful, and change the input shape
        inf_decoder_inputs = Input(batch_shape=(1, 1, self.input_shape[1]))
        inf_decoder_lstm = LSTM(self.config.lstm_dim,
                                return_sequences=True,
                                stateful=True)
        inf_decoder_outputs = inf_decoder_lstm(inf_decoder_inputs)
        inf_decoder_dense = Dense(self.output_dim, activation='softmax')
        inf_decoder_outputs = inf_decoder_dense(inf_decoder_outputs)
        self.sampleModel = Model(inf_decoder_inputs, inf_decoder_outputs)

        # Transfer Weights
        for i in range(1, 3):
            self.sampleModel.layers[i].set_weights(
                self.model.layers[i + 6].get_weights())

        self.sampleModel.summary()

        if save:
            self.sampleModel.save(self.config.sample_model_path)
        return self.sampleModel

    def latent2smiles(self, latent):
        # decode states and set Reset the LSTM cells with them
        states = self.latent2states_model.predict(latent)
        self.sampleModel.layers[1].reset_states(states=[states[0], states[1]])
        # Prepare the input char
        startidx = self.char2int["G"]
        # input_shape[0] = nchars
        samplevec = np.zeros((1, 1, self.input_shape[1]))
        samplevec[0, 0, startidx] = 1
        smiles = ""
        # Loop to predict next char
        for i in range(self.input_shape[0]):
            o = self.sampleModel.predict(samplevec)
            sampleidx = np.argmax(o)
            samplechar = self.int2char[sampleidx]
            if samplechar != "E":
                smiles = smiles + self.int2char[sampleidx]
                samplevec = np.zeros((1, 1, self.input_shape[1]))
                samplevec[0, 0, sampleidx] = 1
            else:
                break
        return smiles

    def finetune(self, X_train, Y_train, save=True):
        history = self.model.fit(
            [X_train, X_train], Y_train,
            epochs=self.config.ft_epochs,
            verbose=self.config.ft_verbose,
            batch_size=self.config.ft_batch_size
        )
        if save:
            self.model.save(self.config.ft_model_path)
        return self.model

    # ajustar para novo vocabularymanager
    def interpolateLatentSpace(self, latent):
        # Interpolation test in latent_space
        i = 0
        j = 2
        latent1 = latent[j:j + 1]
        latent0 = latent[i:i + 1]
        mols1 = []
        smiles1 = []
        ratios = np.linspace(0, 1, 5)
        for r in ratios:
            # print r
            rlatent = (1.0 - r) * latent0 + r * latent1
            smiles = self.latent2smiles(rlatent)
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                mols1.append(mol)
                smiles1.append(smiles)
            else:
                print(smiles)

        return mols1, smiles1

    def loadModels(self):
        self.model = load_model(self.config.ft_model_path)
        opt: Optimizer = Adam(lr=self.config.traininglr)  # type: ignore
        self.model.compile(optimizer=opt, loss=self.config.training_loss)

        self.smiles2latent_model = load_model(self.config.sm2lat_path)
        self.latent2states_model = load_model(self.config.lat2states_path)
        self.sampleModel = load_model(self.config.sample_model_path)
