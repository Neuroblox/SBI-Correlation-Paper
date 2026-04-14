
#Plotting and visualisation of sbi Results

#Load the models


import pickle
'''
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Model
'''

import torch

from sbi import analysis as analysis
from sbi import utils as utils
from sbi.inference import NPE, simulate_for_sbi
from sbi.utils.user_input_checks import (
    check_sbi_inputs,
    process_prior,
    process_simulator,
)
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import json
from tqdm import tqdm

'''

def load_models(homedir, outdir, encoder_name, decoder_name, model_name, posterior_path):
    """
    Load the encoder, decoder, main model, and posterior.

    Parameters:
    homedir (str): Home directory path.
    outdir (str): Output directory path.
    encoder_name (str): Name of the encoder model.
    decoder_name (str): Name of the decoder model.
    model_name (str): Name of the main model.
    posterior_path (str): Path to the posterior model.

    Returns:
    encoder (Model): Loaded encoder model.
    decoder (Model): Loaded decoder model.
    model (Model): Loaded main model.
    posterior (torch.nn.Module): Loaded posterior model.
    """
    # Load the encoder and decoder
    encoder = keras.models.load_model(encoder_name)
    decoder = keras.models.load_model(decoder_name)

    # Load the main model
    model_fp = model_name
    model = keras.models.load_model(model_fp)

    # Load the posterior model
    posterior = torch.load(posterior_path, weights_only=False)

    return encoder, decoder, model, posterior

'''

class ModelHandler:
    """
    A class to handle loading and storing the decoder and posterior models.

    Attributes:
        decoder (keras.Model): The loaded decoder model.
        posterior (torch.nn.Module): The loaded posterior model.
    """

    def __init__(self, decoder_path, posterior_path):
        """
        Initialize the ModelHandler with the paths to the decoder and posterior models.

        Args:
            decoder_path (str): Path to the decoder model.
            posterior_path (str): Path to the posterior model.
        """
        self.decoder = self._load_decoder(decoder_path)
        self.posterior = self._load_posterior(posterior_path)

    def _load_decoder(self, decoder_path):
        """
        Load the decoder model from the given path.

        Args:
            decoder_path (str): Path to the decoder model.

        Returns:
            keras.Model: The loaded decoder model.
        """

        model = torch.jit.load(decoder_path)
        model.eval()
        print("Model loaded successfully.")

        return model

    def _load_posterior(self, posterior_path):
        """
        Load the posterior model from the given path.

        Args:
            posterior_path (str): Path to the posterior model.

        Returns:
            torch.nn.Module: The loaded posterior model.
        """
        model = torch.load(posterior_path, weights_only=False)
        return model

    def forward(self, x_input, num_samples):
        """
        Sample from the posterior and pass the samples through the decoder.

        Args:
            x (torch.Tensor): Input tensor for the posterior.
            num_samples (int): Number of samples to draw from the posterior.

        Returns:
            torch.Tensor: Decoded outputs.
        """
        # Sample from the posterior
        samples = [self.posterior.sample((num_samples,), x=i) for i in x_input]



        # Pass the samples through the decoder
        
        all_decoder_outputs = []

        # Iterate through each tensor in the samples with tqdm for progress monitoring
        for tensor in tqdm(samples, desc="Processing tensors"):
            tensor_outputs = []
            # Iterate through each row in the tensor with tqdm for progress monitoring
            for row in tqdm(tensor, desc="Processing rows", leave=False):
                # Convert the PyTorch tensor row to a NumPy array
                #print the type of row_np
                #print("Type of row_np:", type(row))
                #print("Shape of row_np:", row.shape)
                #print("Row_np:", row)
                # Run the decoder on the row
                output = self.decoder(row)  # Add batch dimension
                # Remove the batch dimension
                output_np = output.detach().numpy().squeeze(axis=0)
                tensor_outputs.append(output_np)
            # Convert the list of tensor outputs to a NumPy array and add to all_decoder_outputs
            all_decoder_outputs.append(np.array(tensor_outputs))

        print("Decoder outputs for each tensor:", all_decoder_outputs)

        # Convert all_decoder_outputs to a list of lists
        all_decoder_outputs_list = [tensor.tolist() for tensor in all_decoder_outputs]

        return all_decoder_outputs_list

'''
class ModelHandler_modern:
    """
    A class to handle loading and storing the decoder and posterior models.

    Attributes:
        decoder (keras.Model): The loaded decoder model.
        posterior (torch.nn.Module): The loaded posterior model.
    """

    def __init__(self, decoder_path, posterior_path):
        """
        Initialize the ModelHandler with the paths to the decoder and posterior models.

        Args:
            decoder_path (str): Path to the decoder model.
            posterior_path (str): Path to the posterior model.
        """
        self.decoder = self._load_decoder(decoder_path)
        self.posterior = self._load_posterior(posterior_path)

    def _load_decoder(self, decoder_path):
        """
        Load the decoder model from the given path.

        Args:
            decoder_path (str): Path to the decoder model.

        Returns:
            keras.Model: The loaded decoder model.
        """

        decoder = keras.models.load_model(decoder_path)
        print("Model loaded successfully.")

        return decoder

    def _load_posterior(self, posterior_path):
        """
        Load the posterior model from the given path.

        Args:
            posterior_path (str): Path to the posterior model.

        Returns:
            torch.nn.Module: The loaded posterior model.
        """
        return torch.load(posterior_path, weights_only=False)

    def forward(self, x_input, num_samples):
        """
        Sample from the posterior and pass the samples through the decoder.

        Args:
            x (torch.Tensor): Input tensor for the posterior.
            num_samples (int): Number of samples to draw from the posterior.

        Returns:
            torch.Tensor: Decoded outputs.
        """
        # Sample from the posterior



        samples = [self.posterior.sample((num_samples,), x=i) for i in x_input]


        # Pass the samples through the decoder
        
        all_decoder_outputs = []

        # Iterate through each tensor in the samples with tqdm for progress monitoring
        for tensor in tqdm(samples, desc="Processing tensors"):
            tensor_outputs = []
            # Iterate through each row in the tensor with tqdm for progress monitoring
            for row in tqdm(tensor, desc="Processing rows", leave=False):
                # Convert the PyTorch tensor row to a NumPy array
                row_np = row.numpy()
                # Run the decoder on the row
                output = self.decoder(tf.convert_to_tensor([row_np]))  # Add batch dimension
                # Remove the batch dimension
                output_np = output.numpy().squeeze(axis=0)
                tensor_outputs.append(output_np)
            # Convert the list of tensor outputs to a NumPy array and add to all_decoder_outputs
            all_decoder_outputs.append(np.array(tensor_outputs))

        print("Decoder outputs for each tensor:", all_decoder_outputs[0])

        # Convert all_decoder_outputs to a list of lists
        all_decoder_outputs_list = [[i[7] for i in tensor.tolist()] for tensor in all_decoder_outputs]

        return all_decoder_outputs_list
'''


# If this file is run directly, create a ModelHandler object
if __name__ == "__main__":

    DECODER_NAME = "/home/simon/Code/Sbi_analysis/coupled_ou/net_full_cnc_v2_4.pth"
    POSTERIOR_PATH = "/home/simon/Code/Sbi_analysis/coupled_ou/posterior_v2_4.pt"


    # Create the ModelHandler object
    model_handler = ModelHandler(DECODER_NAME, POSTERIOR_PATH)

    print("ModelHandler object created successfully.")
    print(f"Decoder Path: {DECODER_NAME}")
    print(f"Posterior Path: {POSTERIOR_PATH}")

    # get benchmark data
    INDICES = "/home/simon/Code/Sbi_analysis/Results/cncr2_seven_benchmark_x_v4.json"
    # If I do eight, I need to make it again

    # Load the data from a JSON file
    
    with open(INDICES, 'r') as file:
        indices = json.load(file)

    # Extract the x data and keep only the first seven elements of each array
    output_data = np.array([arr[:7] for arr in indices["selected_data"]])

    # test the forward function
    model_handler.forward(output_data, num_samples=100)

    print("Forward function executed successfully.")



# Testing the modern version

    DECODER_NAME =  "/home/simon/Code/Sbi_analysis/Models/cncr2_seven_decoder_v4"
    ENCODER_NAME = "/home/simon/Code/Sbi_analysis/Models/cncr2_seven_encoder_v4"
    POSTERIOR_PATH = "/home/simon/Code/Sbi_analysis/Models/cncr2_seven_posterior_v4.pt"
    # next part is temorary
    #POSTERIOR_PATH = "/home/simon/Code/Sbi_analysis/coupled_ou/posterior_v2_4.pt"



    output_data = np.array([arr[:7] for arr in indices["selected_data"]])
    # Create the ModelHandler object
    model_handler = ModelHandler_modern(DECODER_NAME, POSTERIOR_PATH)
    out = model_handler.forward(output_data, num_samples=100)
