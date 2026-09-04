import torch
import torchvision.models as models
import numpy as np
from cnn import NeuralNetwork
from pathlib import Path
from matrix_to_midi import matrix_to_midi


def inference(cqt_matrix_path: Path, weights: Path,threshold: float):
    """
        Prediction of the midi matrix by the Convolutive Neural Network.
        
        Args:
            cqt_matrix_path: Path to the cqt matrix file.
            weights: Path to the model weights.
            threshold: Boundary use to decide if a note is active or no.
        """
    cqt_matrix = np.load(cqt_matrix_path)
    cqt_matrix = torch.from_numpy(cqt_matrix).unsqueeze(0).unsqueeze(0)

    model = NeuralNetwork()
    # Load the weigths into the network
    model.load_state_dict(torch.load(weights, map_location=torch.device('cpu'))) 
    model.eval()

    with torch.no_grad():
        output = model(cqt_matrix)
        
    # Transform the output between 0 and 1
    probs = torch.sigmoid(output)

    print(f"Min: {probs.min().item():.4f}")
    print(f"Max: {probs.max().item():.4f}")
    print(f"Mean: {probs.mean().item():.4f}")

    binary_predictions = (probs > threshold).float().squeeze(0)

    matrix_to_midi(torch.Tensor.numpy(binary_predictions), cqt_matrix_path)
    
inference(Path("data/processed/audio_cqt/MIDI-Unprocessed_01_R1_2006_01-09_ORIG_MID--AUDIO_01_R1_2006_02_Track02_wav.npy"), 
          Path("data/model/model_best_17"), 0.50)