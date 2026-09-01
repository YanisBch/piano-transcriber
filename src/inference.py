import torch
import torchvision.models as models
import numpy as np
from train_cnn import NeuralNetwork
from pathlib import Path


def inference(cqt_matrix_path: Path, weights: Path,threshold: float):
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

    binary_predictions = (probs > threshold).float()


