import torch
import torchvision.models as models
import numpy as np
from cnn import NeuralNetwork
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from dataset import AudioDataset


def evaluate(model_path: Path, threshold: float):
    """
    Calculate the model metric (Precision, Recall, F1-score)
    
    Args:
        model_path: Path to the model file.
        threshold: Boundary use to choose if a note is active or no.
    """
    
    dataset = AudioDataset(Path("data/processed/audio_cqt"), Path("data/processed/midi_matrix"))

    train_loader = DataLoader(dataset, batch_size=4, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NeuralNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    tp = 0
    fp = 0
    fn = 0

    with torch.no_grad():
        for i, data in enumerate(train_loader):
            # Every data instance is an input + label pair
            input, label = data
            input = input.to(device)
            label = label.to(device)
            output = model(input)
            
            probs = torch.sigmoid(output)
            preds = (probs > threshold).float()

            # 3. Calcul des métriques sur ce batch
            tp += ((preds == 1) & (label == 1)).sum().item()
            fp += ((preds == 1) & (label == 0)).sum().item()
            fn += ((preds == 0) & (label == 1)).sum().item()
            
            
    precision = tp/(tp+fp)
    recall = tp/(tp+fn)
    f1_score = 2*((precision*recall)/(precision+recall))

    print(f'Threshold = {threshold}, Precision = {precision}, Recall = {recall}, F1-Score = {f1_score}')
    
evaluate(Path("data/model/model_best_17"), 0.25)