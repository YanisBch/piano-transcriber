import torch
from torch.utils.data import DataLoader, Subset
from dataset import AudioDataset
from cnn import NeuralNetwork
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime


# Initialization Data and model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = AudioDataset(Path("data/processed/audio_cqt"), Path("data/processed/midi_matrix"))
total_segments = len(dataset)

train_index = int(0.8*total_segments)
train_indices = [i for i in range(0, train_index)]
validation_indices = [i for i in range(train_index, total_segments)]

train_set = Subset(dataset, train_indices)
val_set = Subset(dataset, validation_indices)

train_loader = DataLoader(train_set, batch_size=4, shuffle=True)   # Shuffle actif pour le train
validation_loader   = DataLoader(val_set, batch_size=4, shuffle=False)

model = NeuralNetwork().to(device)

# Define Loss Function and optimizer
loss_function = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training Loop
def train_one_epoch(epoch_index):
    running_loss = 0.
    last_loss = 0.


    for i, data in enumerate(train_loader):

        inputs, labels = data

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        
        outputs = model(inputs)

        loss = loss_function(outputs, labels)
        loss.backward()

        optimizer.step()

        running_loss += loss.item()
        avg_train_loss = running_loss / (i + 1)

    return avg_train_loss

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
epoch_number = 0

EPOCHS = 20

best_vloss = 1_000_000.

for epoch in range(EPOCHS):
    print(f'EPOCH {epoch_number + 1}:')

    model.train(True)
    avg_loss = train_one_epoch(epoch_number)

    running_vloss = 0.0

    model.eval()

    with torch.no_grad():
        for i, vdata in enumerate(validation_loader):
            vinputs, vlabels = vdata
            vinputs = vinputs.to(device)
            vlabels = vlabels.to(device)
            voutputs = model(vinputs)
            vloss = loss_function(voutputs, vlabels)
            running_vloss += vloss.item()

    avg_vloss = running_vloss / (i + 1)
    print(f'LOSS train {avg_loss} valid {avg_vloss}')

    if avg_vloss < best_vloss:
        best_vloss = avg_vloss
        model_path = f'data/model/model_{timestamp}_{epoch_number}'
        torch.save(model.state_dict(), model_path)

    epoch_number += 1



