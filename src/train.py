import torch
from torch.utils.data import DataLoader, Subset
from dataset import AudioDataset
from train_cnn import NeuralNetwork
from train_cnn import device


# Initialization Data and model
dataset = AudioDataset("data/processed/audio_cqt/track01_cqt.npy", "data/processed/midi_matrix/matrix.npy")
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

for epoch in range(2):  # loop over the dataset multiple times

    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, targets = data

        # zero the parameter gradients
        optimizer.zero_grad()
        targets = targets[:, :88, :]
        # forward + backward + optimize
        outputs = model(inputs)

        loss = loss_function(outputs, targets)
        loss.backward()
        optimizer.step()

print('Finished Training')
torch.save(model.state_dict(), "piano_transcriber_model.pth")


