import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


# Ορισμός της αρχιτεκτονικής
class ChurnNN(nn.Module):
    def __init__(self, input_dim):
        super(ChurnNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),  # Για αποφυγή overfitting
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Για binary classification (0-1)
        )

    def forward(self, x):
        return self.net(x)


def train_neural_network(X_train, y_train, X_val, y_val):
    # Μετατροπή των δεδομένων σε PyTorch Tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32).view(-1, 1)

    # Δημιουργία DataLoader
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)

    model = ChurnNN(X_train.shape[1])
    criterion = nn.BCELoss()  # Loss function για binary προβλήματα
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_losses, val_losses = [], []
    epochs = 100
    patience = 10
    best_loss = float('inf')
    counter = 0

    print("\n--- Training Neural Network ---")
    for epoch in range(epochs):
        model.train()
        batch_loss = 0
        for b_x, b_y in train_loader:
            optimizer.zero_grad()
            outputs = model(b_x)
            loss = criterion(outputs, b_y)
            loss.backward()
            optimizer.step()
            batch_loss += loss.item()

        train_losses.append(batch_loss / len(train_loader))

        # Validation & Early Stopping
        model.eval()
        with torch.no_grad():
            v_loss = criterion(model(X_val_t), y_val_t).item()
            val_losses.append(v_loss)

            if v_loss < best_loss:
                best_loss = v_loss
                torch.save(model, 'models/neural_network.pt')
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

    # Plot Loss Curves
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Neural Network Loss History')
    plt.legend()
    plt.show()

    return model