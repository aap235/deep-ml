# --- cell 1 ---
import torch
import torch.nn as nn


class RegularizedMLP(nn.Module):
    """MLP with BatchNorm1d and Dropout for binary classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout_p: float = 0.3):
        super().__init__()
        # TODO: Build at least two hidden blocks:
        #   Linear -> BatchNorm1d -> ReLU (or similar) -> Dropout
        # Final layer: Linear to 1 logit.
        # Store layers on self (Sequential is fine).
        self.fc1 = nn.Linear(input_dim,  hidden_dim)
        self.norm1 = nn.BatchNorm1d( hidden_dim)
        self.dropout1 = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(hidden_dim,  hidden_dim)
        self.norm2 = nn.BatchNorm1d( hidden_dim)
        self.dropout2 = nn.Dropout(dropout_p)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.act = nn.ReLU()
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return shape (N,) logits for batch x of shape (N, input_dim)."""
        # TODO: run x through your network and squeeze the last dim if needed
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.norm2(x)
        x = self.act(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        return x.squeeze(-1)



def train_model(model, X_train, y_train, epochs=300, lr=3e-3):
    """Train model in-place with BCEWithLogitsLoss + Adam. Return model."""
    # TODO:
    # - criterion = nn.BCEWithLogitsLoss()
    # - optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # - loop epochs: zero_grad -> forward -> loss -> backward -> step
    # - y_train is float 0/1 with shape (N,)
    criterion = nn.BCEWithLogitsLoss()
    model = RegularizedMLP(input_dim = 10)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        y_hat = model(X_train)
        loss = criterion(y_hat, y_train)
        loss.backward()
        optimizer.step()
    return model