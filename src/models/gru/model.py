"""GRU model for one-step-ahead wind-speed prediction."""

from torch import nn


class GRURegressor(nn.Module):
    """Encode a sequence of 11-feature observations and predict next-step sknt."""

    def __init__(self, input_size: int = 11, hidden_size_1: int = 64,
                 hidden_size_2: int = 32, dropout: float = 0.2,
                 output_size: int = 1) -> None:
        super().__init__()
        self.gru1 = nn.GRU(input_size=input_size, hidden_size=hidden_size_1,
                           batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(input_size=hidden_size_1, hidden_size=hidden_size_2,
                           batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size_2, output_size)

    def forward(self, x):
        sequence, _ = self.gru1(x)
        sequence = self.dropout1(sequence)
        _, hidden = self.gru2(sequence)
        last_hidden = self.dropout2(hidden[-1])
        return self.fc(last_hidden).squeeze(-1)


