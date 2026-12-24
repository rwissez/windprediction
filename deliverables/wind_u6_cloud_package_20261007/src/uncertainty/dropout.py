from torch import nn


class MCDropout(nn.Dropout):
    """Dropout layer explicitly enabled during stochastic inference."""
