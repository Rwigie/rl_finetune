import torch


class mlp(torch.nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_sizes=(64, 64, 64), activation=torch.nn.ReLU):
        super(mlp, self).__init__()
        layers = []
        last_dim = obs_dim
        for hidden_size in hidden_sizes:
            layers.append(torch.nn.Linear(last_dim, hidden_size))
            layers.append(activation())
            last_dim = hidden_size
        self.model = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)