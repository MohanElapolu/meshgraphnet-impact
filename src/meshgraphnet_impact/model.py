
import torch
from torch import nn


def make_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_layers: int = 2,
) -> nn.Sequential:
    layers = []

    dimensions = (
        [input_dim]
        + [hidden_dim] * num_layers
        + [output_dim]
    )

    for i in range(len(dimensions) - 1):
        layers.append(
            nn.Linear(dimensions[i], dimensions[i + 1])
        )

        if i < len(dimensions) - 2:
            layers.append(nn.ReLU())

    return nn.Sequential(*layers)


class MessagePassingBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()

        self.edge_mlp = make_mlp(
            hidden_dim * 3,
            hidden_dim,
            hidden_dim,
        )

        self.node_mlp = make_mlp(
            hidden_dim * 2,
            hidden_dim,
            hidden_dim,
        )

        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        senders = edge_index[0]
        receivers = edge_index[1]

        edge_input = torch.cat(
            [
                node_features[senders],
                node_features[receivers],
                edge_features,
            ],
            dim=-1,
        )

        edge_update = self.edge_norm(
            self.edge_mlp(edge_input)
        )

        edge_features = edge_features + edge_update

        aggregated = torch.zeros_like(node_features)

        aggregated.index_add_(
            0,
            receivers,
            edge_features,
        )

        node_input = torch.cat(
            [node_features, aggregated],
            dim=-1,
        )

        node_update = self.node_norm(
            self.node_mlp(node_input)
        )

        node_features = node_features + node_update

        return node_features, edge_features


class MeshGraphNet(nn.Module):
    def __init__(
        self,
        node_input_dim: int = 19,
        edge_input_dim: int = 4,
        hidden_dim: int = 128,
        message_passing_steps: int = 10,
    ):
        super().__init__()

        self.node_encoder = nn.Sequential(
            make_mlp(node_input_dim, hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.edge_encoder = nn.Sequential(
            make_mlp(edge_input_dim, hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.processor = nn.ModuleList(
            [
                MessagePassingBlock(hidden_dim)
                for _ in range(message_passing_steps)
            ]
        )

        self.decoder = make_mlp(
            hidden_dim,
            hidden_dim,
            3,
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:

        # DataLoader batch_size=1 adds a leading dimension.
        if node_features.ndim == 3:
            node_features = node_features.squeeze(0)
            edge_index = edge_index.squeeze(0)
            edge_features = edge_features.squeeze(0)

        nodes = self.node_encoder(node_features)
        edges = self.edge_encoder(edge_features)

        for block in self.processor:
            nodes, edges = block(nodes, edges, edge_index)

        return self.decoder(nodes)