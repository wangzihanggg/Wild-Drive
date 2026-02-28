"""GRU-based Generative Planner.

Paper: "map the LLM planning tokens s to the action latent space z using two MLP
layers, and decode multimodal trajectories from z with a GRU decoder."

Pipeline:
    planning_tokens [B, num_planning_tokens, D]
        → MLP → latent z [B, gru_hidden]
        → GRU decode → 4 waypoints [B, 4, 4] (x, y, z, yaw)
"""

import torch
import torch.nn as nn


class TrajectoryPlanner(nn.Module):
    """Decode planning tokens from LLM into future waypoints via GRU."""

    def __init__(
        self,
        llm_hidden_dim,
        num_planning_tokens=4,
        gru_hidden=256,
        gru_layers=2,
        num_waypoints=4,
        waypoint_dim=4,     # (x, y, z, yaw)
    ):
        super().__init__()
        self.num_waypoints = num_waypoints
        self.waypoint_dim = waypoint_dim
        self.gru_hidden = gru_hidden

        # Planning tokens → latent z (two MLP layers as per paper)
        self.token_pool = nn.Sequential(
            nn.Linear(llm_hidden_dim * num_planning_tokens, llm_hidden_dim),
            nn.ReLU(),
            nn.Linear(llm_hidden_dim, gru_hidden),
            nn.ReLU(),
        )

        # GRU decoder: auto-regressively decode waypoints
        self.gru = nn.GRU(
            input_size=waypoint_dim,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
        )

        # GRU hidden → waypoint prediction
        self.output_head = nn.Linear(gru_hidden, waypoint_dim)

        # Learnable start token (current pose = origin)
        self.start_token = nn.Parameter(torch.zeros(1, 1, waypoint_dim))

    def forward(self, planning_tokens):
        """
        Args:
            planning_tokens: [B, num_planning_tokens, D] from LLM hidden states

        Returns:
            waypoints: [B, num_waypoints, waypoint_dim]  predicted (x, y, z, yaw)
        """
        B = planning_tokens.shape[0]

        # Flatten and project to latent z
        z = self.token_pool(planning_tokens.reshape(B, -1))  # [B, gru_hidden]

        # z → GRU initial hidden state: [num_layers, B, gru_hidden]
        h0 = z.unsqueeze(0).expand(self.gru.num_layers, -1, -1).contiguous()

        # Auto-regressive decoding
        gru_input = self.start_token.expand(B, -1, -1)  # [B, 1, waypoint_dim]
        h = h0

        waypoints = []
        for _ in range(self.num_waypoints):
            output, h = self.gru(gru_input, h)          # output: [B, 1, gru_hidden]
            wp = self.output_head(output)                # [B, 1, waypoint_dim]
            waypoints.append(wp)
            gru_input = wp  # feed prediction as next input (auto-regressive)

        waypoints = torch.cat(waypoints, dim=1)  # [B, num_waypoints, waypoint_dim]
        return waypoints