"""VoxelNet: point cloud → BEV feature encoder."""

import torch
import torch.nn as nn


class VFELayer(nn.Module):
    """Voxel Feature Encoding Layer."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.units = out_channels // 2
        self.fcn = nn.Sequential(
            nn.Linear(in_channels, self.units),
            nn.BatchNorm1d(self.units),
            nn.ReLU(),
        )

    def forward(self, inputs, mask):
        B, N, C = inputs.shape
        pw_feat = self.fcn(inputs.view(-1, C)).view(B, N, -1)

        masked_pw = pw_feat * mask.unsqueeze(-1)
        agg_feat = masked_pw.sum(dim=1, keepdim=True) / (
            mask.sum(dim=1, keepdim=True).unsqueeze(-1) + 1e-5
        )
        agg_feat = agg_feat.expand(-1, N, -1)

        return torch.cat([pw_feat, agg_feat], dim=-1)


class VoxelFeatureExtractor(nn.Module):
    """Stacked VFE layers."""

    def __init__(self, in_channels=4, vfe_layers=(32, 128)):
        super().__init__()
        self.vfe_layers = nn.ModuleList()
        prev = in_channels
        for out in vfe_layers:
            self.vfe_layers.append(VFELayer(prev, out))
            prev = out
        self.final_channels = vfe_layers[-1]

    def forward(self, features, num_points):
        B, V, P, C = features.shape

        mask = torch.arange(P, device=features.device).unsqueeze(0).unsqueeze(0)
        mask = (mask < num_points.unsqueeze(-1)).float()

        output = features.view(B * V, P, C)
        mask = mask.view(B * V, P)

        for vfe in self.vfe_layers:
            output = vfe(output, mask)

        output = output * mask.unsqueeze(-1)
        voxel_features = output.max(dim=1)[0]
        return voxel_features.view(B, V, -1)


class ConvMiddleLayers(nn.Module):
    """3D Convolutional Middle Layers."""

    def __init__(self, in_channels=128, output_shape=(10, 400, 400)):
        super().__init__()
        self.output_shape = output_shape

        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=3, stride=(2, 1, 1), padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, stride=(1, 1, 1), padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, stride=(2, 1, 1), padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
        )

    def forward(self, voxel_features, coords):
        B, V, C = voxel_features.shape
        D, H, W = self.output_shape
        device = voxel_features.device

        spatial_features = torch.zeros(B, C, D, H, W, device=device)

        for b in range(B):
            valid_mask = (
                (coords[b, :, 0] >= 0)
                & (coords[b, :, 0] < D)
                & (coords[b, :, 1] >= 0)
                & (coords[b, :, 1] < H)
                & (coords[b, :, 2] >= 0)
                & (coords[b, :, 2] < W)
            )
            vc = coords[b][valid_mask].long()
            vf = voxel_features[b][valid_mask]
            if len(vc) > 0:
                spatial_features[b, :, vc[:, 0], vc[:, 1], vc[:, 2]] = vf.t()

        x = self.conv1(spatial_features)
        x = self.conv2(x)
        x = self.conv3(x)
        return x.mean(dim=2)  # collapse depth → BEV


class VoxelNet(nn.Module):
    """Complete VoxelNet: point cloud → BEV features [B, C, H, W]."""

    def __init__(
        self,
        in_channels=4,
        vfe_layers=(32, 128),
        output_channels=64,
        voxel_size=(0.2, 0.2, 0.4),
        point_cloud_range=(-40, -40, -3, 40, 40, 1),
    ):
        super().__init__()
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range

        self.vfe = VoxelFeatureExtractor(in_channels, vfe_layers)

        grid_size = [
            int((point_cloud_range[3] - point_cloud_range[0]) / voxel_size[0]),
            int((point_cloud_range[4] - point_cloud_range[1]) / voxel_size[1]),
            int((point_cloud_range[5] - point_cloud_range[2]) / voxel_size[2]),
        ]
        self.grid_size = grid_size

        self.middle = ConvMiddleLayers(
            vfe_layers[-1], output_shape=(grid_size[2], grid_size[1], grid_size[0])
        )
        self.bev_conv = nn.Sequential(
            nn.Conv2d(64, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
        )

    def forward(self, voxel_features, voxel_coords, num_points):
        voxel_feat = self.vfe(voxel_features, num_points)
        spatial_feat = self.middle(voxel_feat, voxel_coords)
        return self.bev_conv(spatial_feat)