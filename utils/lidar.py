"""LiDAR calibration and point cloud processing utilities."""

import numpy as np


# ==================== Calibration ====================


def parse_calib_file(calib_path):
    """Parse calibration file containing camera and LiDAR parameters."""
    calib_data = {}

    try:
        with open(calib_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            key, values = line.split(":", 1)
            key = key.strip()
            values = [float(v) for v in values.strip().split()]

            shape_map = {
                "cam_K": (3, 3),
                "cam_RT": (4, 4),
                "lidar_R": (3, 3),
                "lidar_T": (3, 1),
            }
            if key in shape_map:
                calib_data[key] = np.array(values).reshape(shape_map[key])

        return calib_data

    except Exception as e:
        print(f"Error parsing calibration file {calib_path}: {e}")
        return {
            "cam_K": np.eye(3),
            "cam_RT": np.eye(4),
            "lidar_R": np.eye(3),
            "lidar_T": np.zeros((3, 1)),
        }


# ==================== Projection ====================


def project_lidar_to_camera(points, calib_data):
    """Project LiDAR points to camera coordinate system and filter by FOV."""
    if len(points) == 0:
        return points, np.zeros((0, 2))

    cam_K = calib_data["cam_K"]
    cam_RT = calib_data["cam_RT"]
    lidar_R = calib_data["lidar_R"]
    lidar_T = calib_data["lidar_T"]

    pts_lidar = points[:, :3]
    intensities = points[:, 3:4]

    # LiDAR -> world -> camera
    pts_world = (lidar_R @ pts_lidar.T).T + lidar_T.T
    pts_world_hom = np.concatenate([pts_world, np.ones((len(pts_world), 1))], axis=1)
    pts_cam_hom = (cam_RT @ pts_world_hom.T).T
    pts_cam = pts_cam_hom[:, :3]

    mask_in_front = pts_cam[:, 2] > 0.1

    # Camera -> image
    pts_img = (cam_K @ pts_cam.T).T
    pts_img[:, 0] /= pts_img[:, 2]
    pts_img[:, 1] /= pts_img[:, 2]
    pixel_coords = pts_img[:, :2]

    img_width = int(cam_K[0, 2] * 2)
    img_height = int(cam_K[1, 2] * 2)

    mask_in_image = (
        (pixel_coords[:, 0] >= 0)
        & (pixel_coords[:, 0] < img_width)
        & (pixel_coords[:, 1] >= 0)
        & (pixel_coords[:, 1] < img_height)
    )

    valid_mask = mask_in_front & mask_in_image
    filtered_points = np.concatenate(
        [pts_cam[valid_mask], intensities[valid_mask]], axis=1
    )
    filtered_pixel_coords = pixel_coords[valid_mask]

    return filtered_points, filtered_pixel_coords


def crop_points_to_fov(points, calib_data, fov_config=None):
    """Crop LiDAR points to camera field of view."""
    if fov_config is None:
        fov_config = {
            "min_depth": 0.1,
            "max_depth": 80.0,
            "fov_horizontal": 120,
            "fov_vertical": 60,
        }

    filtered_points, _ = project_lidar_to_camera(points, calib_data)

    if len(filtered_points) == 0:
        return filtered_points

    depths = np.linalg.norm(filtered_points[:, :3], axis=1)
    depth_mask = (depths >= fov_config["min_depth"]) & (
        depths <= fov_config["max_depth"]
    )

    return filtered_points[depth_mask]


# ==================== Point Cloud I/O & Voxelization ====================


def load_lidar_bin(filepath):
    """Load LiDAR .bin file with flexible format detection."""
    try:
        data = np.fromfile(filepath, dtype=np.float32)

        if len(data) % 4 == 0:
            points = data.reshape(-1, 4)
        elif len(data) % 3 == 0:
            points = data.reshape(-1, 3)
            intensity = np.ones((points.shape[0], 1), dtype=np.float32)
            points = np.concatenate([points, intensity], axis=1)
        else:
            n_points = len(data) // 4
            points = data[: n_points * 4].reshape(-1, 4)

        return points
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return np.zeros((0, 4), dtype=np.float32)


def voxelize_point_cloud(
    points, voxel_size, point_cloud_range, max_points=35, max_voxels=12000
):
    """Voxelize point cloud into fixed-size tensors."""
    empty_result = (
        np.zeros((max_voxels, max_points, 4), dtype=np.float32),
        np.zeros((max_voxels, 3), dtype=np.int32),
        np.zeros(max_voxels, dtype=np.int32),
    )

    if len(points) == 0:
        return empty_result

    # Filter to range
    mask = (
        (points[:, 0] >= point_cloud_range[0])
        & (points[:, 0] < point_cloud_range[3])
        & (points[:, 1] >= point_cloud_range[1])
        & (points[:, 1] < point_cloud_range[4])
        & (points[:, 2] >= point_cloud_range[2])
        & (points[:, 2] < point_cloud_range[5])
    )
    points = points[mask]

    if len(points) == 0:
        return empty_result

    # Compute voxel coordinates
    voxel_coords = np.floor(
        (points[:, :3] - np.array(point_cloud_range[:3])) / np.array(voxel_size)
    ).astype(np.int32)

    # Group points by voxel
    voxel_dict = {}
    for i, coord in enumerate(voxel_coords):
        coord_tuple = tuple(coord)
        if coord_tuple not in voxel_dict:
            voxel_dict[coord_tuple] = []
        if len(voxel_dict[coord_tuple]) < max_points:
            voxel_dict[coord_tuple].append(points[i])

    voxel_list = list(voxel_dict.items())[:max_voxels]

    # Pack into arrays
    voxel_features = np.zeros((max_voxels, max_points, 4), dtype=np.float32)
    voxel_coords_out = np.zeros((max_voxels, 3), dtype=np.int32)
    num_points_out = np.zeros(max_voxels, dtype=np.int32)

    for i, (coord, point_list) in enumerate(voxel_list):
        num_pts = len(point_list)
        voxel_features[i, :num_pts] = np.array(point_list)
        voxel_coords_out[i] = coord
        num_points_out[i] = num_pts

    return voxel_features, voxel_coords_out, num_points_out
