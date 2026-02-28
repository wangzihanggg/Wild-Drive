"""Dataset and DataCollator for VLM training with planning."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.lidar import (
    crop_points_to_fov,
    load_lidar_bin,
    parse_calib_file,
    voxelize_point_cloud,
)

# Waypoint keys in order
WAYPOINT_KEYS = ["1s", "2s", "5s", "10s"]


class VLMDataset(Dataset):
    """Multi-modal dataset: image + (optional) LiDAR + text + planning waypoints."""

    VOXEL_SIZE = (0.2, 0.2, 0.4)
    POINT_CLOUD_RANGE = (-20, 0.1, -3, 20, 80, 5)
    MAX_POINTS_PER_VOXEL = 35
    MAX_VOXELS = 8000

    def __init__(self, data_root, data_path, tokenizer, processor, config):
        super().__init__()
        self.data_root = Path(data_root)
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        with open(data_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)

        print(f"Loaded {len(self.samples)} samples from {data_path}")
        print(f"[Dataset] image_pad_num_actual = {self.config.image_pad_num_actual}")
        print(f"[Dataset] use_planning = {self.config.use_planning}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        # ---------- paths ----------
        image_rel = sample["image"]
        parts = Path(image_rel).parts
        seq_name = parts[2]
        timestamp = Path(image_rel).stem
        image_path = self.data_root / image_rel

        # ---------- text (with image + plan padding) ----------
        input_ids, labels = self._build_text(sample["conversations"])

        # ---------- image ----------
        pixel_values = self._load_image(image_path)

        result = {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixel_values,
        }

        # ---------- lidar ----------
        if self.config.use_lidar and sample.get("lidar"):
            vf, vc, np_ = self._load_lidar(sample["lidar"], parts, seq_name, timestamp)
            result["voxel_features"] = torch.from_numpy(vf)
            result["voxel_coords"] = torch.from_numpy(vc)
            result["num_points"] = torch.from_numpy(np_)

        # ---------- planning waypoints ----------
        if self.config.use_planning:
            gt_waypoints = self._load_waypoints(parts, seq_name, timestamp)
            result["gt_waypoints"] = gt_waypoints

        return result

    # ------------------------------------------------------------------
    def _build_text(self, conversations):
        """Convert conversations → (input_ids, labels) with image + plan padding."""
        messages = []
        for conv in conversations[:-1]:
            role = {"system": "system", "human": "user"}.get(conv["from"], conv["from"])
            messages.append({"role": role, "content": conv["value"]})

        image_pad_num = self.config.image_pad_num_actual
        plan_pad_num = self.config.num_planning_tokens if self.config.use_planning else 0

        q_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ).replace("<image>", "<|image_pad|>" * image_pad_num)

        q_ids = self.tokenizer(q_text)["input_ids"]
        a_text = conversations[-1]["value"] + self.tokenizer.eos_token
        a_ids = self.tokenizer(a_text)["input_ids"]

        # Append planning tokens AFTER the answer (LLM processes full context first)
        # Note: we add (plan_pad_num + 1) tokens because the causal shift
        # (input_ids = all_ids[:-1]) will remove the last one,
        # leaving exactly plan_pad_num tokens in input_ids.
        if plan_pad_num > 0:
            plan_text = "<|plan_pad|>" * (plan_pad_num + 1)
            plan_ids = self.tokenizer(plan_text)["input_ids"]
        else:
            plan_ids = []

        # input_ids: [q_ids, a_ids, plan_ids]
        # labels:    [pad..., a_ids, pad...]  (plan positions are masked from LM loss)
        all_ids = q_ids + a_ids + plan_ids
        all_labels = (
            [self.tokenizer.pad_token_id] * len(q_ids)
            + a_ids
            + [self.tokenizer.pad_token_id] * len(plan_ids)
        )

        # Shift for causal LM
        input_ids = all_ids[:-1]
        labels = all_labels[1:]

        return input_ids, labels

    def _load_image(self, path):
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            image = Image.new("RGB", (224, 224), color="black")
        return self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

    def _load_lidar(self, lidar_rel, parts, seq_name, timestamp):
        lidar_path = self.data_root / lidar_rel
        empty = (
            np.zeros((self.MAX_VOXELS, self.MAX_POINTS_PER_VOXEL, 4), dtype=np.float32),
            np.zeros((self.MAX_VOXELS, 3), dtype=np.int32),
            np.zeros(self.MAX_VOXELS, dtype=np.int32),
        )
        try:
            calib_path = (
                self.data_root / parts[0] / parts[1] / seq_name / "calib" / f"{timestamp}.txt"
            )
            calib_data = parse_calib_file(calib_path)
            points = load_lidar_bin(lidar_path)

            if self.config.crop_lidar_to_fov and len(points) > 0:
                points = crop_points_to_fov(points, calib_data)

            return voxelize_point_cloud(
                points,
                self.VOXEL_SIZE,
                self.POINT_CLOUD_RANGE,
                self.MAX_POINTS_PER_VOXEL,
                self.MAX_VOXELS,
            )
        except Exception as e:
            print(f"Error processing lidar {lidar_path}: {e}")
            return empty

    def _load_waypoints(self, parts, seq_name, timestamp):
        """Load future waypoints from path_planning JSON.

        Returns:
            gt_waypoints: [4, 4] tensor  — 4 waypoints × (x, y, z, yaw)
        """
        # path_planning/<timestamp>.json sits alongside image_data/ in the sequence dir
        plan_path = (
            self.data_root / parts[0] / parts[1] / seq_name / "path_planning" / f"{timestamp}.json"
        )

        waypoints = np.zeros((4, 4), dtype=np.float32)  # default zeros

        try:
            with open(plan_path, "r") as f:
                plan_data = json.load(f)

            future = plan_data.get("future_waypoints", {})
            for i, key in enumerate(WAYPOINT_KEYS):
                if key in future:
                    rel = future[key]["relative"]
                    waypoints[i] = [rel["x"], rel["y"], rel["z"], rel["yaw"]]

        except FileNotFoundError:
            pass  # No planning data — return zeros
        except Exception as e:
            print(f"Error loading waypoints {plan_path}: {e}")

        return torch.from_numpy(waypoints)


class VLMDataCollator:
    """Pads input_ids / labels and stacks tensors for a batch."""

    def __init__(self, tokenizer, use_lidar=True, use_planning=True):
        self.tokenizer = tokenizer
        self.use_lidar = use_lidar
        self.use_planning = use_planning

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id

        input_ids, labels, pixel_values = [], [], []
        voxel_features, voxel_coords, num_points = [], [], []
        gt_waypoints = []

        for f in features:
            n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * n)
            labels.append(f["labels"] + [pad_id] * n)
            pixel_values.append(f["pixel_values"])

            if self.use_lidar:
                voxel_features.append(f["voxel_features"])
                voxel_coords.append(f["voxel_coords"])
                num_points.append(f["num_points"])

            if self.use_planning and "gt_waypoints" in f:
                gt_waypoints.append(f["gt_waypoints"])

        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "pixel_values": torch.stack(pixel_values),
        }

        if self.use_lidar:
            result["voxel_features"] = torch.stack(voxel_features)
            result["voxel_coords"] = torch.stack(voxel_coords)
            result["num_points"] = torch.stack(num_points)

        if self.use_planning and gt_waypoints:
            result["gt_waypoints"] = torch.stack(gt_waypoints)

        return result