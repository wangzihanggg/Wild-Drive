"""VLM: Vision-LiDAR-Language Model with MoRo-Former fusion."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from config import VLMConfig
from models.moroformer import MoRoFormer
from models.voxelnet import VoxelNet
from models.planner import TrajectoryPlanner


class VLM(PreTrainedModel):
    config_class = VLMConfig

    def __init__(self, config: VLMConfig):
        super().__init__(config)
        self.config = config

        # ---------- backbone ----------
        self.vision_model = AutoModel.from_pretrained(config.vision_model_path)
        self.processor = AutoImageProcessor.from_pretrained(config.vision_model_path)
        self.llm_model = AutoModelForCausalLM.from_pretrained(config.llm_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_path)

        # Register special tokens so they tokenize as single IDs
        special_tokens = {"additional_special_tokens": ["<|image_pad|>", "<|plan_pad|>"]}
        num_added = self.tokenizer.add_special_tokens(special_tokens)
        if num_added > 0:
            self.llm_model.resize_token_embeddings(len(self.tokenizer))
            print(f"[VLM] Added {num_added} special tokens, vocab size = {len(self.tokenizer)}")

        vision_hidden = self.vision_model.config.hidden_size
        llm_hidden = self.llm_model.config.hidden_size

        # ---------- LiDAR branch ----------
        if config.use_lidar:
            self.lidar_model = VoxelNet(
                in_channels=4,
                vfe_layers=(32, 128),
                output_channels=config.lidar_feature_dim,
                voxel_size=(0.2, 0.2, 0.4),
                point_cloud_range=(-20, 0.1, -3, 20, 80, 5),
            )
            self.camera_proj = nn.Sequential(
                nn.Conv2d(vision_hidden, llm_hidden, kernel_size=1),
                nn.BatchNorm2d(llm_hidden),
                nn.ReLU(),
            )
            self.lidar_proj = nn.Sequential(
                nn.Conv2d(config.lidar_feature_dim, llm_hidden, kernel_size=1),
                nn.BatchNorm2d(llm_hidden),
                nn.ReLU(),
            )

            if config.use_moroformer and config.fusion_method == "moroformer":
                self.moroformer = MoRoFormer(
                    hidden_dim=llm_hidden,
                    num_tasks=5,
                    queries_per_task=64,
                    num_heads=8,
                    num_layers=2,
                    tokens_per_branch=4,  # each expert branch per task → 4 tokens
                    # total = 5 tasks × 3 experts × 4 = 60 tokens
                )
                config.image_pad_num_actual = self.moroformer.num_output_tokens
                print(f"[MoRo-Former] Output tokens: {config.image_pad_num_actual}")
            else:
                config.image_pad_num_actual = config.image_pad_num
                self.simple_fusion = nn.Sequential(
                    nn.Linear(llm_hidden * 2, llm_hidden),
                    nn.LayerNorm(llm_hidden),
                )
        else:
            config.image_pad_num_actual = config.image_pad_num

        # ---------- vision-only projector ----------
        self.linear1 = nn.Linear(vision_hidden * 4, llm_hidden)
        self.linear2 = nn.Linear(llm_hidden, llm_hidden)

        # Also used in vision-only fallback
        if not config.use_lidar:
            self.camera_proj = nn.Sequential(
                nn.Conv2d(vision_hidden, llm_hidden, kernel_size=1),
                nn.BatchNorm2d(llm_hidden),
                nn.ReLU(),
            )

        # ---------- freeze ----------
        if config.freeze_vision_model:
            for p in self.vision_model.parameters():
                p.requires_grad = False
        if config.freeze_llm_model:
            for p in self.llm_model.parameters():
                p.requires_grad = False

        # ---------- planning head ----------
        if config.use_planning:
            self.planner = TrajectoryPlanner(
                llm_hidden_dim=llm_hidden,
                num_planning_tokens=config.num_planning_tokens,
                gru_hidden=config.planning_gru_hidden,
                gru_layers=config.planning_gru_layers,
                num_waypoints=config.planning_waypoints,
                waypoint_dim=config.planning_waypoint_dim,
            )
            print(f"[VLM] Planning head: {config.num_planning_tokens} tokens → "
                  f"{config.planning_waypoints} waypoints")

        print(f"[VLM] image_pad_num_actual = {config.image_pad_num_actual}")

    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids,
        labels,
        pixel_values,
        attention_mask=None,
        voxel_features=None,
        voxel_coords=None,
        num_points=None,
        gt_waypoints=None,          # [B, 4, 4] ground truth (x, y, z, yaw)
    ):
        text_embeds = self.llm_model.get_input_embeddings()(input_ids)

        # --- vision encoding ---
        image_embeds = self.vision_model(pixel_values).last_hidden_state[:, 1:, :]
        b, t, c = image_embeds.shape
        if t == 255:
            pad = torch.zeros(b, 1, c, device=image_embeds.device, dtype=image_embeds.dtype)
            image_embeds = torch.cat([image_embeds, pad], dim=1)
            camera_features = image_embeds.view(b, 16, 16, c).permute(0, 3, 1, 2)
        else:
            h = w = int(t**0.5)
            camera_features = image_embeds.view(b, h, w, c).permute(0, 3, 1, 2)

        # --- fusion ---
        if self.config.use_lidar and voxel_features is not None:
            camera_proj = self.camera_proj(camera_features)
            lidar_bev = self.lidar_model(voxel_features, voxel_coords, num_points)
            lidar_proj = self.lidar_proj(lidar_bev)

            if self.config.use_moroformer and self.config.fusion_method == "moroformer":
                image_embeds = self.moroformer(lidar_proj, camera_proj)
            else:
                lidar_flat = lidar_proj.flatten(2).permute(0, 2, 1).mean(1, keepdim=True)
                cam_flat = camera_proj.flatten(2).permute(0, 2, 1).mean(1, keepdim=True)
                fused = self.simple_fusion(torch.cat([lidar_flat, cam_flat], dim=-1))
                image_embeds = fused.expand(-1, self.config.image_pad_num_actual, -1)
        else:
            camera_proj = self.camera_proj(camera_features)
            cam_flat = F.adaptive_avg_pool1d(
                camera_proj.flatten(2), self.config.image_pad_num_actual
            )
            image_embeds = cam_flat.permute(0, 2, 1)

        text_embeds = text_embeds.to(image_embeds.dtype)
        inputs_embeds = self._merge_embeddings(text_embeds, image_embeds, input_ids)

        # --- LLM forward (get hidden states for planning tokens) ---
        llm_outputs = self.llm_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=self.config.use_planning,
        )
        logits = llm_outputs[0]

        # --- Language modeling loss ---
        lm_loss = None
        if labels is not None:
            lm_loss = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)(
                logits.view(-1, logits.size(-1)),
                labels.view(-1).to(logits.device),
            )

        # --- Planning loss ---
        planning_loss = None
        pred_waypoints = None
        if self.config.use_planning and gt_waypoints is not None:
            # Extract hidden states at <|plan_pad|> positions
            plan_token_id = self.tokenizer("<|plan_pad|>")["input_ids"][0]
            plan_batch_idx, plan_seq_idx = torch.where(input_ids == plan_token_id)

            num_plan = self.config.num_planning_tokens
            if len(plan_batch_idx) == b * num_plan:
                # Get last layer hidden states at planning positions
                hidden_states = llm_outputs.hidden_states[-1]  # [B, seq_len, D]
                plan_hidden = hidden_states[plan_batch_idx, plan_seq_idx]  # [B*num_plan, D]
                plan_hidden = plan_hidden.view(b, num_plan, -1)  # [B, num_plan, D]

                # GRU planner
                pred_waypoints = self.planner(plan_hidden)  # [B, 4, 4]

                # L1 loss on waypoints
                planning_loss = F.smooth_l1_loss(
                    pred_waypoints,
                    gt_waypoints.to(pred_waypoints.dtype).to(pred_waypoints.device),
                )
            else:
                print(f"[WARNING] Plan token mismatch: expected {b * num_plan}, "
                      f"got {len(plan_batch_idx)}")

        # --- Combined loss ---
        loss = lm_loss
        if planning_loss is not None and loss is not None:
            loss = loss + self.config.planning_loss_weight * planning_loss
        elif planning_loss is not None:
            loss = planning_loss

        return CausalLMOutputWithPast(loss=loss, logits=logits)

    # ------------------------------------------------------------------
    def _merge_embeddings(self, text_embeds, image_embeds, input_ids):
        """Replace <|image_pad|> tokens in text_embeds with image_embeds."""
        b, t, c = image_embeds.shape
        pad_token_id = self.tokenizer("<|image_pad|>")["input_ids"][0]
        batch_idx, seq_idx = torch.where(input_ids == pad_token_id)

        n_pad = len(batch_idx)
        n_img = b * t
        if n_pad != n_img:
            print(f"[WARNING] Token mismatch: {n_pad} pad vs {n_img} image tokens")
            if n_pad > n_img:
                batch_idx = batch_idx[:n_img]
                seq_idx = seq_idx[:n_img]
            else:
                img_flat = image_embeds.reshape(-1, c)[:n_pad]
                text_embeds[batch_idx, seq_idx] = img_flat
                return text_embeds

        text_embeds[batch_idx, seq_idx] = image_embeds.reshape(-1, c)
        return text_embeds