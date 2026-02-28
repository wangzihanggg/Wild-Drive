import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from transformers import PretrainedConfig


class VLMConfig(PretrainedConfig):
    model_type = "vlm_model"

    def __init__(
        self,
        llm_model_path="Qwen/Qwen2.5-0.5B-Instruct",
        vision_model_path="facebook/dinov3-base",
        freeze_vision_model=True,
        freeze_llm_model=True,
        image_pad_num=64,
        use_lidar=True,
        use_moroformer=True,
        lidar_feature_dim=64,
        fusion_method="moroformer",
        crop_lidar_to_fov=True,
        image_pad_num_actual=None,
        # Planning head
        use_planning=True,
        num_planning_tokens=4,          # tokens extracted from LLM for planning
        planning_waypoints=4,           # predict 4 future waypoints (1s, 2s, 5s, 10s)
        planning_waypoint_dim=4,        # (x, y, z, yaw) per waypoint
        planning_gru_hidden=256,
        planning_gru_layers=2,
        planning_loss_weight=0.3,
        **kwargs,
    ):
        self.llm_model_path = llm_model_path
        self.vision_model_path = vision_model_path
        self.freeze_vision_model = freeze_vision_model
        self.freeze_llm_model = freeze_llm_model
        self.image_pad_num = image_pad_num
        self.use_lidar = use_lidar
        self.use_moroformer = use_moroformer
        self.lidar_feature_dim = lidar_feature_dim
        self.fusion_method = fusion_method
        self.crop_lidar_to_fov = crop_lidar_to_fov
        self.image_pad_num_actual = (
            image_pad_num_actual if image_pad_num_actual is not None else image_pad_num
        )
        # Planning
        self.use_planning = use_planning
        self.num_planning_tokens = num_planning_tokens
        self.planning_waypoints = planning_waypoints
        self.planning_waypoint_dim = planning_waypoint_dim
        self.planning_gru_hidden = planning_gru_hidden
        self.planning_gru_layers = planning_gru_layers
        self.planning_loss_weight = planning_loss_weight
        super().__init__(**kwargs)