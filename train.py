"""Training script for VLM with MoRo-Former fusion.

Usage:
    # Single GPU:
    python train.py

    # Multi-GPU via torchrun (recommended):
    torchrun --nproc_per_node=2 train.py

    # Multi-GPU via accelerate:
    accelerate launch --num_processes=2 train.py
"""

import os

# Clear proxy env vars — mp.spawn / torchrun subprocesses inherit these
for key in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
            "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY"]:
    os.environ.pop(key, None)

from transformers import AutoImageProcessor, AutoTokenizer, TrainingArguments, Trainer

from config import VLMConfig
from models.vlm import VLM
from data.dataset import VLMDataset, VLMDataCollator


def main():
    # Auto-detect DDP: torchrun/accelerate sets LOCAL_RANK env var
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_main = local_rank in (-1, 0)

    # ---------- config ----------
    config = VLMConfig(
        use_lidar=True,
        use_moroformer=True,
        lidar_feature_dim=64,
        fusion_method="moroformer",
        crop_lidar_to_fov=True,
        # Planning
        use_planning=True,
        num_planning_tokens=4,
        planning_waypoints=4,
        planning_waypoint_dim=4,
        planning_gru_hidden=256,
        planning_loss_weight=1.0,
    )

    # ---------- model ----------
    model = VLM(config=config)
    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable:,}")
        print(f"[Main] image_pad_num_actual = {config.image_pad_num_actual}")

    # ---------- tokenizer / processor ----------
    tokenizer = AutoTokenizer.from_pretrained(config.llm_model_path)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<|image_pad|>", "<|plan_pad|>"]}
    )
    processor = AutoImageProcessor.from_pretrained(config.vision_model_path)

    # ---------- dataset ----------
    data_root = "./"
    data_json = "./OR-C2P-validation.json"
    train_dataset = VLMDataset(data_root, data_json, tokenizer, processor, config)

    # ---------- training ----------
    output_dir = "save/orc2p_moroformer"
    training_args = TrainingArguments(
        output_dir=output_dir,
        do_train=True,
        per_device_train_batch_size=1,
        learning_rate=5e-6,
        num_train_epochs=10,
        save_steps=500,
        save_total_limit=2,
        fp16=True,
        gradient_accumulation_steps=16,
        logging_steps=1,
        logging_first_step=True,
        report_to="tensorboard",
        dataloader_pin_memory=False,
        dataloader_num_workers=2,
        warmup_steps=200,
        weight_decay=0.01,
        max_grad_norm=1.0,
        ddp_find_unused_parameters=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=VLMDataCollator(
            tokenizer,
            use_lidar=config.use_lidar,
            use_planning=config.use_planning,
        ),
    )

    trainer.train(resume_from_checkpoint=False)

    if is_main:
        trainer.save_model(f"{output_dir}/final_model")
        trainer.save_state()


if __name__ == "__main__":
    main()