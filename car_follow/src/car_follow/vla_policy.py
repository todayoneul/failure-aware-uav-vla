"""End-to-End Tracking Vision-Language-Action (VLA) policy (Backbone 2, research_plan.md 5.4).

Architecture: Qwen3-VL-2B-Instruct (bf16 + LoRA) with OpenVLA-OFT style parallel continuous action
chunking and an auxiliary spatial grounding / target-visibility head.

Pure VLA inputs (zero detector, zero tracker, zero depth map, zero ground truth):
  - 3 RGB frames (336x196): [I_ref (t=0 start frame), I_prev (t-0.4s), I_cur (t)]
  - Natural-language referring sentence (English or Korean)
  - Camera gimbal pitch angle (vla_v2 intentionally omits drone velocity and previous action in
    build_prompt_text to prevent autoregressive copycat shortcuts)

Outputs in a single forward pass (~95 ms in bf16 on RTX 5070 -> real-time 5 Hz receding horizon):
  - Continuous action chunk A in R^{4 x 5}, normalized to [-1, 1], covering 0.80 s ahead in drone
    body frame scaled by SCALES = [15, 10, 4, 25, 20]: [v_fwd, v_right, v_up, d_yaw, d_pitch]
  - Auxiliary spatial grounding (u_tgt, v_tgt) in [0, 1]^2 + target-visibility logit vis_logit
  - Runtime self-confidence signals for H1 testing:
      * vis_low    = 1 - sigmoid(vis_logit)          (auxiliary visibility-head uncertainty)
      * stac       = L2(prev_chunk[1:], cur_chunk[:-1]) (Sentinel temporal action consistency)
      * embed_norm / cosine distance of the final hidden state (SAFE-style representation OOD)
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import drone

IMG_W = 336
IMG_H = 196
CHUNK_K = 4          # 4 future steps at 5 Hz = 0.80 s horizon
DECISION_STRIDE = 4  # 4 CARLA ticks (0.20 s) between VLA decisions
ACTION_DIM = 5       # [v_fwd, v_right, v_up, d_yaw, d_pitch]
SCALES = np.array([15.0, 10.0, 4.0, 25.0, 20.0], dtype=np.float32)
MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = ROOT / "assets" / "models" / "hf"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def resize_rgb(bgr_or_rgb, is_bgr=True):
    """Resize frame to (IMG_H, IMG_W, 3) RGB uint8."""
    rgb = bgr_or_rgb[:, :, ::-1] if is_bgr else bgr_or_rgb
    return cv2.resize(np.ascontiguousarray(rgb), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


def world_to_body_action(cmd, drone_yaw, drone_pitch):
    """Encode drone.Command (world velocity, target yaw, target pitch) into normalized body-frame 5D action."""
    y = math.radians(float(drone_yaw))
    cy, sy = math.cos(y), math.sin(y)
    vx, vy, vz = float(cmd.velocity[0]), float(cmd.velocity[1]), float(cmd.velocity[2])
    v_fwd = vx * cy + vy * sy
    v_right = -vx * sy + vy * cy
    dyaw = drone.wrap(float(cmd.yaw) - float(drone_yaw))
    dpitch = float(cmd.pitch) - float(drone_pitch)
    raw = np.array([v_fwd, v_right, vz, dyaw, dpitch], dtype=np.float32)
    return np.clip(raw / SCALES, -1.0, 1.0)


def body_action_to_command(norm_act, drone_yaw, drone_pitch):
    """Decode normalized body-frame 5D action back to world-frame drone.Command."""
    raw = np.clip(np.asarray(norm_act, dtype=np.float32), -1.0, 1.0) * SCALES
    y = math.radians(float(drone_yaw))
    cy, sy = math.cos(y), math.sin(y)
    vx = float(raw[0] * cy - raw[1] * sy)
    vy = float(raw[0] * sy + raw[1] * cy)
    vz = float(raw[2])
    yaw_cmd = drone.wrap(float(drone_yaw) + float(raw[3]))
    pitch_cmd = float(np.clip(float(drone_pitch) + float(raw[4]), -90.0, 0.0))
    return drone.Command(np.array([vx, vy, vz], dtype=float), yaw_cmd, pitch_cmd)


def body_velocity(vel_world, drone_yaw):
    """Drone's own velocity in body frame [v_fwd, v_right, v_up]."""
    y = math.radians(float(drone_yaw))
    cy, sy = math.cos(y), math.sin(y)
    vx, vy, vz = float(vel_world[0]), float(vel_world[1]), float(vel_world[2])
    return np.array([vx * cy + vy * sy, -vx * sy + vy * cy, vz], dtype=np.float32)


def build_prompt_text(sentence, state_v_body, pitch_deg, prev_act):
    """Compact text prompt with referring sentence, gimbal pitch and 4 action slots.

    Intentionally omits drone velocity and previous action to prevent autoregressive copycat
    shortcuts: the policy must infer target motion and correction purely from [I_ref, I_prev, I_cur].
    """
    return (
        f"Track the target vehicle described at t=0: {sentence}\n"
        f"Frames: [start t=0, recent t-0.4s, current t]. Camera pitch: {float(pitch_deg):+.1f} deg.\n"
        f"Action: 1 2 3 4"
    )


def stac_score(prev_chunk, cur_chunk):
    """Sentinel-style temporal action consistency: L2 distance on overlapping steps of consecutive chunks."""
    if prev_chunk is None or cur_chunk is None:
        return math.nan
    a = np.asarray(prev_chunk, float)[1:]     # (K-1, 5) predicted at t-1 for [t, t+1, t+2]
    b = np.asarray(cur_chunk, float)[:-1]     # (K-1, 5) predicted at t   for [t, t+1, t+2]
    return float(np.linalg.norm(a - b) / math.sqrt(a.size))


def make_heads(hidden_dim, chunk_k=CHUNK_K, action_dim=ACTION_DIM):
    """Create the continuous action-chunk head and auxiliary spatial grounding / visibility head."""
    import torch.nn as nn

    class VLAHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.chunk_k = chunk_k
            self.action_dim = action_dim
            self.act_mlp = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 512),
                nn.GELU(),
                nn.Linear(512, action_dim),
                nn.Tanh(),
            )
            self.aux_mlp = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 256),
                nn.GELU(),
                nn.Linear(256, 3),  # [u_logit, v_logit, vis_logit]
            )

        def forward(self, last_k_hidden):
            # last_k_hidden: (B, chunk_k, hidden_dim)
            actions = self.act_mlp(last_k_hidden)           # (B, chunk_k, 5) in [-1, 1]
            aux = self.aux_mlp(last_k_hidden[:, -1, :])     # (B, 3)
            return actions, aux

    return VLAHeads()


class CarFollowVLA:
    """Inference and training wrapper around Qwen3-VL-2B-Instruct + LoRA + continuous OFT heads."""

    def __init__(self, model_id=MODEL_ID, cache_dir=HF_CACHE, device="cuda",
                 lora_rank=16, checkpoint=None, trainable=False):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=str(cache_dir), local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, cache_dir=str(cache_dir), local_files_only=True,
            torch_dtype=torch.bfloat16, device_map=device,
        )
        ckpt = Path(checkpoint) if checkpoint is not None else None
        if ckpt is not None and (ckpt / "adapter").exists():
            self.vlm = PeftModel.from_pretrained(base, str(ckpt / "adapter"), is_trainable=trainable)
        else:
            cfg = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05,
                             bias="none", target_modules=list(LORA_TARGETS))
            self.vlm = get_peft_model(base, cfg)
        if trainable:
            self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.vlm.eval()

        hidden_dim = int(self.vlm.config.text_config.hidden_size)
        self.heads = make_heads(hidden_dim).to(device=device, dtype=torch.float32)
        if ckpt is not None and (ckpt / "heads.pt").exists():
            self.heads.load_state_dict(torch.load(ckpt / "heads.pt", map_location=device, weights_only=True))
        if not trainable:
            self.heads.eval()

    @property
    def backbone(self):
        return self.vlm.base_model.model.model

    def trainable_parameters(self):
        return [p for p in self.vlm.parameters() if p.requires_grad] + list(self.heads.parameters())

    def prepare_batch(self, items):
        """Prepare a batch of dicts with keys: imgs (list of 3 PIL Images), prompt (str)."""
        texts, flat_imgs = [], []
        for it in items:
            content = [{"type": "image", "image": im} for im in it["imgs"]]
            content.append({"type": "text", "text": it["prompt"]})
            texts.append(self.processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=False
            ))
            flat_imgs.extend(it["imgs"])
        return self.processor(text=texts, images=flat_imgs, return_tensors="pt", padding=True).to(self.device)

    def forward_batch(self, batch_inputs):
        """Return (actions (B, 4, 5), aux (B, 3), last_hidden (B, D))."""
        t = self.torch
        with t.autocast("cuda", dtype=t.bfloat16):
            hs = self.backbone(**batch_inputs, use_cache=False).last_hidden_state
        # With left-padding, the last CHUNK_K+1 tokens end with the EOS/im_end token; take [-CHUNK_K-1:-1]
        # or [-CHUNK_K:] consistently between train & inference. Using [-CHUNK_K:] is invariant and exact.
        last_k = hs[:, -CHUNK_K:, :].float()
        actions, aux = self.heads(last_k)
        return actions, aux, last_k[:, -1, :]

    def predict(self, rgb_ref, rgb_prev, rgb_cur, sentence, vel_body, pitch_deg, prev_act):
        """Single-step closed-loop inference -> dict with action chunk, target uv, vis_prob, embed."""
        from PIL import Image
        t = self.torch
        imgs = [Image.fromarray(im) for im in (rgb_ref, rgb_prev, rgb_cur)]
        prompt = build_prompt_text(sentence, vel_body, pitch_deg, prev_act)
        inp = self.prepare_batch([{"imgs": imgs, "prompt": prompt}])
        with t.no_grad():
            acts, aux, emb = self.forward_batch(inp)
        a = acts[0].cpu().numpy()
        uv = t.sigmoid(aux[0, :2]).cpu().numpy()
        vis_prob = float(t.sigmoid(aux[0, 2]).item())
        e = emb[0].cpu().numpy()
        e_norm = e / max(float(np.linalg.norm(e)), 1e-6)
        return {"chunk": a, "uv": uv, "vis_prob": vis_prob, "embed": e_norm}

    def save(self, out_dir, meta=None):
        import torch
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.vlm.save_pretrained(out / "adapter")
        torch.save(self.heads.state_dict(), out / "heads.pt")
        if meta is not None:
            (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

