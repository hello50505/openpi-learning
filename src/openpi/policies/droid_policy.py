import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_droid_example() -> dict:
    """创建一个 Droid 策略的随机输入示例。
    
    功能说明:
    生成用于测试或调试的随机数据字典，模拟 Droid 机器人的观测数据。
    
    包含:
    - exterior_image_1_left: 外部相机图像 (224x224x3, uint8)
    - wrist_image_left: 手腕相机图像 (224x224x3, uint8)
    - joint_position: 7个关节位置 (float)
    - gripper_position: 1个夹爪位置 (float)
    - prompt: 文本指令
    """
    return {
        "observation/exterior_image_1_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image_left": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/joint_position": np.random.rand(7),
        "observation/gripper_position": np.random.rand(1),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    """解析和标准化图像数据。
    
    功能说明:
    将图像转换为统一的格式: uint8 类型, 形状为 (H, W, C)。
    
    实现细节:
    1. 如果输入是浮点型，假设范围是 [0, 1]，乘以 255 并转换为 uint8。
    2. 如果输入形状是 (3, H, W) (常见于 PyTorch/LeRobot)，转换为 (H, W, 3)。
    """
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class DroidInputs(transforms.DataTransformFn):
    """Droid 策略的输入数据转换。
    
    功能说明:
    将原始观测数据转换为模型所需的输入格式。
    
    实现细节:
    1. 状态处理: 将关节位置 (7维) 和夹爪位置 (1维) 拼接成 8维的状态向量。
    2. 图像处理: 使用 `_parse_image` 标准化图像格式。
    3. 模型适配: 根据 `model_type` (PI0/PI05 或 PI0_FAST) 将图像映射到模型预期的键名。
       - PI0/PI05: 使用 base_0, left_wrist, right_wrist (right_wrist 填充全0并 mask 掉)。
       - PI0_FAST: 使用 base_0, base_1, wrist_0 (base_1 填充全0，FAST 模型通常不 mask padding)。
    4. 构建输出字典: 包含 state, image, image_mask, actions (如果存在), prompt。
    """
    # Determines which model will be used.
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        gripper_pos = np.asarray(data["observation/gripper_position"])
        if gripper_pos.ndim == 0:
            # Ensure gripper position is a 1D array, not a scalar, so we can concatenate with joint positions
            gripper_pos = gripper_pos[np.newaxis]
        state = np.concatenate([data["observation/joint_position"], gripper_pos])

        # Possibly need to parse images to uint8 (H,W,C) since LeRobot automatically
        # stores as float32 (C,H,W), gets skipped for policy inference
        base_image = _parse_image(data["observation/exterior_image_1_left"])
        wrist_image = _parse_image(data["observation/wrist_image_left"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, wrist_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                # We don't mask out padding images for FAST models.
                images = (base_image, np.zeros_like(base_image), wrist_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"Unsupported model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }

        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])

        if "prompt" in data:
            if isinstance(data["prompt"], bytes):
                data["prompt"] = data["prompt"].decode("utf-8")
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class DroidOutputs(transforms.DataTransformFn):
    """Droid 策略的输出数据转换。
    
    功能说明:
    处理模型输出的动作数据。
    
    实现细节:
    仅保留动作的前 8 个维度 (对应 7 个关节 + 1 个夹爪)，丢弃可能存在的额外维度。
    """
    def __call__(self, data: dict) -> dict:
        # Only return the first 8 dims.
        return {"actions": np.asarray(data["actions"][:, :8])}
