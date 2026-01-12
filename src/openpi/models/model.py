import abc
from collections.abc import Sequence
import dataclasses
import enum
import logging
import pathlib
from typing import Generic, TypeVar

import augmax
from flax import nnx
from flax import struct
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import safetensors
import torch

from openpi.models_pytorch import pi0_pytorch
from openpi.shared import image_tools
import openpi.shared.array_typing as at

logger = logging.getLogger("openpi")

# Type variable for array types (JAX arrays, PyTorch tensors, or numpy arrays)
ArrayT = TypeVar("ArrayT", bound=jax.Array | torch.Tensor | np.ndarray)


class ModelType(enum.Enum):
    """Supported model types."""

    PI0 = "pi0"
    PI0_FAST = "pi0_fast"
    PI05 = "pi05"


# The model always expects these images
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


# This may need change if we release a small model.
IMAGE_RESOLUTION = (224, 224)


# Data format
#
# Data transforms produce the model input as a nested dictionary which is later converted
# into `Obesrvation` and `Actions` objects. See below.
#
# In the dictory form, this data should look like:
# {
#     # Observation data.
#     "image": {
#         "base_0_rgb": (float32|uint8)[*b, h, w, 3],  # RGB image in [-1, 1] or [0, 255]
#         ...  # Additional camera views
#     },
#     "image_mask": {
#         "base_0_rgb": bool[*b],  # True if image is valid
#         ...  # Masks for additional views
#     },
#     "state": float32[*b, s],  # Low-dimensional robot state
#     "tokenized_prompt": int32[*b, l],  # Optional, tokenized language prompt
#     "tokenized_prompt_mask": bool[*b, l],  # Optional, mask for tokenized prompt
#     "token_ar_mask": int32[*b, l],  # Optional, autoregressive mask for FAST model
#     "token_loss_mask": bool[*b, l],  # Optional, loss mask for FAST model
#
#      # Actions data.
#      "actions": float32[*b ah ad]
# }
# where:
#   *b = batch dimensions
#   h,w = image height/width
#   s = state dimension
#   l = sequence length
#
@at.typecheck
@struct.dataclass
class Observation(Generic[ArrayT]):
    """保存观测数据，即模型的输入。
    
    功能说明:
    这是一个结构化的数据类，用于存储模型所需的所有输入数据，包括图像、状态、文本提示等。
    它定义了数据在模型内部流转的标准格式。
    
    参见 `Observation.from_dict` 了解预期的字典格式。这是数据转换(transforms)应该生成的格式。
    """

    # Images, in [-1, 1] float32.
    images: dict[str, at.Float[ArrayT, "*b h w c"]]
    # Image masks, with same keys as images.
    image_masks: dict[str, at.Bool[ArrayT, "*b"]]
    # Low-dimensional robot state.
    state: at.Float[ArrayT, "*b s"]

    # Tokenized prompt.
    tokenized_prompt: at.Int[ArrayT, "*b l"] | None = None
    # Tokenized prompt mask.
    tokenized_prompt_mask: at.Bool[ArrayT, "*b l"] | None = None

    # pi0-fast model specific fields.

    # Token auto-regressive mask (for FAST autoregressive model).
    token_ar_mask: at.Int[ArrayT, "*b l"] | None = None
    # Token loss mask (for FAST autoregressive model).
    token_loss_mask: at.Bool[ArrayT, "*b l"] | None = None

    @classmethod
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "Observation[ArrayT]":
        """从字典创建 Observation 对象。
        
        功能说明:
        定义了从非结构化数据（即嵌套字典）到结构化 Observation 格式的映射。
        
        实现细节:
        1. 验证 tokenized_prompt 和 tokenized_prompt_mask 是否成对出现。
        2. 图像数据类型转换:
           - 如果是 uint8 (numpy 或 torch)，转换为 float32 并归一化到 [-1, 1]。
           - 如果是 torch tensor，还需要调整维度顺序 (permute) 为 (B, H, W, C)。
        """
        # Ensure that tokenized_prompt and tokenized_prompt_mask are provided together.
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        # If images are uint8, convert them to [-1, 1] float32.
        for key in data["image"]:
            if data["image"][key].dtype == np.uint8:
                data["image"][key] = data["image"][key].astype(np.float32) / 255.0 * 2.0 - 1.0
            elif hasattr(data["image"][key], "dtype") and data["image"][key].dtype == torch.uint8:
                data["image"][key] = data["image"][key].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
        return cls(
            images=data["image"],
            image_masks=data["image_mask"],
            state=data["state"],
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
        )

    def to_dict(self) -> at.PyTree[ArrayT]:
        """将 Observation 转换回嵌套字典。"""
        result = dataclasses.asdict(self)
        result["image"] = result.pop("images")
        result["image_mask"] = result.pop("image_masks")
        return result


# Defines the format of the actions. This field is included as "actions" inside the dictionary
# produced by the data transforms.
Actions = at.Float[ArrayT, "*b ah ad"]


def preprocess_observation(
    rng: at.KeyArrayLike | None,
    observation: Observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
) -> Observation:
    """预处理观测数据。
    
    功能说明:
    对输入的观测数据进行预处理，包括图像调整大小、数据增强（仅训练时）以及填充默认掩码。
    
    实现细节:
    1. 验证: 检查输入的 images 字典是否包含所有必需的键 (image_keys)。
    2. 图像处理循环:
       - 调整大小: 如果图像尺寸不符合 image_resolution，则进行 resize (带 padding)。
       - 训练时数据增强 (train=True):
         - 归一化转换: [-1, 1] -> [0, 1] 以适应 augmax 库。
         - 定义变换链:
           - 如果不是手腕相机 ("wrist" not in key): 应用随机裁剪 (RandomCrop)、调整大小 (Resize) 和旋转 (Rotate)。
           - 所有相机: 应用颜色抖动 (ColorJitter: 亮度、对比度、饱和度)。
         - 应用变换: 使用 jax.vmap 并行处理 batch 中的图像。
         - 恢复归一化: [0, 1] -> [-1, 1]。
    3. 掩码处理:
       - 如果输入中缺少某个图像的掩码，默认生成全 True 的掩码（表示图像有效）。
    
    参数:
        rng: 随机数生成器 key (用于数据增强)。
        observation: 输入的观测对象。
        train: 是否处于训练模式 (决定是否应用数据增强)。
        image_keys: 需要处理的图像键列表。
        image_resolution: 目标图像分辨率。
    """

    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    for key in image_keys:
        image = observation.images[key]
        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad(image, *image_resolution)

        if train:
            # Convert from [-1, 1] to [0, 1] for augmax.
            image = image / 2.0 + 0.5

            transforms = []
            if "wrist" not in key:
                height, width = image.shape[1:3]
                transforms += [
                    augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
                    augmax.Resize(width, height),
                    augmax.Rotate((-5, 5)),
                ]
            transforms += [
                augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
            ]
            sub_rngs = jax.random.split(rng, image.shape[0])
            image = jax.vmap(augmax.Chain(*transforms))(sub_rngs, image)

            # Back to [-1, 1].
            image = image * 2.0 - 1.0

        out_images[key] = image

    # obtain mask
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # do not mask by default
            out_masks[key] = jnp.ones(batch_shape, dtype=jnp.bool)
        else:
            out_masks[key] = jnp.asarray(observation.image_masks[key])

    return Observation(
        images=out_images,
        image_masks=out_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
    )


@dataclasses.dataclass(frozen=True)
class BaseModelConfig(abc.ABC):
    """所有模型配置的基类。
    
    功能说明:
    定义了所有模型共享的配置参数。具体的模型配置应继承此类，并实现 `create` 方法。
    """

    # Action space dimension.
    action_dim: int
    # Action sequence length.
    action_horizon: int
    # Tokenized prompt maximum length.
    max_token_len: int

    @property
    @abc.abstractmethod
    def model_type(self) -> ModelType:
        """模型类型。"""

    @abc.abstractmethod
    def create(self, rng: at.KeyArrayLike) -> "BaseModel":
        """创建新模型并初始化参数。"""

    def load(self, params: at.Params, *, remove_extra_params: bool = True) -> "BaseModel":
        """使用给定参数加载模型。
        
        实现细节:
        1. 使用 `nnx.eval_shape` 创建抽象模型结构（不分配内存）。
        2. 分离模型结构 (graphdef) 和状态 (state)。
        3. 如果 `remove_extra_params` 为 True，则过滤掉 params 中多余的参数（只保留 state 中存在的）。
        4. 检查参数结构是否匹配 (check_pytree_equality)。
        5. 将 params 注入到 state 中。
        6. 合并 graphdef 和 state，返回完整的模型实例。
        """
        model = nnx.eval_shape(self.create, jax.random.key(0))
        graphdef, state = nnx.split(model)
        if remove_extra_params:
            params = ocp.transform_utils.intersect_trees(state.to_pure_dict(), params)
        at.check_pytree_equality(expected=state.to_pure_dict(), got=params, check_shapes=True, check_dtypes=False)
        state.replace_by_pure_dict(params)
        return nnx.merge(graphdef, state)

    def load_pytorch(self, train_config, weight_path: str):
        """加载 PyTorch 权重。
        
        功能说明:
        用于加载 PyTorch 版本的模型权重（通常用于推理或转换）。
        """
        logger.info(f"train_config: {train_config}")
        model = pi0_pytorch.PI0Pytorch(config=train_config.model)
        safetensors.torch.load_model(model, weight_path)
        return model

    @abc.abstractmethod
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[Observation, Actions]:
        """返回模型的输入规格 (ShapeDtypeStruct)。"""

    def fake_obs(self, batch_size: int = 1) -> Observation:
        """生成伪造的观测数据（用于初始化或测试）。"""
        observation_spec, _ = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), observation_spec)

    def fake_act(self, batch_size: int = 1) -> Actions:
        """生成伪造的动作数据（用于初始化或测试）。"""
        _, action_spec = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), action_spec)


@dataclasses.dataclass
class BaseModel(nnx.Module, abc.ABC):
    """所有模型实现的基类。
    
    功能说明:
    定义了模型必须实现的接口。具体模型应继承此类。
    子类应调用 `super().__init__()` 来初始化共享属性。
    """

    action_dim: int
    action_horizon: int
    max_token_len: int

    @abc.abstractmethod
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: Observation,
        actions: Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "*b ah"]: 
        """计算训练损失。"""
        ...

    @abc.abstractmethod
    def sample_actions(self, rng: at.KeyArrayLike, observation: Observation, **kwargs) -> Actions: 
        """采样动作（推理）。"""
        ...


def restore_params(
    params_path: pathlib.Path | str,
    *,
    restore_type: type[np.ndarray] | type[jax.Array] = jax.Array,
    dtype: jnp.dtype | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> at.Params:
    """从检查点恢复非结构化的参数 PyTree。

    功能说明:
    加载训练好的模型参数。支持从 `save_state` 保存的检查点（包含 NNX 状态信息）或发布的预训练检查点加载。
    
    实现细节:
    1. 路径处理: 解析本地路径或 GCS 路径。
    2. 分片 (Sharding) 设置: 如果未提供 sharding 且 restore_type 为 jax.Array，则默认创建全复制 (Replicated) 分片。
    3. 加载: 使用 `orbax.checkpoint` (ocp) 加载参数。
    4. NNX 兼容性处理:
       - NNX 的 `save_state` 会在每个叶子节点添加 "value" 后缀。
       - 如果检测到所有键路径都以 "value" 结尾，则移除该后缀，返回纯净的字典结构 (pure dict)。

    参数:
        params_path: 检查点目录路径。
        restore_type: 恢复参数的类型 (np.ndarray 或 jax.Array)。
        dtype: 恢复参数的数据类型。
        sharding: 参数的分片策略。

    返回:
        restored params: 恢复后的参数字典。
    """
    params_path = pathlib.Path(params_path).resolve() if not str(params_path).startswith("gs://") else params_path

    if restore_type is jax.Array and sharding is None:
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        item = {"params": metadata["params"]}

        params = ckptr.restore(
            params_path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=restore_type, dtype=dtype), item
                ),
            ),
        )["params"]

    # If the params were saved with `save_state` during openpi training, every key path will end with "value", which is
    # added by `nnx.State`. We remove the "value" suffix here and always return what NNX calls a "pure dict".
    flat_params = traverse_util.flatten_dict(params)
    if all(kp[-1] == "value" for kp in flat_params):
        flat_params = {kp[:-1]: v for kp, v in flat_params.items()}
    return traverse_util.unflatten_dict(flat_params)
