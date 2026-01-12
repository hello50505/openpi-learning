from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    """通用策略类，封装了模型推理逻辑。

    功能说明:
    这个类是连接底层模型（JAX 或 PyTorch）和上层应用（如机器人控制循环）的桥梁。
    它负责处理数据预处理、模型推理、后处理以及 JAX/PyTorch 之间的差异。

    主要功能:
    1. 初始化模型（JAX JIT 编译或 PyTorch 设备移动）。
    2. 管理输入/输出数据转换（Transforms）。
    3. 执行推理步骤（infer），处理批次维度和设备传输。
    """
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """初始化策略。

        参数:
            model: 用于动作采样的底层模型。
            rng: JAX 模型的随机数生成器密钥。PyTorch 模型忽略此参数。
            transforms: 推理前应用的输入数据转换序列（如归一化、图像处理）。
            output_transforms: 推理后应用的输出数据转换序列（如反归一化）。
            sample_kwargs: 传递给 model.sample_actions 的额外关键字参数。
            metadata: 随策略存储的额外元数据。
            pytorch_device: PyTorch 模型使用的设备（例如 "cpu", "cuda:0"）。
                          仅当 is_pytorch=True 时相关。
            is_pytorch: 模型是否为 PyTorch 模型。如果为 False，则假定为 JAX 模型。
        
        实现细节:
        1. 组合输入和输出转换函数。
        2. 如果是 PyTorch 模型：将模型移动到指定设备并设为评估模式。
        3. 如果是 JAX 模型：对 sample_actions 进行 JIT 编译以加速推理，并初始化 RNG。
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX 模型设置
            # 使用 nnx_utils.module_jit 对采样函数进行 JIT 编译
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        """执行单步推理。

        功能说明:
        接收观测数据，经过预处理，送入模型生成动作，再经过后处理返回结果。
        
        实现细节:
        1. 数据拷贝与预处理：应用 input_transforms。
        2. 批次处理与设备传输：
           - JAX: 增加 batch 维度，转换为 jax.Array，分割 RNG key。
           - PyTorch: 转换为 Tensor，移动到设备，增加 batch 维度。
        3. 噪声处理：如果有输入噪声，将其转换为对应框架的张量格式。
        4. 模型推理：调用 sample_actions 生成动作。
        5. 结果回传：
           - 去除 batch 维度 (index [0])。
           - PyTorch: detach 并转回 CPU numpy。
           - JAX: 转回 numpy。
        6. 后处理：应用 output_transforms。
        7. 计时：记录推理耗时。
        """
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """记录策略行为到磁盘的包装类。
    
    功能说明:
    用于在推理过程中保存输入观测和输出动作，通常用于调试或收集数据集。
    """

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        """初始化记录器。
        
        参数:
            policy: 被包装的基础策略。
            record_dir: 数据保存目录。
            
        实现细节:
        创建保存目录，初始化步数计数器。
        """
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        """执行推理并记录数据。
        
        实现细节:
        1. 调用被包装策略的 infer 方法获取结果。
        2. 将输入 (obs) 和输出 (results) 组合成一个字典。
        3. 展平字典结构 (使用 '/' 分隔键)。
        4. 将数据保存为 .npy 文件，文件名包含步数。
        5. 增加步数计数器。
        """
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
