import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """构建注意力掩码（Attention Mask）。
    
    功能说明:
    根据输入掩码（input_mask）和自回归掩码（mask_ar）创建一个组合的注意力掩码。
    允许灵活定义哪些 token 可以关注哪些其他 token。
    
    实现细节:
    - input_mask: 标记哪些是有效输入，哪些是 padding。
    - mask_ar: 标记自回归属性。
      - 如果 mask_ar 为 True，表示该位置是自回归生成的，只能关注之前的 token。
      - 如果 mask_ar 为 False，表示该位置可以被同一块内的其他 token 关注（双向注意力）。
    - 通过累加 mask_ar (cumsum) 来确定 token 所属的"块"或顺序。
    - 只有当 query 的 cumsum >= key 的 cumsum 时，才允许关注（因果关系）。
    - 同时结合 valid_mask 确保不关注 padding。
    
    参数:
      input_mask: bool[B, N] 输入掩码
      mask_ar: bool[?B, N] 自回归掩码
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """计算标量位置的正弦-余弦位置编码（Sinusoidal Positional Embeddings）。
    
    功能说明:
    将标量位置（如时间步 t）转换为高维向量表示，用于注入时间信息。
    
    实现细节:
    - 使用不同频率的正弦和余弦函数。
    - 频率按几何级数分布，从 1/max_period 到 1/min_period。
    - 输出维度必须是偶数，一半是 sin，一半是 cos。
    - 公式: PE(pos, 2i) = sin(pos / period_i), PE(pos, 2i+1) = cos(pos / period_i)
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    """Pi0 模型架构。
    
    功能说明:
    Pi0 是一个基于 VLA (Vision-Language-Action) 的机器人控制模型。
    它结合了 PaliGemma（视觉+语言模型）和流匹配（Flow Matching）策略头。
    
    主要组件:
    1. PaliGemma: 包含 SigLIP (视觉编码器) 和 Gemma (LLM)。
    2. Action Expert: 处理动作和时间步的嵌入。
    3. Flow Matching: 用于生成连续动作序列的扩散/流匹配过程。
    """
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        """初始化 Pi0 模型。
        
        实现细节:
        - 初始化父类 BaseModel。
        - 加载 PaliGemma 配置和 Action Expert 配置。
        - 初始化 LLM (Gemma) 和 Vision Encoder (SigLIP)。
          - 目前使用 nnx_bridge 将 Flax 模块转换为 NNX 模块。
        - 初始化投影层 (Projectors):
          - action_in_proj: 将动作向量投影到 embedding 空间。
          - action_out_proj: 将 embedding 投影回动作空间。
        - 根据 config.pi05 区分两种架构变体:
          - pi05 (True): 使用 adaRMS (Adaptive RMSNorm) 注入时间信息。
          - pi05 (False): 使用 MLP 将时间步嵌入并拼接到动作 token 中。
        """
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        """嵌入前缀信息（观测数据）。
        
        功能说明:
        处理模型的条件输入（观测），包括图像和文本提示，生成对应的 token embeddings。
        这些构成了序列的"前缀"（Prefix），即 Condition 部分。
        
        实现细节:
        1. 图像嵌入:
           - 使用 SigLIP 编码器处理每个摄像头的图像。
           - 生成图像 token 和对应的掩码。
           - 设置 ar_mask 为 False，表示图像 token 之间是双向注意力的（非因果）。
        2. 语言嵌入:
           - 使用 Gemma 的 embedding 层处理 tokenized_prompt。
           - 设置 ar_mask 为 False，文本 token 之间也是双向注意力的。
        3. 拼接所有 token 和掩码。
        
        返回:
            tokens: 嵌入后的 token 序列
            input_mask: 有效 token 掩码
            ar_mask: 自回归掩码（全 False，表示前缀内部是全连接注意力）
        """
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        """嵌入后缀信息（动作和时间步）。
        
        功能说明:
        处理模型的生成目标（动作）和扩散时间步，生成对应的 token embeddings。
        这些构成了序列的"后缀"（Suffix），即需要去噪/生成的部分。
        
        实现细节:
        1. 状态 Token (仅非 pi05):
           - 将机器人本体状态 (state) 投影并作为一个 token 添加。
        2. 动作 Token:
           - 将带噪声的动作 (noisy_actions) 投影到 embedding 空间。
        3. 时间步嵌入 (Time Embedding):
           - 使用 posemb_sincos 生成正弦位置编码。
        4. 时间注入机制 (取决于 pi05 配置):
           - pi05=True: 使用 MLP 处理时间嵌入，作为 adaRMS 的条件 (adarms_cond)。动作 token 保持原样。
           - pi05=False: 将时间嵌入重复并拼接到每个动作 token 上，通过 MLP 融合。
        5. 设置掩码:
           - ar_mask 为 True，表示动作序列是自回归生成的（或至少在训练时视为因果）。
             (注：代码中 ar_mask 设置为 [True] + [False]*(H-1)，这意味着第一个动作 token 关注前缀，后续动作 token 关注所有之前的动作 token)
        
        返回:
            tokens: 动作（+状态）token 序列
            input_mask: 有效掩码
            ar_mask: 自回归掩码结构
            adarms_cond: 用于 adaRMS 的条件向量（仅 pi05）
        """
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        """计算流匹配损失 (Flow Matching Loss)。
        
        功能说明:
        在训练过程中计算模型的损失函数。Pi0 使用流匹配（Flow Matching）作为生成目标。
        
        实现细节:
        1. 预处理: 图像归一化等。
        2. 采样时间步 t: 从 Beta 分布采样，并缩放到 [0.001, 1]。
        3. 构造流匹配目标:
           - 采样噪声 noise。
           - 构造插值 x_t = t * noise + (1-t) * actions (注意：这里 t=1 是噪声，t=0 是数据，与常见定义相反，代码注释已说明)。
           - 计算目标速度场 u_t = noise - actions (即 dx/dt)。
        4. 前向传播:
           - embed_prefix: 获取观测 embedding。
           - embed_suffix: 获取 x_t 和 t 的 embedding。
           - 拼接前缀和后缀。
           - 构造 Attention Mask。
           - 调用 LLM (PaliGemma) 进行处理。
        5. 计算损失:
           - 将输出投影回动作空间得到 v_t (预测速度)。
           - 计算 MSE Loss: mean((v_t - u_t)^2)。
        """
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        """采样动作序列（推理/生成）。
        
        功能说明:
        给定观测，使用训练好的流匹配模型生成动作序列。使用欧拉积分器（Euler Solver）求解 ODE。
        
        实现细节:
        1. 初始化:
           - 预处理观测。
           - 采样初始噪声 x_1 (对应 t=1)。
           - 设置时间步长 dt = -1 / num_steps (从 t=1 积分到 t=0)。
        2. 前缀缓存 (KV Cache Pre-filling):
           - 运行一次 embed_prefix。
           - 将前缀的 KV Cache 存储起来，避免在去噪循环中重复计算。
        3. 去噪循环 (ODE Solver):
           - 从 t=1 开始，逐步更新 x_t。
           - 在每一步:
             - embed_suffix: 嵌入当前的 x_t 和 t。
             - 构造 Attention Mask (前缀+后缀)。
             - 调用 LLM (使用缓存的前缀 KV)。
             - 获取预测速度 v_t。
             - 更新: x_{t+dt} = x_t + v_t * dt。
             - 更新时间: t = t + dt。
        4. 返回最终生成的动作 x_0。
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
