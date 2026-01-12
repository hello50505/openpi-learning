import math
import re

import flax.linen as nn
import flax.struct as struct
import jax.numpy as jnp

import openpi.shared.array_typing as at


@struct.dataclass
class LoRAConfig:
    """LoRA (Low-Rank Adaptation) 的配置类。
    
    功能说明:
    LoRA 是一种高效的模型微调技术，通过在预训练模型的权重矩阵旁边添加低秩分解矩阵
    来实现参数高效微调。原始权重 W 保持冻结，只训练两个小矩阵 A 和 B，使得：
    W' = W + B @ A，其中 A 和 B 的秩远小于 W 的维度。
    
    这个配置类定义了 LoRA 的所有超参数。
    """

    # LoRA 的秩（rank）：控制低秩分解的维度
    # 秩越小，参数量越少，但表达能力也越弱
    # 典型值：4, 8, 16, 32, 64
    rank: int
    
    # LoRA 缩放因子 alpha：控制 LoRA 更新的强度
    # 最终的 LoRA 贡献会乘以 alpha/rank（或 alpha/sqrt(rank) 如果使用 rslora）
    # 这样可以在改变 rank 时保持训练的稳定性
    alpha: float = 1.0
    
    # LoRA 参数的初始化函数
    # 默认使用标准差为 0.01 的正态分布初始化
    # A 矩阵通常用小随机值初始化，B 矩阵用零初始化（这里两者都用小随机值）
    init_fn: nn.initializers.Initializer = nn.initializers.normal(stddev=0.01)
    
    # 是否启用秩稳定 LoRA (Rank-Stabilized LoRA)
    # 论文: https://arxiv.org/pdf/2312.03732
    # rslora 使用 alpha/sqrt(rank) 而不是 alpha/rank 作为缩放因子
    # 这样在改变秩时可以更稳定地保持训练动态
    rslora: bool = False
    
    # 应用 LoRA 的权重矩阵的轴索引
    # 通常是最后两个轴 (-2, -1)，对应矩阵乘法的输入和输出维度
    # 例如，对于形状 [batch, seq, in_features, out_features] 的权重
    # axes=(-2, -1) 表示在 in_features 和 out_features 上分解
    axes: tuple[int, int] = (-2, -1)
    
    # 用于 einsum 方程中的 LoRA 轴标签
    # 这个标签不能与原始方程中的标签冲突
    # 用于在 einsum 操作中标识低秩维度
    label: str = "L"

    @property
    def scaling_value(self) -> float:
        """计算 LoRA 的缩放值。
        
        功能说明:
        根据配置返回适当的缩放因子，用于调整 LoRA 更新的幅度。
        
        实现细节:
        - 如果启用 rslora: 返回 alpha / sqrt(rank)
          这样缩放与秩的平方根成反比，在不同秩之间更稳定
        - 否则: 返回 alpha / rank（标准 LoRA）
          这是原始 LoRA 论文中的缩放方式
        
        返回:
            缩放因子，用于乘以 LoRA 的输出
        """
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


class Einsum(nn.Module):
    """支持 LoRA 的 Einsum 层，可以作为 Gemma Einsum 的直接替代品。
    
    功能说明:
    这是一个通用的 einsum 操作层，支持可选的 LoRA 低秩适配。
    Einsum 是一种灵活的张量运算方式，可以表达矩阵乘法、转置、求和等多种操作。
    
    实现细节:
    - 基础权重 W 用于标准的 einsum 操作
    - 如果启用 LoRA，会额外创建两个低秩矩阵 W_A 和 W_B
    - 前向传播时：output = einsum(x, W) + scaling * einsum(einsum(x, W_A), W_B)
    - 这样可以在保持 W 冻结的情况下，通过训练 W_A 和 W_B 来微调模型
    """

    # 权重矩阵的形状
    # 例如：(input_dim, output_dim) 或更高维度的张量
    shape: tuple[int, ...]
    
    # 权重矩阵的初始化函数
    # 默认使用零初始化（通常会在实际使用时替换为更合适的初始化）
    init_fn: nn.initializers.Initializer = nn.initializers.zeros
    
    # LoRA 配置，如果为 None 则不使用 LoRA
    # 如果提供，将创建低秩分解矩阵进行参数高效微调
    lora_config: LoRAConfig | None = None

    def setup(self):
        """初始化层的参数。
        
        功能说明:
        创建主权重矩阵和可选的 LoRA 低秩矩阵。
        
        实现细节:
        1. 创建基础权重 W（形状由 self.shape 指定）
        2. 如果启用 LoRA，创建两个低秩矩阵：
           - W_A: 将 axes[1] 维度替换为 rank（降维矩阵）
           - W_B: 将 axes[0] 维度替换为 rank（升维矩阵）
           例如，如果 W 的形状是 [d_in, d_out]，axes=(-2, -1)，rank=r：
           - W_A 的形状: [d_in, r]（输入到低秩）
           - W_B 的形状: [r, d_out]（低秩到输出）
           这样 W_B @ W_A 的形状与 W 相同，但秩只有 r
        """
        # 创建主权重参数
        self.w = self.param("w", self.init_fn, self.shape)

        if config := self.lora_config:
            # 设置 LoRA 参数
            # 复制原始形状用于创建低秩矩阵
            shape_a, shape_b = list(self.shape), list(self.shape)
            
            # W_A: 在 axes[1] 维度上降到 rank
            # 这是第一个投影矩阵，将输入投影到低维空间
            shape_a[config.axes[1]] = config.rank
            self.w_a = self.param("lora_a", config.init_fn, shape_a)
            
            # W_B: 在 axes[0] 维度上降到 rank
            # 这是第二个投影矩阵，将低维空间投影回输出空间
            shape_b[config.axes[0]] = config.rank
            self.w_b = self.param("lora_b", config.init_fn, shape_b)

    @nn.compact
    def __call__(self, eqn: str, x):
        """执行 einsum 操作，可选地添加 LoRA 适配。
        
        功能说明:
        使用 einsum 方程执行张量运算，如果配置了 LoRA，则添加低秩适配的贡献。
        
        实现细节:
        1. 执行标准 einsum: result = einsum(eqn, x, W)
        2. 如果启用 LoRA:
           a. 生成两个 LoRA einsum 方程（将原方程分解为两步）
           b. 第一步: lora = einsum(eqn_a, x, W_A)  # 投影到低维
           c. 第二步: lora = einsum(eqn_b, lora, W_B)  # 投影回高维
           d. 组合结果: result = result + lora * scaling_value
        3. 所有计算都在输入的原始精度下进行（可能是半精度）
        
        参数:
            eqn: einsum 方程字符串，例如 "bsi,io->bso"
            x: 输入张量
            
        返回:
            计算结果，包含基础 einsum 和可选的 LoRA 贡献
        """
        dtype = x.dtype  # 保存原始数据类型，可能是半精度（float16/bfloat16）
        
        # 执行标准的 einsum 操作
        result = jnp.einsum(eqn, x, self.w.astype(dtype))

        if config := self.lora_config:
            # 生成 LoRA 的两个 einsum 方程
            eqn_a, eqn_b = self._make_lora_eqns(eqn)
            
            # 第一步：通过 W_A 投影到低秩空间
            lora = jnp.einsum(eqn_a, x, self.w_a.astype(dtype))
            
            # 第二步：通过 W_B 投影回原始空间
            lora = jnp.einsum(eqn_b, lora, self.w_b.astype(dtype))
            
            # 将 LoRA 贡献（经过缩放）添加到结果中
            result = result + lora * config.scaling_value

        return result

    def _make_lora_eqns(self, eqn: str) -> tuple[str, str]:
        """从原始 einsum 方程生成两个 LoRA einsum 方程。
        
        功能说明:
        将一个 einsum 方程拆分为两个连续的方程，以支持低秩分解。
        原始方程: "lhs,rhs->out" 会被拆分为:
        - eqn_a: 通过 W_A 投影（替换 axes[1] 对应的维度标签）
        - eqn_b: 通过 W_B 投影（替换 axes[0] 对应的维度标签）
        
        实现细节:
        例如，原始方程为 "bsi,io->bso"，axes=(-2,-1)，label="L":
        1. 解析方程得到: lhs="bsi", rhs="io", out="bso"
        2. 从 rhs 提取轴标签: a_label="i" (axes[0]), b_label="o" (axes[1])
        3. 生成 eqn_a: "bsi,iL->bsL" (将输出维度 o 替换为低秩维度 L)
        4. 生成 eqn_b: "bsL,Lo->bso" (将输入维度 i 替换为低秩维度 L)
        
        这样，原始的 "bsi,io->bso" 被分解为:
        "bsi,iL->bsL" 然后 "bsL,Lo->bso"
        相当于 W_B @ W_A 的矩阵分解
        
        参数:
            eqn: 原始 einsum 方程字符串
            
        返回:
            (eqn_a, eqn_b): 两个 LoRA einsum 方程
            
        异常:
            ValueError: 如果方程中已包含 LoRA 标签或格式不支持
        """
        # 检查标签冲突
        if "L" in eqn:
            raise ValueError(f"L already in eqn: {eqn}")
        
        # 解析 einsum 方程：必须是 "lhs,rhs->out" 格式
        if not (m := re.match("(.*),(.*)->(.*)", eqn)):
            raise ValueError(f"Unsupported einsum eqn: {eqn}")
        lhs, rhs, out = m.groups()

        assert self.lora_config is not None
        # 从权重维度（rhs）中提取要分解的两个轴的标签
        a_label, b_label = (rhs[x] for x in self.lora_config.axes)
        label = self.lora_config.label  # 低秩维度的标签（通常是 "L"）

        # 构造第一个方程（eqn_a）：使用 W_A
        # 将 b_label（通常是输出维度）替换为低秩标签
        a_rhs = rhs.replace(b_label, label)  # 例如 "io" -> "iL"
        a_out = out.replace(b_label, label)  # 例如 "bso" -> "bsL"
        eqn_a = f"{lhs},{a_rhs}->{a_out}"    # 例如 "bsi,iL->bsL"

        # 构造第二个方程（eqn_b）：使用 W_B
        # 将 a_label（通常是输入维度）替换为低秩标签
        b_rhs = rhs.replace(a_label, label)  # 例如 "io" -> "Lo"
        eqn_b = f"{a_out},{b_rhs}->{out}"    # 例如 "bsL,Lo->bso"

        return eqn_a, eqn_b


class FeedForward(nn.Module):
    """支持 LoRA 的前馈神经网络模块。
    
    功能说明:
    这是 Transformer 中常用的前馈网络（FFN），使用门控机制。
    结构为: output = (GELU(x @ W_gate0) * (x @ W_gate1)) @ W_linear
    支持对所有权重矩阵应用 LoRA 低秩适配。
    
    实现细节:
    - 使用两个门控权重矩阵 W_gate[0] 和 W_gate[1]
    - W_gate[0] 经过 GELU 激活后与 W_gate[1] 的输出相乘（门控机制）
    - 最后通过 W_linear 投影回原始维度
    - 如果启用 LoRA，每个权重矩阵都会有对应的低秩分解矩阵
    """

    # 输入和输出的特征维度
    features: int
    
    # 隐藏层维度（通常是 features 的 4 倍）
    hidden_dim: int
    
    # LoRA 配置，如果为 None 则不使用 LoRA
    # 如果提供，将对所有权重矩阵应用低秩适配
    lora_config: LoRAConfig | None = None

    def setup(self):
        """初始化前馈网络的参数。
        
        功能说明:
        创建门控和线性变换的权重矩阵，以及可选的 LoRA 低秩矩阵。
        
        实现细节:
        1. 主权重矩阵:
           - w_gating: 形状 [2, features, hidden_dim]，包含两个门控矩阵
             * w_gating[0]: 用于 GELU 激活的门控
             * w_gating[1]: 用于直接乘法的门控
           - w_linear: 形状 [hidden_dim, features]，用于最终投影
           
        2. LoRA 权重（如果启用）:
           - w_gating_lora: 包含两对低秩矩阵（每个门控一对）
             * (A0, B0) 用于 w_gating[0]，形状 [2, features, rank] 和 [2, rank, hidden_dim]
             * (A1, B1) 用于 w_gating[1]
           - w_linear_lora: 一对低秩矩阵用于线性变换
             * A: [hidden_dim, rank], B: [rank, features]
           
        3. 初始化策略:
           - 主权重使用 LeCun 正态初始化（适合 GELU 激活）
           - LoRA 权重使用配置中指定的初始化（通常是小随机值）
        """
        # 创建门控权重矩阵（两个门控共享一个参数数组）
        # 使用 LeCun 正态初始化，考虑批量轴以获得正确的方差缩放
        self.w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        )
        
        # 创建线性投影权重矩阵
        self.w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        )
        
        # 初始化 LoRA 权重为 None
        self.w_gating_lora = None
        self.w_linear_lora = None
        
        if self.lora_config:
            # 设置 LoRA 参数
            # TODO: 后续简化 init_fn API
            
            # 为门控矩阵创建 LoRA 分解
            # 每个门控矩阵都有自己的 A 和 B 矩阵（因此第一维是 2）
            self.w_gating_lora = (
                # A 矩阵: [2, features, rank] - 降维投影
                self.param("gating_einsum_lora_a", self.lora_config.init_fn, (2, self.features, self.lora_config.rank)),
                # B 矩阵: [2, rank, hidden_dim] - 升维投影
                self.param(
                    "gating_einsum_lora_b", self.lora_config.init_fn, (2, self.lora_config.rank, self.hidden_dim)
                ),
            )
            
            # 为线性矩阵创建 LoRA 分解
            self.w_linear_lora = (
                # A 矩阵: [hidden_dim, rank] - 降维投影
                self.param("linear_lora_a", self.lora_config.init_fn, (self.hidden_dim, self.lora_config.rank)),
                # B 矩阵: [rank, features] - 升维投影
                self.param("linear_lora_b", self.lora_config.init_fn, (self.lora_config.rank, self.features)),
            )

    @nn.compact
    def __call__(self, x):
        """前馈网络的前向传播，使用门控机制和可选的 LoRA。
        
        功能说明:
        执行门控前馈网络的计算: output = (GELU(x @ W0) * (x @ W1)) @ W_linear
        如果启用 LoRA，每个矩阵乘法都会添加低秩适配的贡献。
        
        实现细节:
        1. 第一个门控分支: ff_gate = x @ (W_gating[0] + LoRA_0)
        2. 应用 GELU 激活: gate_value = GELU(ff_gate)
        3. 第二个门控分支: ff1 = x @ (W_gating[1] + LoRA_1)
        4. 门控组合: activations = gate_value * ff1（逐元素相乘）
        5. 最终投影: outputs = activations @ (W_linear + LoRA_linear)
        
        门控机制的优势:
        - 提供更强的表达能力（类似于 GLU/SwiGLU）
        - GELU 分支控制信息流，提供非线性门控
        - 第二个分支提供线性变换后的值
        
        参数:
            x: 输入张量，形状 [..., features]
            
        返回:
            输出张量，形状 [..., features]，数据类型与输入相同
        """
        dtype = x.dtype  # 保存原始数据类型，可能是半精度
        
        # 第一个门控分支：通过 W_gating[0]（带 LoRA）
        # 提取对应的 LoRA 矩阵（如果存在）
        ff_gate = self._dot(
            x,
            self.w_gating[0],  # 第一个门控权重
            None if self.w_gating_lora is None else (self.w_gating_lora[0][0], self.w_gating_lora[1][0]),
        )
        # 应用 GELU 激活函数作为门控信号
        gate_value = nn.gelu(ff_gate)

        # 第二个门控分支：通过 W_gating[1]（带 LoRA）
        ff1 = self._dot(
            x,
            self.w_gating[1],  # 第二个门控权重
            None if self.w_gating_lora is None else (self.w_gating_lora[0][1], self.w_gating_lora[1][1]),
        )
        
        # 门控组合：逐元素相乘
        # gate_value 控制有多少 ff1 的信息可以通过
        activations = gate_value * ff1

        # 最终的线性投影（带 LoRA）
        outputs = self._dot(activations, self.w_linear, self.w_linear_lora)
        
        # 确保输出数据类型与输入一致
        assert outputs.dtype == dtype
        return outputs

    def _dot(self, x: at.Array, w: at.Array, lora_weights: tuple[at.Array, at.Array] | None) -> at.Array:
        """执行矩阵乘法，可选地添加 LoRA 低秩适配。
        
        功能说明:
        执行 y = x @ W 或 y = x @ (W + B @ A)，取决于是否提供 LoRA 权重。
        
        实现细节:
        1. 计算基础矩阵乘法: base = x @ W
        2. 如果提供 LoRA 权重 (A, B):
           a. 计算 x @ A（投影到低秩空间）
           b. 计算 (x @ A) @ B（投影回原始空间）
           c. 添加到基础结果: result = base + (x @ A) @ B
        3. 所有权重都转换为输入的数据类型以保持精度一致
        
        注意:
        - 这里没有应用 scaling_value，因为 FeedForward 没有配置缩放
        - 如果需要缩放，应该在调用此函数前应用到 LoRA 权重上
        
        参数:
            x: 输入张量
            w: 主权重矩阵
            lora_weights: LoRA 权重对 (A, B)，如果为 None 则不使用 LoRA
            
        返回:
            矩阵乘法结果，包含基础部分和可选的 LoRA 贡献
        """
        # 计算基础矩阵乘法，将权重转换为输入的数据类型
        base = jnp.dot(x, w.astype(x.dtype))
        
        # 如果没有 LoRA 权重，直接返回基础结果
        if lora_weights is None:
            return base
        
        # 添加 LoRA 贡献: (x @ A) @ B
        # 分两步执行矩阵乘法，利用结合律减少中间结果的维度
        # lora_weights[0] 是 A 矩阵（降维），lora_weights[1] 是 B 矩阵（升维）
        return base + jnp.dot(jnp.dot(x, lora_weights[0].astype(x.dtype)), lora_weights[1].astype(x.dtype))
