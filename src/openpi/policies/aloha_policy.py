import dataclasses
from typing import ClassVar

import einops
import numpy as np

from openpi import transforms


def make_aloha_example() -> dict:
    """创建一个用于 Aloha 策略的随机输入样例。
    
    功能说明:
    这是一个测试辅助函数，用于生成 Aloha 机器人策略所需的模拟输入数据。
    
    实现细节:
    - state: 14维状态向量（左臂6关节+左夹爪1维+右臂6关节+右夹爪1维）
    - images: 包含4个摄像头的图像数据，每个图像为 [3, 224, 224] 格式（通道，高度，宽度）
      * cam_high: 高位摄像头
      * cam_low: 低位摄像头
      * cam_left_wrist: 左腕部摄像头
      * cam_right_wrist: 右腕部摄像头
    - prompt: 文本指令，告诉机器人要做什么
    
    返回:
        包含 state、images 和 prompt 的字典
    """
    return {
        "state": np.ones((14,)),
        "images": {
            "cam_high": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_low": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_left_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
            "cam_right_wrist": np.random.randint(256, size=(3, 224, 224), dtype=np.uint8),
        },
        "prompt": "do something",
    }


@dataclasses.dataclass(frozen=True)
class AlohaInputs(transforms.DataTransformFn):
    """Aloha 策略的输入数据转换器。
    
    功能说明:
    将 Aloha 机器人的原始输入数据（图像、状态、动作）转换为模型可接受的标准格式。
    这个类负责处理多摄像头图像、机器人关节状态，并根据需要进行坐标系转换。

    期望的输入格式:
    - images: dict[name, img]，其中 img 的形状为 [channel, height, width]，
              name 必须在 EXPECTED_CAMERAS 中
    - state: [14] 维向量（左臂6个关节 + 左夹爪 + 右臂6个关节 + 右夹爪）
    - actions: [action_horizon, 14] 动作序列（仅在训练时提供）
    """

    # 如果为 True，将把关节角度和夹爪值从标准 Aloha 空间转换为
    # pi 内部运行时使用的空间（用于训练基础模型的空间）
    # 这是因为预训练模型使用的是特定的坐标系统
    adapt_to_pi: bool = True

    # 期望的摄像头名称列表。所有输入摄像头必须在此集合中。
    # 缺失的摄像头将用黑色图像替代，对应的 `image_mask` 将设为 False
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")

    def __call__(self, data: dict) -> dict:
        """执行输入数据转换的主函数。
        
        功能说明:
        将原始的 Aloha 机器人数据转换为模型训练/推理所需的标准格式。
        
        实现细节:
        1. 首先解码 Aloha 数据（处理图像格式和状态空间转换）
        2. 验证所有输入的摄像头名称是否合法
        3. 将摄像头映射到标准命名：
           - cam_high -> base_0_rgb（基础摄像头，必需）
           - cam_left_wrist -> left_wrist_0_rgb（左腕部摄像头，可选）
           - cam_right_wrist -> right_wrist_0_rgb（右腕部摄像头，可选）
        4. 为缺失的摄像头创建黑色占位图像，并设置对应的 mask 为 False
        5. 如果提供了动作数据（训练模式），则进行逆向编码转换
        6. 组装最终的输入字典
        
        参数:
            data: 包含 images、state 和可选的 actions、prompt 的字典
            
        返回:
            标准化的输入字典，包含 image、image_mask、state 和可选的 actions、prompt
        """
        # 解码 Aloha 数据：转换图像格式（CHW->HWC）和状态空间
        data = _decode_aloha(data, adapt_to_pi=self.adapt_to_pi)

        in_images = data["images"]
        # 检查是否有未预期的摄像头名称
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        # 假设基础图像（高位摄像头）总是存在
        base_image = in_images["cam_high"]

        # 初始化图像字典，先添加必需的基础摄像头
        images = {
            "base_0_rgb": base_image,
        }
        # 图像掩码表示该图像是否有效（True=真实图像，False=占位图像）
        image_masks = {
            "base_0_rgb": np.True_,
        }

        # 添加额外的摄像头图像（腕部摄像头）
        # 定义源摄像头名称到目标名称的映射
        extra_image_names = {
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }
        for dest, source in extra_image_names.items():
            if source in in_images:
                # 如果摄像头存在，使用真实图像
                images[dest] = in_images[source]
                image_masks[dest] = np.True_
            else:
                # 如果摄像头缺失，创建黑色占位图像
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        # 组装基本输入数据
        inputs = {
            "image": images,
            "image_mask": image_masks,
            "state": data["state"],
        }

        # 动作数据仅在训练时可用
        if "actions" in data:
            actions = np.asarray(data["actions"])
            # 使用逆向编码将动作转换到训练空间
            actions = _encode_actions_inv(actions, adapt_to_pi=self.adapt_to_pi)
            inputs["actions"] = actions

        # 如果有文本提示，也添加到输入中
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class AlohaOutputs(transforms.DataTransformFn):
    """Aloha 策略的输出数据转换器。
    
    功能说明:
    将模型预测的动作转换回 Aloha 机器人可以执行的格式。
    这是输入转换的逆过程，确保模型输出可以直接用于控制机器人。
    
    实现细节:
    - 提取动作序列的前14维（对应双臂机器人的全部自由度）
    - 根据 adapt_to_pi 标志进行坐标系转换
    """

    # 如果为 True，将把关节角度和夹爪值从 pi 训练空间
    # 转换回标准 Aloha 控制空间
    adapt_to_pi: bool = True

    def __call__(self, data: dict) -> dict:
        """执行输出数据转换的主函数。
        
        功能说明:
        将模型输出的动作转换为机器人可执行的格式。
        
        实现细节:
        1. 提取动作数据的前14维（可能模型输出维度更高）
        2. 应用编码转换，将 pi 空间的动作转换为 Aloha 空间
        
        参数:
            data: 包含 actions 的字典，形状为 [action_horizon, action_dim]
            
        返回:
            转换后的动作字典，形状为 [action_horizon, 14]
        """
        # 只返回前14维，对应 Aloha 双臂的所有关节和夹爪
        # 14维 = 左臂6关节 + 左夹爪1维 + 右臂6关节 + 右夹爪1维
        actions = np.asarray(data["actions"][:, :14])
        return {"actions": _encode_actions(actions, adapt_to_pi=self.adapt_to_pi)}


def _joint_flip_mask() -> np.ndarray:
    """生成关节翻转掩码，用于 Aloha 和 Pi 关节角度之间的转换。
    
    功能说明:
    Aloha 和 Pi 系统使用不同的关节角度约定（正负方向不同）。
    这个掩码指定了哪些关节需要取反（-1）哪些保持不变（1）。
    
    实现细节:
    返回14维向量，对应双臂14个自由度：
    - 左臂: [1, -1, -1, 1, 1, 1] 6个关节
    - 左夹爪: [1] 1维
    - 右臂: [1, -1, -1, 1, 1, 1] 6个关节
    - 右夹爪: [1] 1维
    其中 -1 表示该关节角度需要取反
    """
    return np.array([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1])


def _normalize(x, min_val, max_val):
    """将值从 [min_val, max_val] 范围归一化到 [0, 1] 范围。
    
    功能说明:
    标准的最小-最大归一化函数，用于将不同范围的物理量统一到 [0, 1] 区间。
    
    参数:
        x: 待归一化的值
        min_val: 原始范围的最小值
        max_val: 原始范围的最大值
        
    返回:
        归一化后的值，范围在 [0, 1]
    """
    return (x - min_val) / (max_val - min_val)


def _unnormalize(x, min_val, max_val):
    """将 [0, 1] 范围的值反归一化到 [min_val, max_val] 范围。
    
    功能说明:
    归一化的逆操作，将标准化的值还原到原始物理量的范围。
    
    参数:
        x: 归一化的值，范围在 [0, 1]
        min_val: 目标范围的最小值
        max_val: 目标范围的最大值
        
    返回:
        反归一化后的值，范围在 [min_val, max_val]
    """
    return x * (max_val - min_val) + min_val


def _gripper_to_angular(value):
    """将 Aloha 夹爪位置从线性空间转换到角度空间（用于输入数据）。
    
    功能说明:
    Aloha 系统使用线性化的夹爪位置表示，而 Pi0 预训练模型使用角度表示。
    此函数执行从 Aloha 线性空间到 Pi0 角度空间的转换。
    
    实现细节:
    1. 反归一化：从 [0, 1] 恢复到 Aloha 的线性位置 [0.01844, 0.05800] 米
       （PUPPET_GRIPPER_POSITION_OPEN 到 PUPPET_GRIPPER_POSITION_CLOSED）
    2. 线性到角度转换：使用 Interbotix 机械臂的逆运动学
       - 根据连杆长度和舵机半径计算关节角度
       - 使用余弦定理的逆变换
       - 参数来自 Interbotix 代码：arm_length=0.036m, horn_radius=0.022m
    3. 重新归一化：转换到 Pi0 的角度范围 [0.5476, 1.6296] 弧度
       （对应编码器计数 2405-3110，总共4096计数，零点在2048）
    
    参数:
        value: Aloha 归一化的夹爪位置，范围 [0, 1]
        
    返回:
        Pi0 归一化的夹爪角度，范围 [0, 1]
    """
    # 第一步：反归一化到 Aloha 的物理线性位置（米）
    # 这些值来自 Aloha 代码中的常量
    value = _unnormalize(value, min_val=0.01844, max_val=0.05800)

    # 第二步：从线性位置转换为角度（弧度）
    # 这是 Interbotix 代码中角度到线性转换的逆过程
    def linear_to_radian(linear_position, arm_length, horn_radius):
        """使用余弦定理逆变换计算关节角度。"""
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        # 使用 arcsin 并 clip 到 [-1, 1] 以避免数值误差
        return np.arcsin(np.clip(value, -1.0, 1.0))

    # 常量取自 Interbotix 机械臂的物理参数
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # 第三步：归一化到 Pi0 的角度范围
    # Pi0 夹爪数据在编码器计数 (2405, 3110) 之间归一化为 (0, 1)
    # 编码器总共有 4096 个计数，Aloha 的零点在 2048
    # 转换为弧度后，归一化输入范围是 (0.5476, 1.6296)
    return _normalize(value, min_val=0.5476, max_val=1.6296)


def _gripper_from_angular(value):
    """将 Pi0 夹爪角度转换到 Aloha 夹爪角度（用于输出数据）。
    
    功能说明:
    这是 _gripper_to_angular 的部分逆过程，将模型输出的角度转换为
    Aloha 机器人可以理解的角度表示。注意：单位仍是角度，但范围不同。
    
    实现细节:
    1. 偏移调整：Pi0 的归一化零点与 Aloha 不同，需要加上偏移量 0.5476
       （这个常量的推导见 _gripper_to_angular 的注释）
    2. 重新归一化：转换到 Aloha 的角度范围 [-0.6213, 1.4910] 弧度
       （对应 PUPPET_GRIPPER_JOINT_OPEN 到 PUPPET_GRIPPER_JOINT_CLOSE）
    
    注意：
    - 由于 Trossen 模型的预测已经是弧度，所以不需要缩放输出
    - 这里只是调整角度范围，没有进行线性-角度转换
    
    参数:
        value: Pi0 预测的夹爪角度
        
    返回:
        Aloha 归一化的夹爪角度，范围 [0, 1]
    """
    # 由于 Trossen 模型的预测已经是弧度单位，不需要额外缩放
    # 偏移常量的推导见 _gripper_to_angular 函数的说明
    value = value + 0.5476

    # 归一化到 Aloha 的关节角度范围
    # 这些值来自 Aloha 代码中的常量：
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return _normalize(value, min_val=-0.6213, max_val=1.4910)


def _gripper_from_angular_inv(value):
    """_gripper_from_angular 的精确逆函数（用于训练数据）。
    
    功能说明:
    在训练时，需要将真实的 Aloha 动作数据转换为模型训练空间。
    这个函数直接反转 _gripper_from_angular 的操作。
    
    实现细节:
    1. 反归一化：从 [0, 1] 恢复到 Aloha 角度范围 [-0.6213, 1.4910]
    2. 逆偏移：减去偏移量 0.5476，恢复到 Pi0 的角度表示
    
    参数:
        value: Aloha 归一化的夹爪角度，范围 [0, 1]
        
    返回:
        Pi0 角度空间的夹爪角度
    """
    # 直接反转 _gripper_from_angular 函数的操作
    # 步骤1: 反归一化
    value = _unnormalize(value, min_val=-0.6213, max_val=1.4910)
    # 步骤2: 移除偏移
    return value - 0.5476


def _decode_aloha(data: dict, *, adapt_to_pi: bool = False) -> dict:
    """解码 Aloha 原始数据，转换图像格式和状态空间。
    
    功能说明:
    这是一个辅助函数，负责将 Aloha 机器人的原始传感器数据转换为
    模型可以处理的标准格式。主要处理两方面：图像格式和状态空间。
    
    实现细节:
    1. 状态解码：
       - state 是14维向量 [左臂6关节, 左夹爪1维, 右臂6关节, 右夹爪1维]
       - 如果 adapt_to_pi=True，执行关节翻转和夹爪空间转换
    
    2. 图像转换：
       - 如果图像是浮点类型 [0, 1]，转换为 uint8 [0, 255]
       - 转换图像维度顺序：从 [channel, height, width] 到 [height, width, channel]
       - 这是因为模型期望 HWC 格式（OpenCV/PIL 标准）而不是 CHW 格式（PyTorch 标准）
    
    参数:
        data: 包含 images 和 state 的原始数据字典
        adapt_to_pi: 是否转换到 Pi0 训练空间
        
    返回:
        转换后的数据字典，图像为 HWC uint8 格式，状态为适配后的空间
    """
    # state 结构: [左臂关节角度, 左臂夹爪, 右臂关节角度, 右臂夹爪]
    # 维度大小: [6, 1, 6, 1] = 总共14维
    state = np.asarray(data["state"])
    state = _decode_state(state, adapt_to_pi=adapt_to_pi)

    def convert_image(img):
        """转换单张图像的格式。"""
        img = np.asarray(img)
        # 如果使用浮点图像 [0, 1]，转换为 uint8 [0, 255]
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        # 从 PyTorch 的 [channel, height, width] 转换为标准的 [height, width, channel]
        return einops.rearrange(img, "c h w -> h w c")

    images = data["images"]
    # 对所有摄像头图像应用转换
    images_dict = {name: convert_image(img) for name, img in images.items()}

    # 更新数据字典
    data["images"] = images_dict
    data["state"] = state
    return data


def _decode_state(state: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    """解码状态数据，可选地转换到 Pi0 训练空间。
    
    功能说明:
    将 Aloha 机器人的状态向量转换为模型训练时使用的状态表示。
    
    实现细节:
    如果 adapt_to_pi=True，执行两步转换：
    1. 关节翻转：使用掩码翻转特定关节的符号
       - 某些关节在 Aloha 和 Pi0 中使用相反的正方向约定
    2. 夹爪空间转换：将夹爪从线性位置转换为角度表示
       - state[6] 是左夹爪，state[13] 是右夹爪
       - 反转 Aloha 运行时应用的线性化变换
    
    参数:
        state: Aloha 的14维状态向量
        adapt_to_pi: 是否转换到 Pi0 空间
        
    返回:
        转换后的状态向量
    """
    if adapt_to_pi:
        # 翻转需要反转的关节角度
        state = _joint_flip_mask() * state
        # 反转 Aloha 运行时对夹爪应用的变换
        # state[6] 是左臂夹爪，state[13] 是右臂夹爪
        state[[6, 13]] = _gripper_to_angular(state[[6, 13]])
    return state


def _encode_actions(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    """编码动作数据，从 Pi0 空间转换回 Aloha 执行空间（用于推理输出）。
    
    功能说明:
    将模型预测的动作转换为机器人可以直接执行的格式。
    这是 _decode_state 的逆过程，用于推理时的输出转换。
    
    实现细节:
    如果 adapt_to_pi=True，执行两步转换：
    1. 关节翻转：恢复关节角度的符号到 Aloha 约定
    2. 夹爪空间转换：将夹爪从 Pi0 角度空间转换为 Aloha 角度空间
       - actions[:, 6] 是左夹爪，actions[:, 13] 是右夹爪
       - 注意：这里只转换角度范围，不转换为线性空间
    
    参数:
        actions: 模型预测的动作序列，形状 [action_horizon, 14]
        adapt_to_pi: 是否执行 Pi0 空间的转换
        
    返回:
        Aloha 机器人可执行的动作序列
    """
    if adapt_to_pi:
        # 翻转关节角度，恢复到 Aloha 的约定
        actions = _joint_flip_mask() * actions
        # 将夹爪从 Pi0 角度空间转换为 Aloha 角度空间
        actions[:, [6, 13]] = _gripper_from_angular(actions[:, [6, 13]])
    return actions


def _encode_actions_inv(actions: np.ndarray, *, adapt_to_pi: bool = False) -> np.ndarray:
    """编码动作数据的逆函数，从 Aloha 空间转换到 Pi0 训练空间（用于训练输入）。
    
    功能说明:
    在训练时，需要将真实的 Aloha 动作数据转换为模型训练空间。
    这个函数执行与 _encode_actions 相反的操作。
    
    实现细节:
    如果 adapt_to_pi=True，执行两步转换：
    1. 关节翻转：将 Aloha 关节角度转换为 Pi0 约定
    2. 夹爪空间逆转换：使用 _gripper_from_angular_inv 精确反转
       - 这确保训练数据与模型输出空间一致
    
    参数:
        actions: Aloha 的真实动作序列，形状 [action_horizon, 14]
        adapt_to_pi: 是否执行 Pi0 空间的转换
        
    返回:
        Pi0 训练空间的动作序列
    """
    if adapt_to_pi:
        # 翻转关节角度到 Pi0 约定
        actions = _joint_flip_mask() * actions
        # 使用逆函数将夹爪转换到 Pi0 训练空间
        actions[:, [6, 13]] = _gripper_from_angular_inv(actions[:, [6, 13]])
    return actions
