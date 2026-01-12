# Ignore lint errors because this file is mostly copied from ACT (https://github.com/tonyzhaozh/act).
# ruff: noqa
import collections
import time
from typing import Optional, List
import dm_env
from interbotix_xs_modules.arm import InterbotixManipulatorXS
from interbotix_xs_msgs.msg import JointSingleCommand
import numpy as np

from examples.aloha_real import constants
from examples.aloha_real import robot_utils

# This is the reset position that is used by the standard Aloha runtime.
DEFAULT_RESET_POSITION = [0, -0.96, 1.16, 0, -0.3, 0]


class RealEnv:
    """
    真实机器人双臂操作环境。
    
    功能说明:
    这个类封装了与真实 Aloha 机器人硬件交互的所有逻辑，包括读取传感器数据（关节位置、速度、图像）
    和发送控制指令（移动手臂、控制夹爪）。它遵循 dm_env 的接口风格。

    动作空间 (Action space): 14维向量
        [left_arm_qpos (6),             # 左臂绝对关节位置 (弧度)
         left_gripper_positions (1),    # 左夹爪归一化位置 (0: 关闭, 1: 打开)
         right_arm_qpos (6),            # 右臂绝对关节位置 (弧度)
         right_gripper_positions (1),]  # 右夹爪归一化位置 (0: 关闭, 1: 打开)

    观测空间 (Observation space): 字典
        "qpos": 14维向量，结构同动作空间
        "qvel": 14维向量，关节速度
        "images": 字典，包含4个摄像头的图像数据 (480x640x3, uint8)
            - cam_high: 高位视角
            - cam_low: 低位视角
            - cam_left_wrist: 左腕视角
            - cam_right_wrist: 右腕视角
    """

    def __init__(self, init_node, *, reset_position: Optional[List[float]] = None, setup_robots: bool = True):
        """初始化真实环境。
        
        参数:
            init_node: 是否初始化 ROS 节点 (通常主进程为 True)。
            reset_position: 机器人复位时的关节位置 (6维)。
            setup_robots: 是否执行机器人的启动设置序列。
        """
        # reset_position = START_ARM_POSE[:6]
        self._reset_position = reset_position[:6] if reset_position else DEFAULT_RESET_POSITION

        # 初始化左右从手 (Puppet) 机器人接口
        # InterbotixManipulatorXS 是与硬件通信的核心类
        self.puppet_bot_left = InterbotixManipulatorXS(
            robot_model="vx300s",
            group_name="arm",
            gripper_name="gripper",
            robot_name="puppet_left",
            init_node=init_node,
        )
        self.puppet_bot_right = InterbotixManipulatorXS(
            robot_model="vx300s", group_name="arm", gripper_name="gripper", robot_name="puppet_right", init_node=False
        )
        if setup_robots:
            self.setup_robots()

        # 初始化数据记录器，用于读取状态和图像
        self.recorder_left = robot_utils.Recorder("left", init_node=False)
        self.recorder_right = robot_utils.Recorder("right", init_node=False)
        self.image_recorder = robot_utils.ImageRecorder(init_node=False)
        self.gripper_command = JointSingleCommand(name="gripper")

    def setup_robots(self):
        """执行机器人的启动设置序列 (如设置电机模式)。"""
        robot_utils.setup_puppet_bot(self.puppet_bot_left)
        robot_utils.setup_puppet_bot(self.puppet_bot_right)

    def get_qpos(self):
        """获取当前的关节位置 (14维)。
        
        实现细节:
        从 recorder 读取原始数据，提取手臂关节 (前6维) 和夹爪位置 (第8维)。
        注意：夹爪位置会经过归一化处理。
        """
        left_qpos_raw = self.recorder_left.qpos
        right_qpos_raw = self.recorder_right.qpos
        left_arm_qpos = left_qpos_raw[:6]
        right_arm_qpos = right_qpos_raw[:6]
        left_gripper_qpos = [
            constants.PUPPET_GRIPPER_POSITION_NORMALIZE_FN(left_qpos_raw[7])
        ]  # this is position not joint
        right_gripper_qpos = [
            constants.PUPPET_GRIPPER_POSITION_NORMALIZE_FN(right_qpos_raw[7])
        ]  # this is position not joint
        return np.concatenate([left_arm_qpos, left_gripper_qpos, right_arm_qpos, right_gripper_qpos])

    def get_qvel(self):
        """获取当前的关节速度 (14维)。"""
        left_qvel_raw = self.recorder_left.qvel
        right_qvel_raw = self.recorder_right.qvel
        left_arm_qvel = left_qvel_raw[:6]
        right_arm_qvel = right_qvel_raw[:6]
        left_gripper_qvel = [constants.PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN(left_qvel_raw[7])]
        right_gripper_qvel = [constants.PUPPET_GRIPPER_VELOCITY_NORMALIZE_FN(right_qvel_raw[7])]
        return np.concatenate([left_arm_qvel, left_gripper_qvel, right_arm_qvel, right_gripper_qvel])

    def get_effort(self):
        """获取当前的关节力矩/电流 (14维)。"""
        left_effort_raw = self.recorder_left.effort
        right_effort_raw = self.recorder_right.effort
        left_robot_effort = left_effort_raw[:7]
        right_robot_effort = right_effort_raw[:7]
        return np.concatenate([left_robot_effort, right_robot_effort])

    def get_images(self):
        """获取当前的图像数据。"""
        return self.image_recorder.get_images()

    def set_gripper_pose(self, left_gripper_desired_pos_normalized, right_gripper_desired_pos_normalized):
        """设置夹爪的目标位置。
        
        参数:
            left_gripper_desired_pos_normalized: 左夹爪归一化位置 [0, 1]
            right_gripper_desired_pos_normalized: 右夹爪归一化位置 [0, 1]
            
        实现细节:
        将归一化位置反归一化为实际的关节值，并通过 ROS 发布指令。
        """
        left_gripper_desired_joint = constants.PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(left_gripper_desired_pos_normalized)
        self.gripper_command.cmd = left_gripper_desired_joint
        self.puppet_bot_left.gripper.core.pub_single.publish(self.gripper_command)

        right_gripper_desired_joint = constants.PUPPET_GRIPPER_JOINT_UNNORMALIZE_FN(
            right_gripper_desired_pos_normalized
        )
        self.gripper_command.cmd = right_gripper_desired_joint
        self.puppet_bot_right.gripper.core.pub_single.publish(self.gripper_command)

    def _reset_joints(self):
        """将手臂移动到预设的复位位置。"""
        robot_utils.move_arms(
            [self.puppet_bot_left, self.puppet_bot_right], [self._reset_position, self._reset_position], move_time=1
        )

    def _reset_gripper(self):
        """重置夹爪状态。
        
        实现细节:
        先闭合再打开。注意：这与原始 Aloha 代码不同（原始是先开后闭）。
        Pi 的数据是在夹爪开启状态下收集的，且保持闭合可能增加电机故障率。
        """
        robot_utils.move_grippers(
            [self.puppet_bot_left, self.puppet_bot_right], [constants.PUPPET_GRIPPER_JOINT_CLOSE] * 2, move_time=1
        )
        robot_utils.move_grippers(
            [self.puppet_bot_left, self.puppet_bot_right], [constants.PUPPET_GRIPPER_JOINT_OPEN] * 2, move_time=0.5
        )

    def get_observation(self):
        """获取完整的观测数据包。"""
        obs = collections.OrderedDict()
        obs["qpos"] = self.get_qpos()
        obs["qvel"] = self.get_qvel()
        obs["effort"] = self.get_effort()
        obs["images"] = self.get_images()
        return obs

    def get_reward(self):
        """获取奖励值 (真实环境中通常为0或手动定义)。"""
        return 0

    def reset(self, *, fake=False):
        """重置环境。
        
        参数:
            fake: 如果为 True，跳过物理机器人的动作，仅返回当前观测。
                 用于数据采集时的初始帧捕获。
        """
        if not fake:
            # Reboot puppet robot gripper motors
            self.puppet_bot_left.dxl.robot_reboot_motors("single", "gripper", True)
            self.puppet_bot_right.dxl.robot_reboot_motors("single", "gripper", True)
            self._reset_joints()
            self._reset_gripper()
        return dm_env.TimeStep(
            step_type=dm_env.StepType.FIRST, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )

    def step(self, action):
        """执行一步动作。
        
        参数:
            action: 14维动作向量 [左臂(6)+左爪(1)+右臂(6)+右爪(1)]
            
        实现细节:
        1. 解析动作向量。
        2. 发送手臂关节位置指令 (非阻塞)。
        3. 发送夹爪位置指令。
        4. 等待一个时间步长 (DT)。
        5. 返回新的观测。
        """
        state_len = int(len(action) / 2)
        left_action = action[:state_len]
        right_action = action[state_len:]
        self.puppet_bot_left.arm.set_joint_positions(left_action[:6], blocking=False)
        self.puppet_bot_right.arm.set_joint_positions(right_action[:6], blocking=False)
        self.set_gripper_pose(left_action[-1], right_action[-1])
        time.sleep(constants.DT)
        return dm_env.TimeStep(
            step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation()
        )


def get_action(master_bot_left, master_bot_right):
    """从主手 (Master) 机器人获取动作指令。
    
    功能说明:
    用于遥操作数据采集。读取主手的当前状态，将其作为从手 (Puppet) 的目标动作。
    
    返回:
        14维动作向量。
    """
    action = np.zeros(14)  # 6 joint + 1 gripper, for two arms
    # Arm actions
    action[:6] = master_bot_left.dxl.joint_states.position[:6]
    action[7 : 7 + 6] = master_bot_right.dxl.joint_states.position[:6]
    # Gripper actions
    action[6] = constants.MASTER_GRIPPER_JOINT_NORMALIZE_FN(master_bot_left.dxl.joint_states.position[6])
    action[7 + 6] = constants.MASTER_GRIPPER_JOINT_NORMALIZE_FN(master_bot_right.dxl.joint_states.position[6])

    return action


def make_real_env(init_node, *, reset_position: Optional[List[float]] = None, setup_robots: bool = True) -> RealEnv:
    """创建真实环境实例的工厂函数。"""
    return RealEnv(init_node, reset_position=reset_position, setup_robots=setup_robots)
