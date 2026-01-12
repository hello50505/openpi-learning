import dataclasses
import enum
import logging
import socket

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """支持的机器人环境类型。"""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """从训练好的 Checkpoint 加载策略。"""

    # 训练配置名称 (例如 "pi0_aloha_sim")。
    config: str
    # Checkpoint 目录路径 (例如 "checkpoints/pi0_aloha_sim/exp/10000")。
    dir: str


@dataclasses.dataclass
class Default:
    """使用指定环境的默认策略。"""


@dataclasses.dataclass
class Args:
    """serve_policy 脚本的命令行参数。"""

    # 目标环境。仅当使用默认策略时有效。
    env: EnvMode = EnvMode.ALOHA_SIM

    # 默认提示词。如果输入数据中没有 "prompt" 字段，或者模型没有内置默认提示词，则使用此值。
    default_prompt: str | None = None

    # 服务监听端口。
    port: int = 8000
    # 是否记录策略的行为用于调试。
    record: bool = False

    # 指定如何加载策略。如果不提供，将使用环境的默认策略。
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# 每个环境对应的默认 Checkpoint 配置。
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """为给定环境创建默认策略。
    
    功能说明:
    根据 `DEFAULT_CHECKPOINT` 字典查找环境对应的配置和权重路径，并加载策略。
    """
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """根据参数创建策略实例。
    
    功能说明:
    - 如果用户指定了具体的 Checkpoint (config + dir)，则加载该 Checkpoint。
    - 如果用户选择 Default，则根据 env 参数加载默认策略。
    """
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    """主函数：启动 WebSocket 策略服务器。
    
    功能说明:
    1. 创建策略实例 (create_policy)。
    2. (可选) 如果启用了 record，用 PolicyRecorder 包装策略以记录数据。
    3. 获取本机 IP 并打印日志。
    4. 初始化 WebsocketPolicyServer 并开始监听端口 (默认 8000)。
       服务器将接收客户端发送的观测数据，运行策略推理，并返回动作。
    """
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
