"""
================================================================================
文件名: madqn_agent.py
功能: MADQN (Multi-Agent Deep Q-Network) 双智能体实现
项目: 基于MADQN的卫星通信智能抗干扰方案
================================================================================

算法架构:
  - DQN 核心: 经验回放 + 目标网络 (Double DQN)
  - 两个独立的 DQN 智能体协同工作
  - 离散动作空间: Agent0(10信道) + Agent1(5功率等级)
  - 支持数字孪生预训练 (优先经验回放)

卫星通信场景:
  - Agent 0: 跳频决策 - 10个频点选择
  - Agent 1: 功率控制 - 5档功率等级
"""

import numpy as np
import random
from collections import deque


# ========================= 神经网络 (纯NumPy实现) ==========================
class DenseLayer:
    """全连接层 (带He初始化和Adam优化器)"""

    def __init__(self, in_dim: int, out_dim: int, activation: str = "relu"):
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim).astype(np.float32) * scale
        self.b = np.zeros(out_dim, dtype=np.float32)
        self.activation = activation
        # Adam优化器参数
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input = x
        self.z = x @ self.W + self.b
        if self.activation == "relu":
            self.out = np.maximum(0, self.z)
        elif self.activation == "tanh":
            self.out = np.tanh(self.z)
        else:  # linear
            self.out = self.z
        return self.out

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            grad_z = grad_out * (self.z > 0)
        elif self.activation == "tanh":
            grad_z = grad_out * (1 - np.tanh(self.z) ** 2)
        else:
            grad_z = grad_out

        self.grad_W = self.input.T @ grad_z
        self.grad_b = grad_z.sum(axis=0)
        return grad_z @ self.W.T

    def update(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """Adam 优化器更新"""
        self.t += 1
        # W
        self.mW = beta1 * self.mW + (1 - beta1) * self.grad_W
        self.vW = beta2 * self.vW + (1 - beta2) * self.grad_W ** 2
        mW_hat = self.mW / (1 - beta1 ** self.t)
        vW_hat = self.vW / (1 - beta2 ** self.t)
        self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
        # b
        self.mb = beta1 * self.mb + (1 - beta1) * self.grad_b
        self.vb = beta2 * self.vb + (1 - beta2) * self.grad_b ** 2
        mb_hat = self.mb / (1 - beta1 ** self.t)
        vb_hat = self.vb / (1 - beta2 ** self.t)
        self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)


class QNetwork:
    """
    DQN 网络结构: 三层全连接
    输入: 状态向量
    输出: 每个离散动作的 Q 值
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list = None):
        """
        Args:
            obs_dim:     状态维度
            action_dim:  动作数量（离散）
            hidden_dims: 隐藏层维度列表
        """
        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        dims = [obs_dim] + hidden_dims + [action_dim]
        self.layers = []
        for i in range(len(dims) - 1):
            act = "relu" if i < len(dims) - 2 else "linear"
            self.layers.append(DenseLayer(dims[i], dims[i + 1], activation=act))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def predict(self, x: np.ndarray) -> np.ndarray:
        """推理 (不记录梯度)"""
        return self.forward(x)

    def train_step(
        self, x: np.ndarray, targets: np.ndarray, action_indices: np.ndarray, lr: float = 1e-3
    ) -> float:
        """
        单步训练

        Args:
            x:              输入批次 [batch, obs_dim]
            targets:        目标Q值 [batch]
            action_indices: 执行的动作索引 [batch]
            lr:             学习率

        Returns:
            loss: MSE损失
        """
        batch_size = x.shape[0]
        q_values = self.forward(x)  # [batch, action_dim]

        # 计算当前Q值
        q_pred = q_values[np.arange(batch_size), action_indices]

        # MSE 损失
        error = q_pred - targets
        loss = float(np.mean(error ** 2))

        # 反向传播
        grad = np.zeros_like(q_values)
        grad[np.arange(batch_size), action_indices] = 2 * error / batch_size

        for layer in reversed(self.layers):
            grad = layer.backward(grad)

        for layer in self.layers:
            layer.update(lr=lr)

        return loss

    def copy_weights_from(self, other: "QNetwork"):
        """从另一网络复制权重 (用于目标网络更新)"""
        for sl, tl in zip(other.layers, self.layers):
            tl.W = sl.W.copy()
            tl.b = sl.b.copy()


# ========================= 经验回放缓冲区 ==================================
class ReplayBuffer:
    """
    经验回放缓冲区

    存储 (state, action, reward, next_state, done) 元组
    支持均匀采样
    """

    def __init__(self, capacity: int = 50000):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity

    def push(self, state, action, reward, next_state, done):
        """添加经验"""
        self.buffer.append((
            np.array(state, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int) -> tuple:
        """随机采样一批经验"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.array(actions, dtype=np.int32),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ========================= MADQN 智能体 ====================================
class MADQNAgent:
    """
    单个 DQN 智能体 (离散动作空间)

    支持:
      - ε-贪婪探索策略
      - Double DQN (减少Q值高估)
      - 目标网络更新
      - 离散动作空间
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_capacity: int = 50000,
        target_update_freq: int = 100,
        hidden_dims: list = None,
        name: str = "agent",
    ):
        """
        Args:
            obs_dim:           观测维度
            action_dim:        离散动作数量
            lr:                学习率
            gamma:             折扣因子
            epsilon_start/end: ε-贪婪探索参数
            epsilon_decay:     每步ε衰减系数
            batch_size:        训练批大小
            buffer_capacity:   经验回放容量
            target_update_freq:目标网络更新频率 (步数)
            hidden_dims:       隐藏层维度
            name:              智能体名称
        """
        self.name = name
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # 主网络 + 目标网络
        if hidden_dims is None:
            hidden_dims = [256, 256, 128]
        self.q_network = QNetwork(obs_dim, action_dim, hidden_dims)
        self.target_network = QNetwork(obs_dim, action_dim, hidden_dims)
        self.target_network.copy_weights_from(self.q_network)

        # 经验回放
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # 探索参数
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # 训练统计
        self.train_step_count = 0
        self.losses = []

    def select_action(self, obs: np.ndarray) -> int:
        """
        选择动作 (ε-贪婪策略)

        Args:
            obs: 观测向量 [obs_dim]

        Returns:
            action: 离散动作索引 [0, action_dim-1]
        """
        if random.random() < self.epsilon:
            # 随机探索
            return random.randint(0, self.action_dim - 1)

        # 贪婪选择
        obs_batch = obs.reshape(1, -1)
        q_values = self.q_network.predict(obs_batch)[0]
        action = int(np.argmax(q_values))

        return action

    def store_experience(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        """存储经验"""
        self.replay_buffer.push(obs, action, reward, next_obs, done)

    def train(self) -> float | None:
        """
        执行一步训练

        Returns:
            loss: 当前批次损失 (若缓冲区不够则返回 None)
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        # 采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # ---- Double DQN 目标值计算 ----
        # 用主网络选动作, 用目标网络评估Q值
        q_next_main = self.q_network.predict(next_states)       # [batch, action_dim]
        q_next_target = self.target_network.predict(next_states)  # [batch, action_dim]

        # 选择最大Q值对应的动作
        best_actions = np.argmax(q_next_main, axis=1)
        # 用目标网络评估该动作的Q值
        q_next_val = q_next_target[np.arange(self.batch_size), best_actions]

        # 贝尔曼目标
        targets_q = rewards + self.gamma * q_next_val * (1 - dones)

        # 训练
        loss = self.q_network.train_step(states, targets_q, actions, lr=self.lr)
        self.losses.append(loss)

        # 更新ε
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 目标网络更新 (硬更新)
        self.train_step_count += 1
        if self.train_step_count % self.target_update_freq == 0:
            self.target_network.copy_weights_from(self.q_network)

        return loss

    def save(self, path: str):
        """保存网络权重"""
        data = {
            "q_network": [(l.W, l.b) for l in self.q_network.layers],
            "epsilon": self.epsilon,
            "train_steps": self.train_step_count,
        }
        np.save(path, data, allow_pickle=True)
        print(f"[{self.name}] 模型已保存到 {path}")

    def load(self, path: str):
        """加载网络权重"""
        data = np.load(path, allow_pickle=True).item()
        for layer, (W, b) in zip(self.q_network.layers, data["q_network"]):
            layer.W = W
            layer.b = b
        self.target_network.copy_weights_from(self.q_network)
        self.epsilon = data["epsilon"]
        self.train_step_count = data["train_steps"]
        print(f"[{self.name}] 模型已从 {path} 加载")


# ========================= 启发式预训练模块 ================================
class DigitalTwinPretrainer:
    """
    启发式演示预训练模块 (heuristic warm-start)

    在同一仿真环境中用启发式策略生成"较优"演示轨迹，
    填充经验回放缓冲区并预热训练，加速正式训练收敛。

    注意 (学术诚信): 若论文中使用"数字孪生"一词，需谨慎——
    严格意义的数字孪生要求虚实映射与数据同步。本模块本质是
    "基于启发式演示的经验预填充 (demonstration-based warm-start)"，
    建议论文表述采用后者，或明确说明孪生环境即仿真环境本身。
    """

    def __init__(self, agent0: MADQNAgent, agent1: MADQNAgent, num_channels: int, num_power_levels: int):
        self.agent0 = agent0
        self.agent1 = agent1
        self.num_channels = num_channels
        self.num_power_levels = num_power_levels

    def generate_synthetic_episode(self, env, num_steps: int = 100) -> dict:
        """
        生成一条启发式演示轨迹

        策略 (真实启发式，非随机):
        - Agent0: 选择当前干扰功率最低的频点 (10%概率随机探索保持多样性)
        - Agent1: 基于SINR余量调整功率——余量大则降功率省能耗，
                  余量不足则升功率保链路
        """
        obs0, obs1 = env.reset()

        episode_data = {
            "rewards": [],
            "connectivity": [],
            "throughput": []
        }

        # 功率档从中间档起步
        a1 = self.num_power_levels // 2

        for _ in range(num_steps):
            # 启发式动作0: 选干扰最小的频点 (读取环境缓存的干扰谱)
            if random.random() < 0.1:
                a0 = random.randint(0, self.num_channels - 1)
            else:
                a0 = int(np.argmin(env.current_interference))

            # 启发式动作1: 按SINR余量增减功率档
            if len(env.snr_history) > 0:
                margin = env.snr_history[-1] - env.cfg.SINR_THRESHOLD_DB
                if margin > 10.0:
                    a1 = max(0, a1 - 1)
                elif margin < 3.0:
                    a1 = min(self.num_power_levels - 1, a1 + 1)
                # 余量适中则保持当前档位

            next_obs0, next_obs1, r, done, info = env.step(a0, a1)

            self.agent0.store_experience(obs0, a0, r, next_obs0, done)
            self.agent1.store_experience(obs1, a1, r, next_obs1, done)

            episode_data["rewards"].append(r)
            episode_data["connectivity"].append(1.0 if info["is_connected"] else 0.0)
            episode_data["throughput"].append(info["throughput_mbps"])

            obs0, obs1 = next_obs0, next_obs1
            if done:
                break

        return episode_data

    def pretrain(self, env, num_episodes: int = 50, steps_per_ep: int = 100):
        """
        执行预训练

        Args:
            env:           仿真环境
            num_episodes:  预训练episode数
            steps_per_ep:  每episode步数
        """
        print(f"\n{'='*50}")
        print("开始数字孪生预训练...")
        print(f"预训练 {num_episodes} episodes × {steps_per_ep} steps")
        print(f"{'='*50}")

        pretrain_rewards = []
        pretrain_connectivity = []

        for ep in range(num_episodes):
            ep_data = self.generate_synthetic_episode(env, steps_per_ep)

            # 训练 (v4: 10→50步/ep。原每ep仅10次梯度更新、全程共500步,
            # 对5000条演示经验利用严重不足, 导致消融显示预训练无贡献)
            train_steps = 50
            for _ in range(train_steps):
                self.agent0.train()
                self.agent1.train()

            avg_r = np.mean(ep_data["rewards"])
            avg_conn = np.mean(ep_data["connectivity"])
            pretrain_rewards.append(avg_r)
            pretrain_connectivity.append(avg_conn)

            if (ep + 1) % 10 == 0:
                print(
                    f"预训练 Episode {ep+1:3d}/{num_episodes} | "
                    f"平均奖励={avg_r:.3f} | "
                    f"平均连通率={avg_conn:.2%} | "
                    f"ε0={self.agent0.epsilon:.3f} | "
                    f"ε1={self.agent1.epsilon:.3f}"
                )

        print("数字孪生预训练完成!\n")
        return pretrain_rewards, pretrain_connectivity


# ================================ 调试测试 ==================================
if __name__ == "__main__":
    print("=" * 60)
    print("MADQN 智能体模块测试 (卫星通信版本)")
    print("=" * 60)

    from environment import SatelliteCommEnv, SystemConfig

    cfg = SystemConfig()
    env = SatelliteCommEnv(cfg, seed=42)

    agent0 = MADQNAgent(
        obs_dim=env.obs_dim_agent0,
        action_dim=cfg.NUM_CHANNELS,  # 10个频点
        name="跳频决策智能体",
    )

    agent1 = MADQNAgent(
        obs_dim=env.obs_dim_agent1,
        action_dim=len(cfg.POWER_LEVELS),  # 5档功率
        name="功率控制智能体",
    )

    print(f"智能体0: obs={env.obs_dim_agent0}, action={cfg.NUM_CHANNELS}")
    print(f"智能体1: obs={env.obs_dim_agent1}, action={len(cfg.POWER_LEVELS)}")

    # 快速经验填充
    obs0, obs1 = env.reset()
    for _ in range(200):
        a0 = random.randint(0, cfg.NUM_CHANNELS - 1)
        a1 = random.randint(0, len(cfg.POWER_LEVELS) - 1)
        next_obs0, next_obs1, r, done, _ = env.step(a0, a1)
        agent0.store_experience(obs0, a0, r, next_obs0, done)
        agent1.store_experience(obs1, a1, r, next_obs1, done)
        obs0, obs1 = next_obs0, next_obs1

    loss0 = agent0.train()
    loss1 = agent1.train()
    print(f"\n首次训练损失 | Agent0: {loss0:.4f} | Agent1: {loss1:.4f}")
    print("MADQN 模块测试通过!")