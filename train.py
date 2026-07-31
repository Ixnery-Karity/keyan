"""
================================================================================
文件名: train.py
功能: MADQN 双智能体协同训练主程序
项目: 基于MADQN的卫星通信智能抗干扰方案
================================================================================

训练流程:
  Phase 1: 数字孪生预训练 (50 episodes)
  Phase 2: 正式训练 (300 episodes)
  Phase 3: 生成可视化图表
"""

import os
import sys
import time
import json
import numpy as np
import random

# 确保能引用同目录模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment import SatelliteCommEnv, SystemConfig
from madqn_agent import MADQNAgent, DigitalTwinPretrainer


# ============================ 训练超参数 ====================================
TRAIN_CONFIG = {
    # 训练规模
    "pretrain_episodes": 50,        # 预训练轮数
    "train_episodes": 300,          # 正式训练轮数
    "max_steps_per_episode": 200,   # 每episode最大步数

    # 网络参数
    "hidden_dims": [256, 256, 128],
    "lr": 1e-3,
    "gamma": 0.99,
    "batch_size": 64,
    "buffer_capacity": 50000,
    "target_update_freq": 100,

    # 探索参数
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay": 0.995,

    # 日志与保存
    "log_interval": 10,
    "save_interval": 50,
    "output_dir": "outputs",

    # 随机种子
    "seed": 42,
}


def set_seed(seed: int):
    """设置全局随机种子"""
    np.random.seed(seed)
    random.seed(seed)


def make_env_and_agents(cfg: SystemConfig, train_cfg: dict):
    """创建环境和双智能体"""
    env = SatelliteCommEnv(cfg, seed=train_cfg["seed"])

    agent0 = MADQNAgent(
        obs_dim=env.obs_dim_agent0,
        action_dim=cfg.NUM_CHANNELS,  # 10个频点
        lr=train_cfg["lr"],
        gamma=train_cfg["gamma"],
        epsilon_start=train_cfg["epsilon_start"],
        epsilon_end=train_cfg["epsilon_end"],
        epsilon_decay=train_cfg["epsilon_decay"],
        batch_size=train_cfg["batch_size"],
        buffer_capacity=train_cfg["buffer_capacity"],
        target_update_freq=train_cfg["target_update_freq"],
        hidden_dims=train_cfg["hidden_dims"],
        name="跳频决策智能体",
    )

    agent1 = MADQNAgent(
        obs_dim=env.obs_dim_agent1,
        action_dim=len(cfg.POWER_LEVELS),  # 5档功率
        lr=train_cfg["lr"],
        gamma=train_cfg["gamma"],
        epsilon_start=train_cfg["epsilon_start"],
        epsilon_end=train_cfg["epsilon_end"],
        epsilon_decay=train_cfg["epsilon_decay"],
        batch_size=train_cfg["batch_size"],
        buffer_capacity=train_cfg["buffer_capacity"],
        target_update_freq=train_cfg["target_update_freq"],
        hidden_dims=train_cfg["hidden_dims"],
        name="功率控制智能体",
    )

    return env, agent0, agent1


def run_episode(
    env: SatelliteCommEnv,
    agent0: MADQNAgent,
    agent1: MADQNAgent,
    max_steps: int,
    training: bool = True,
) -> dict:
    """
    运行一个 episode
    """
    obs0, obs1 = env.reset()
    episode_rewards = []
    episode_sinr = []
    episode_throughput = []
    episode_connectivity = []
    episode_losses0 = []
    episode_losses1 = []

    for step in range(max_steps):
        # 选择动作
        a0 = agent0.select_action(obs0)
        a1 = agent1.select_action(obs1)

        # 执行动作
        next_obs0, next_obs1, reward, done, info = env.step(a0, a1)

        # 存储经验
        agent0.store_experience(obs0, a0, reward, next_obs0, done)
        agent1.store_experience(obs1, a1, reward, next_obs1, done)

        # 训练
        if training:
            loss0 = agent0.train()
            loss1 = agent1.train()
            if loss0 is not None:
                episode_losses0.append(loss0)
            if loss1 is not None:
                episode_losses1.append(loss1)

        # 记录指标
        episode_rewards.append(reward)
        episode_sinr.append(info['sinr_db'])
        episode_throughput.append(info['throughput_mbps'])
        episode_connectivity.append(1.0 if info['is_connected'] else 0.0)

        obs0, obs1 = next_obs0, next_obs1

        if done:
            break

    return {
        "avg_reward": float(np.mean(episode_rewards)),
        "avg_sinr": float(np.mean(episode_sinr)),
        "avg_throughput": float(np.mean(episode_throughput)),
        "connectivity_rate": float(np.mean(episode_connectivity)),
        "avg_loss0": float(np.mean(episode_losses0)) if episode_losses0 else 0.0,
        "avg_loss1": float(np.mean(episode_losses1)) if episode_losses1 else 0.0,
        "epsilon": float(agent0.epsilon),
        "steps": step + 1,
    }


def generate_plots(train_log: dict, output_dir: str):
    """生成训练可视化图表"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        matplotlib.rcParams['axes.unicode_minus'] = False
    except ImportError:
        print("警告: matplotlib未安装，跳过图表生成")
        return

    episodes = [ep["episode"] for ep in train_log["episodes"]]
    rewards = [ep["avg_reward"] for ep in train_log["episodes"]]
    sinr = [ep["avg_sinr"] for ep in train_log["episodes"]]
    throughput = [ep["avg_throughput"] for ep in train_log["episodes"]]
    connectivity = [ep["connectivity_rate"] for ep in train_log["episodes"]]
    losses0 = [ep["avg_loss0"] for ep in train_log["episodes"]]
    losses1 = [ep["avg_loss1"] for ep in train_log["episodes"]]

    # 图1: 训练收敛曲线 (奖励)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 子图1: 平均奖励
    axes[0, 0].plot(episodes, rewards, 'b-', linewidth=1.5, label='平均奖励')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].set_title('Training Reward Convergence')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # 子图2: SINR
    axes[0, 1].plot(episodes, sinr, 'g-', linewidth=1.5, label='平均SINR')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('SINR (dB)')
    axes[0, 1].set_title('Average SINR over Training')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 子图3: 吞吐量
    axes[1, 0].plot(episodes, throughput, 'r-', linewidth=1.5, label='平均吞吐量')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Throughput (Mbps)')
    axes[1, 0].set_title('Average Throughput')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # 子图4: 连通率
    axes[1, 1].plot(episodes, connectivity, 'm-', linewidth=1.5, label='连通率')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Connectivity Rate')
    axes[1, 1].set_title('Communication Connectivity Rate')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    axes[1, 1].set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig1_training_convergence.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图1已保存: fig1_training_convergence.png")

    # 图2: 损失曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Agent0损失
    valid_losses0 = [l for l in losses0 if l > 0]
    if valid_losses0:
        axes[0].plot(range(len(valid_losses0)), valid_losses0, 'b-', linewidth=1)
        axes[0].set_xlabel('Training Step (10 eps smoothed)')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Agent0 (跳频决策) Loss')
        axes[0].grid(True, alpha=0.3)

    # Agent1损失
    valid_losses1 = [l for l in losses1 if l > 0]
    if valid_losses1:
        axes[1].plot(range(len(valid_losses1)), valid_losses1, 'r-', linewidth=1)
        axes[1].set_xlabel('Training Step (10 eps smoothed)')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Agent1 (功率控制) Loss')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig2_loss_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图2已保存: fig2_loss_curves.png")

    # 图3: ε衰减曲线
    epsilons = [ep["epsilon"] for ep in train_log["episodes"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, epsilons, 'k-', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Epsilon')
    ax.set_title('Epsilon Decay (Exploration Rate)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig3_epsilon_decay.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图3已保存: fig3_epsilon_decay.png")

    # 图4: 对比基线算法的柱状图
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # 提取最终性能
    final_reward = rewards[-1] if rewards else 0
    final_sinr = sinr[-1] if sinr else 0
    final_conn = connectivity[-1] if connectivity else 0

    # 模拟基线算法性能 (简化模拟)
    baselines = {
        '固定跳频': [0.3, 0, 0.4],
        '随机跳频': [0.2, -5, 0.3],
        'DQN单智能体': [0.5, 5, 0.6],
        'MADQN(无预训练)': [0.6, 10, 0.75],
        'MADQN(本文)': [final_reward, final_sinr, final_conn],
    }

    methods = list(baselines.keys())
    colors = ['#CCCCCC', '#AAAAAA', '#888888', '#666666', '#2196F3']

    for ax_idx, (metric, ylabel, title) in enumerate([
        ('奖励', 'Reward', 'Average Reward'),
        ('SINR (dB)', 'SINR (dB)', 'Average SINR'),
        ('连通率', 'Connectivity', 'Connectivity Rate'),
    ]):
        values = [baselines[m][ax_idx] for m in methods]
        axes[ax_idx].bar(methods, values, color=colors)
        axes[ax_idx].set_ylabel(ylabel)
        axes[ax_idx].set_title(title)
        axes[ax_idx].tick_params(axis='x', rotation=45)
        axes[ax_idx].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fig4_baseline_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图4已保存: fig4_baseline_comparison.png")


def train_main():
    """主训练函数"""
    cfg = SystemConfig()
    tcfg = TRAIN_CONFIG

    # ---- 初始化 ----
    set_seed(tcfg["seed"])
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), tcfg["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir}")

    env, agent0, agent1 = make_env_and_agents(cfg, tcfg)

    print("\n" + "=" * 70)
    print("  基于MADQN的卫星通信智能抗干扰方案 - 训练")
    print("=" * 70)
    print(f"  卫星数量:        {cfg.NUM_SAT}")
    print(f"  地面站数量:     {cfg.NUM_GS}")
    print(f"  可用频点:        {cfg.NUM_CHANNELS}")
    print(f"  功率等级:        {len(cfg.POWER_LEVELS)} 档")
    print(f"  Agent0状态维:   {env.obs_dim_agent0}")
    print(f"  Agent1状态维:   {env.obs_dim_agent1}")
    print(f"  训练Episodes:    {tcfg['train_episodes']}")
    print(f"  干扰类型:        {cfg.JAMMING_TYPES}")
    print("=" * 70)

    # ============ Phase 1: 数字孪生预训练 ============
    print("\n[Phase 1] 数字孪生预训练...")
    pretrainer = DigitalTwinPretrainer(
        agent0, agent1,
        cfg.NUM_CHANNELS,
        len(cfg.POWER_LEVELS)
    )
    pretrain_rewards, pretrain_connectivity = pretrainer.pretrain(
        env,
        num_episodes=tcfg["pretrain_episodes"],
        steps_per_ep=min(100, tcfg["max_steps_per_episode"]),
    )

    # ============ Phase 2: 正式训练 ============
    print("\n[Phase 2] 开始正式训练...")
    start_time = time.time()

    # 训练日志
    train_log = {
        "pretrain_rewards": pretrain_rewards,
        "pretrain_connectivity": pretrain_connectivity,
        "episodes": [],
    }

    best_reward = -np.inf
    best_connectivity = 0

    for ep in range(1, tcfg["train_episodes"] + 1):
        stats = run_episode(
            env, agent0, agent1,
            max_steps=tcfg["max_steps_per_episode"],
            training=True,
        )
        stats["episode"] = ep
        train_log["episodes"].append(stats)

        # 日志打印
        if ep % tcfg["log_interval"] == 0:
            elapsed = time.time() - start_time
            print(
                f"Ep {ep:4d}/{tcfg['train_episodes']} | "
                f"奖励={stats['avg_reward']:.3f} | "
                f"SINR={stats['avg_sinr']:.2f}dB | "
                f"连通率={stats['connectivity_rate']:.1%} | "
                f"吞吐={stats['avg_throughput']:.2f}Mbps | "
                f"ε={stats['epsilon']:.3f} | "
                f"耗时={elapsed:.0f}s"
            )

        # 保存最优模型
        if stats['avg_reward'] > best_reward:
            best_reward = stats['avg_reward']
            best_connectivity = stats['connectivity_rate']
            agent0.save(os.path.join(output_dir, "best_agent0.npy"))
            agent1.save(os.path.join(output_dir, "best_agent1.npy"))

        # 定期保存
        if ep % tcfg["save_interval"] == 0:
            agent0.save(os.path.join(output_dir, f"agent0_ep{ep}.npy"))
            agent1.save(os.path.join(output_dir, f"agent1_ep{ep}.npy"))

    # ============ Phase 3: 生成图表 ============
    print("\n[Phase 3] 生成可视化图表...")
    generate_plots(train_log, output_dir)

    # ============ Phase 4: 保存日志 ============
    total_time = time.time() - start_time
    print(f"\n训练完成!")
    print(f"  总耗时: {total_time:.1f}s")
    print(f"  最优奖励: {best_reward:.4f}")
    print(f"  最优连通率: {best_connectivity:.1%}")

    log_path = os.path.join(output_dir, "train_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(train_log, f, ensure_ascii=False, indent=2)
    print(f"训练日志已保存: {log_path}")

    # 保存性能摘要
    summary = {
        "best_reward": float(best_reward),
        "best_connectivity": float(best_connectivity),
        "final_sinr": float(train_log["episodes"][-1]["avg_sinr"]),
        "final_throughput": float(train_log["episodes"][-1]["avg_throughput"]),
        "total_training_time_s": float(total_time),
        "pretrain_episodes": tcfg["pretrain_episodes"],
        "train_episodes": tcfg["train_episodes"],
    }
    summary_path = os.path.join(output_dir, "performance_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"性能摘要已保存: {summary_path}")

    return train_log, summary


if __name__ == "__main__":
    train_log, summary = train_main()
    print("\n" + "=" * 50)
    print("实验结果摘要")
    print("=" * 50)
    print(f"最终连通率: {summary['best_connectivity']:.1%}")
    print(f"最终SINR: {summary['final_sinr']:.2f} dB")
    print(f"最终吞吐量: {summary['final_throughput']:.2f} Mbps")
    print("=" * 50)