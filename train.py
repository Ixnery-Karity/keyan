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
    # v4: 300→600。v3中ε到ep150才降至0.05, 利用阶段只剩一半,
    # MADQN(0.415)未收敛到启发式水平(0.461); 翻倍轮数保证充分利用
    "train_episodes": 600,          # 正式训练轮数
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
    # v3: 0.995→0.9999。ε按训练步衰减(每ep约200步), 0.995下第3个ep就降到0.05,
    # 探索过早停止导致跨种子方差大; 0.9999下ε在约第150ep(全程一半)降到0.05
    "epsilon_decay": 0.9999,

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


def heuristic_actions(env, prev_a1: int) -> tuple:
    """启发式策略: 选干扰最小频点 + 按SINR余量调功率"""
    a0 = int(np.argmin(env.current_interference))
    a1 = prev_a1
    margin = env.snr_history[-1] - env.cfg.SINR_THRESHOLD_DB
    if margin > 10.0:
        a1 = max(0, a1 - 1)
    elif margin < 3.0:
        a1 = min(len(env.cfg.POWER_LEVELS) - 1, a1 + 1)
    return a0, a1


def run_policy_episode(env, policy: str, max_steps: int, agent0=None, agent1=None) -> dict:
    """
    用指定策略跑一个评估episode (不训练)

    policy: "fixed" 固定频点+最大功率 | "random" 随机 |
            "heuristic" 启发式 | "madqn" 训练好的智能体贪婪策略
    """
    obs0, obs1 = env.reset()
    rewards, sinrs, conns, thrpts = [], [], [], []
    a1_prev = len(env.cfg.POWER_LEVELS) // 2

    if policy == "madqn":
        eps0, eps1 = agent0.epsilon, agent1.epsilon
        agent0.epsilon = agent1.epsilon = 0.0  # 纯贪婪评估

    for _ in range(max_steps):
        if policy == "fixed":
            a0, a1 = 0, len(env.cfg.POWER_LEVELS) - 1
        elif policy == "random":
            a0 = random.randint(0, env.cfg.NUM_CHANNELS - 1)
            a1 = random.randint(0, len(env.cfg.POWER_LEVELS) - 1)
        elif policy == "heuristic":
            a0, a1 = heuristic_actions(env, a1_prev)
            a1_prev = a1
        else:  # madqn
            a0 = agent0.select_action(obs0)
            a1 = agent1.select_action(obs1)

        obs0, obs1, r, done, info = env.step(a0, a1)
        rewards.append(r)
        sinrs.append(info['sinr_db'])
        conns.append(1.0 if info['is_connected'] else 0.0)
        thrpts.append(info['throughput_mbps'])
        if done:
            break

    if policy == "madqn":
        agent0.epsilon, agent1.epsilon = eps0, eps1

    return {
        "avg_reward": float(np.mean(rewards)),
        "avg_sinr": float(np.mean(sinrs)),
        "connectivity_rate": float(np.mean(conns)),
        "avg_throughput": float(np.mean(thrpts)),
    }


def evaluate_baselines(cfg, agent0, agent1, max_steps: int, eval_seeds=(101, 102, 103, 104, 105)) -> dict:
    """
    在相同的评估种子集上真实运行各基线策略 (替代原先硬编码的虚构数据)

    Returns:
        {policy_name: {"avg_reward": [...], "avg_sinr": [...], ...}}
    """
    policies = {
        "固定策略": "fixed",
        "随机策略": "random",
        "启发式": "heuristic",
        "MADQN(本文)": "madqn",
    }
    results = {name: {"avg_reward": [], "avg_sinr": [], "connectivity_rate": [], "avg_throughput": []}
               for name in policies}

    for seed in eval_seeds:
        for name, pol in policies.items():
            env = SatelliteCommEnv(cfg, seed=seed)
            stats = run_policy_episode(env, pol, max_steps, agent0, agent1)
            for k in results[name]:
                results[name][k].append(stats[k])

    print("\n===== 基线对比评估 (5个评估种子取均值) =====")
    for name in policies:
        r = results[name]
        print(f"  {name:12s} | 奖励={np.mean(r['avg_reward']):.3f} | "
              f"SINR={np.mean(r['avg_sinr']):.2f}dB | "
              f"连通率={np.mean(r['connectivity_rate']):.1%} | "
              f"吞吐={np.mean(r['avg_throughput']):.2f}Mbps")
    return results


def generate_plots(train_log: dict, output_dir: str, eval_results: dict = None):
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

    # 图4: 基线对比柱状图 (真实评估数据, 含标准差误差棒)
    if eval_results:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        methods = list(eval_results.keys())
        colors = ['#CCCCCC', '#AAAAAA', '#888888', '#2196F3'][:len(methods)]

        for ax_idx, (key, ylabel, title) in enumerate([
            ('avg_reward', 'Reward', 'Average Reward'),
            ('avg_sinr', 'SINR (dB)', 'Average SINR'),
            ('connectivity_rate', 'Connectivity', 'Connectivity Rate'),
        ]):
            means = [np.mean(eval_results[m][key]) for m in methods]
            stds = [np.std(eval_results[m][key]) for m in methods]
            axes[ax_idx].bar(methods, means, yerr=stds, capsize=4, color=colors)
            axes[ax_idx].set_ylabel(ylabel)
            axes[ax_idx].set_title(title)
            axes[ax_idx].tick_params(axis='x', rotation=45)
            axes[ax_idx].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fig4_baseline_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"图4已保存: fig4_baseline_comparison.png (真实评估数据)")


class FixedActionAgent:
    """单智能体消融用: 功率固定档位的哑智能体 (不学习)"""

    def __init__(self, action: int):
        self.action = action
        self.epsilon = 0.0

    def select_action(self, obs):
        return self.action

    def store_experience(self, *args, **kwargs):
        pass

    def train(self):
        return None

    def save(self, path):
        pass

    def load(self, path):
        pass


def train_main(seed: int = None, mode: str = "full"):
    """主训练函数

    Args:
        seed: 可选，覆盖默认随机种子
        mode: "full" 完整方法 | "nopretrain" 消融-无预训练 |
              "single" 消融-单智能体(仅跳频, 功率固定最大档)
        实验数据输出到 outputs/seed_{seed}[_{mode}]/
    """
    cfg = SystemConfig()
    tcfg = dict(TRAIN_CONFIG)
    if seed is not None:
        tcfg["seed"] = seed
    if mode == "nopretrain":
        tcfg["pretrain_episodes"] = 0

    # ---- 初始化 ----
    set_seed(tcfg["seed"])
    dir_name = f"seed_{tcfg['seed']}" + ("" if mode == "full" else f"_{mode}")
    output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        tcfg["output_dir"],
        dir_name,
    )
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出目录: {output_dir} (模式: {mode})")

    env, agent0, agent1 = make_env_and_agents(cfg, tcfg)
    if mode == "single":
        agent1 = FixedActionAgent(len(cfg.POWER_LEVELS) - 1)  # 功率固定最大档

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

    # ============ Phase 1: 启发式演示预训练 ============
    if tcfg["pretrain_episodes"] > 0:
        print("\n[Phase 1] 启发式演示预训练...")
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
    else:
        print("\n[Phase 1] 跳过预训练 (消融模式)")
        pretrain_rewards, pretrain_connectivity = [], []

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

        # 日志打印 + 实时进度文件 (供 monitor.py 监控)
        if ep % tcfg["log_interval"] == 0:
            elapsed = time.time() - start_time
            print(
                f"Ep {ep:4d}/{tcfg['train_episodes']} | "
                f"奖励={stats['avg_reward']:.3f} | "
                f"SINR={stats['avg_sinr']:.2f}dB | "
                f"连通率={stats['connectivity_rate']:.1%} | "
                f"吞吐={stats['avg_throughput']:.2f}Mbps | "
                f"ε={stats['epsilon']:.3f} | "
                f"耗时={elapsed:.0f}s",
                flush=True,
            )
            progress_path = os.path.join(output_dir, "progress.csv")
            write_header = not os.path.exists(progress_path)
            with open(progress_path, "a", encoding="utf-8") as pf:
                if write_header:
                    pf.write("episode,total_episodes,avg_reward,avg_sinr,connectivity_rate,avg_throughput,epsilon,elapsed_s\n")
                pf.write(f"{ep},{tcfg['train_episodes']},{stats['avg_reward']:.4f},"
                         f"{stats['avg_sinr']:.2f},{stats['connectivity_rate']:.4f},"
                         f"{stats['avg_throughput']:.2f},{stats['epsilon']:.4f},{elapsed:.0f}\n")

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

    # ============ Phase 3: 基线评估 + 生成图表 ============
    print("\n[Phase 3] 加载最优模型并进行基线对比评估...")
    agent0.load(os.path.join(output_dir, "best_agent0.npy"))
    agent1.load(os.path.join(output_dir, "best_agent1.npy"))
    eval_results = evaluate_baselines(cfg, agent0, agent1, tcfg["max_steps_per_episode"])

    eval_path = os.path.join(output_dir, "baseline_evaluation.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, ensure_ascii=False, indent=2)
    print(f"基线评估结果已保存: {eval_path}")

    print("\n生成可视化图表...")
    generate_plots(train_log, output_dir, eval_results)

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
    cli_seed = int(sys.argv[1]) if len(sys.argv) > 1 else None
    cli_mode = sys.argv[2] if len(sys.argv) > 2 else "full"
    train_log, summary = train_main(seed=cli_seed, mode=cli_mode)
    print("\n" + "=" * 50)
    print("实验结果摘要")
    print("=" * 50)
    print(f"最终连通率: {summary['best_connectivity']:.1%}")
    print(f"最终SINR: {summary['final_sinr']:.2f} dB")
    print(f"最终吞吐量: {summary['final_throughput']:.2f} Mbps")
    print("=" * 50)