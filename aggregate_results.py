"""
================================================================================
文件名: aggregate_results.py
功能: 汇总 outputs/seed_*/ 下的多种子实验结果，生成论文用均值±标准差表格与图
用法: python aggregate_results.py
================================================================================
"""

import os
import re
import json
import glob
import numpy as np


def load_all_seeds(outputs_dir: str, ablation: bool = False) -> dict:
    """读取 seed_*/ 目录数据

    ablation=False: 只取纯种子目录 seed_N (主方法多种子汇总)
    ablation=True:  只取消融目录 seed_N_<mode>
    """
    runs = {}
    for d in sorted(glob.glob(os.path.join(outputs_dir, "seed_*"))):
        name = os.path.basename(d)
        is_pure = re.fullmatch(r"seed_\d+", name) is not None
        if ablation == is_pure:
            continue
        seed = name.replace("seed_", "")
        eval_path = os.path.join(d, "baseline_evaluation.json")
        summary_path = os.path.join(d, "performance_summary.json")
        if not (os.path.exists(eval_path) and os.path.exists(summary_path)):
            print(f"跳过 {d} (数据不完整)")
            continue
        with open(eval_path, encoding="utf-8") as f:
            evaluation = json.load(f)
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        runs[seed] = {"evaluation": evaluation, "summary": summary}
    return runs


def aggregate(runs: dict) -> dict:
    """
    跨种子汇总: 每个策略每个指标先取该种子内评估均值，再跨种子求均值±标准差
    """
    policies = list(next(iter(runs.values()))["evaluation"].keys())
    metrics = ["avg_reward", "avg_sinr", "connectivity_rate", "avg_throughput"]

    agg = {}
    for pol in policies:
        agg[pol] = {}
        for m in metrics:
            per_seed_means = [np.mean(r["evaluation"][pol][m]) for r in runs.values()]
            agg[pol][m] = {
                "mean": float(np.mean(per_seed_means)),
                "std": float(np.std(per_seed_means)),
                "per_seed": [float(v) for v in per_seed_means],
            }
    return agg


def print_table(agg: dict, num_seeds: int):
    print(f"\n===== 多种子汇总结果 ({num_seeds} 个训练种子, 均值±标准差) =====")
    header = f"{'策略':<14s} {'奖励':>16s} {'SINR(dB)':>16s} {'连通率':>14s} {'吞吐(Mbps)':>16s}"
    print(header)
    print("-" * len(header))
    for pol, d in agg.items():
        print(
            f"{pol:<14s} "
            f"{d['avg_reward']['mean']:.3f}±{d['avg_reward']['std']:.3f}    "
            f"{d['avg_sinr']['mean']:6.2f}±{d['avg_sinr']['std']:.2f}    "
            f"{d['connectivity_rate']['mean']:.1%}±{d['connectivity_rate']['std']:.1%}  "
            f"{d['avg_throughput']['mean']:7.1f}±{d['avg_throughput']['std']:.1f}"
        )


def plot_aggregate(agg: dict, outputs_dir: str):
    """生成跨种子对比柱状图 (论文主图)"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        matplotlib.rcParams['axes.unicode_minus'] = False
    except ImportError:
        print("matplotlib 未安装，跳过绘图")
        return

    methods = list(agg.keys())
    colors = ['#CCCCCC', '#AAAAAA', '#888888', '#2196F3'][:len(methods)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax_idx, (key, ylabel, title) in enumerate([
        ('avg_reward', 'Reward', 'Average Reward'),
        ('avg_sinr', 'SINR (dB)', 'Average SINR'),
        ('connectivity_rate', 'Connectivity', 'Connectivity Rate'),
    ]):
        means = [agg[m][key]['mean'] for m in methods]
        stds = [agg[m][key]['std'] for m in methods]
        axes[ax_idx].bar(methods, means, yerr=stds, capsize=4, color=colors)
        axes[ax_idx].set_ylabel(ylabel)
        axes[ax_idx].set_title(title)
        axes[ax_idx].tick_params(axis='x', rotation=45)
        axes[ax_idx].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(outputs_dir, 'aggregate_baseline_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n汇总对比图已保存: {path}")


def print_ablation(runs: dict, ablation_runs: dict):
    """消融对比: 完整方法 vs 无预训练 vs 单智能体 (取 MADQN 策略的评估结果)"""
    if not ablation_runs:
        return None
    print("\n===== 消融实验对比 (MADQN评估指标) =====")
    rows = {}
    full_reward = [np.mean(r["evaluation"]["MADQN(本文)"]["avg_reward"]) for r in runs.values()]
    rows["完整方法(多种子)"] = {
        "avg_reward": float(np.mean(full_reward)),
        "connectivity_rate": float(np.mean(
            [np.mean(r["evaluation"]["MADQN(本文)"]["connectivity_rate"]) for r in runs.values()])),
        "best_reward": float(np.mean([r["summary"]["best_reward"] for r in runs.values()])),
    }
    for name, r in ablation_runs.items():
        ev = r["evaluation"]["MADQN(本文)"]
        rows[name] = {
            "avg_reward": float(np.mean(ev["avg_reward"])),
            "connectivity_rate": float(np.mean(ev["connectivity_rate"])),
            "best_reward": float(r["summary"]["best_reward"]),
        }
    for name, d in rows.items():
        print(f"  {name:20s} | 评估奖励={d['avg_reward']:.3f} | "
              f"连通率={d['connectivity_rate']:.1%} | 训练最优奖励={d['best_reward']:.3f}")
    return rows


def main():
    outputs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    runs = load_all_seeds(outputs_dir, ablation=False)
    if not runs:
        print("未找到任何 seed_*/ 实验数据，请先运行 python train.py <seed>")
        return

    print(f"已加载 {len(runs)} 个主实验种子: {', '.join(runs.keys())}")
    agg = aggregate(runs)
    print_table(agg, len(runs))
    plot_aggregate(agg, outputs_dir)

    ablation_runs = load_all_seeds(outputs_dir, ablation=True)
    if ablation_runs:
        print(f"已加载 {len(ablation_runs)} 个消融实验: {', '.join(ablation_runs.keys())}")
    ablation = print_ablation(runs, ablation_runs)

    out_path = os.path.join(outputs_dir, "aggregate_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"num_seeds": len(runs), "seeds": list(runs.keys()),
                   "aggregate": agg, "ablation": ablation},
                  f, ensure_ascii=False, indent=2)
    print(f"汇总数据已保存: {out_path}")


if __name__ == "__main__":
    main()
