"""
================================================================================
文件名: monitor.py
功能: 训练进度可视化监控 —— 扫描 outputs/seed_*/progress.csv 实时进度
用法:
    python monitor.py           # 打印进度表
    python monitor.py --plot    # 额外生成实时奖励曲线图 outputs/monitor_curves.png
================================================================================
"""

import os
import sys
import glob
import csv


def read_progress(csv_path: str) -> list:
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bar(pct: float, width: int = 24) -> str:
    filled = int(pct * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def main():
    outputs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    dirs = sorted(glob.glob(os.path.join(outputs_dir, "seed_*")))
    if not dirs:
        print("outputs/ 下没有 seed_* 目录")
        return

    print(f"{'实验':<22s} {'进度':<32s} {'奖励':>7s} {'连通率':>8s} {'ε':>7s} {'耗时':>8s}")
    print("-" * 92)

    all_curves = {}
    for d in dirs:
        name = os.path.basename(d)
        csv_path = os.path.join(d, "progress.csv")
        done = os.path.exists(os.path.join(d, "performance_summary.json"))
        if not os.path.exists(csv_path):
            status = "已完成(旧版无progress)" if done else "等待/旧版格式"
            print(f"{name:<22s} {status}")
            continue

        rows = read_progress(csv_path)
        if not rows:
            print(f"{name:<22s} 进度文件为空")
            continue
        last = rows[-1]
        ep, total = int(last["episode"]), int(last["total_episodes"])
        pct = ep / total
        tag = " ✓完成" if done else ""
        print(
            f"{name:<22s} {bar(pct)} {ep:>4d}/{total}{tag} "
            f"{float(last['avg_reward']):>7.3f} "
            f"{float(last['connectivity_rate']):>7.1%} "
            f"{float(last['epsilon']):>7.3f} "
            f"{float(last['elapsed_s']):>7.0f}s"
        )
        all_curves[name] = ([int(r["episode"]) for r in rows],
                            [float(r["avg_reward"]) for r in rows])

    if "--plot" in sys.argv and all_curves:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        matplotlib.rcParams['axes.unicode_minus'] = False
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, (eps, rewards) in all_curves.items():
            ax.plot(eps, rewards, linewidth=1.2, label=name)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Avg Reward')
        ax.set_title('Training Progress (live)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        path = os.path.join(outputs_dir, 'monitor_curves.png')
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        print(f"\n实时曲线图: {path}")


if __name__ == "__main__":
    main()
