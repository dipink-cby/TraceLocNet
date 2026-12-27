"""二阶段多采样点自动串联训练与测试脚本（默认依次运行 5 -> 10 -> 15 -> 20 -> 25）。

默认从 pretrained/Trace_{n}_Best.pt 读取对应采样点的一阶段权重。

用法示例（在 Loc_fin 根目录运行）：
    python run_samples.py
    python run_samples.py --samples 10 15 20 25 --data ./dataset
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=int, nargs="+", default=[5, 10, 15, 20, 25],
        help="按顺序运行的采样点数列表，默认: 5 10 15 20 25",
    )
    parser.add_argument(
        "--stage1-pattern", default="pretrained/Trace_{n}_Best.pt",
        help="一阶段权重路径模板（{n} 替换为采样点数），默认: pretrained/Trace_{n}_Best.pt",
    )
    parser.add_argument(
        "--data", "--data-root", type=Path, default=PROJECT_DIR / "dataset",
        help="数据集根目录，默认: dataset/",
    )
    parser.add_argument(
        "--results-root", type=Path, default=PROJECT_DIR / "results",
        help="结果根目录，默认: results/",
    )
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    parser.add_argument("--epochs", type=int, help="可选，覆盖 train.py 默认训练轮数")
    parser.add_argument("--batch-size", type=int, help="可选，覆盖 train.py 默认批大小")
    parser.add_argument("--num-workers", type=int, help="可选，覆盖默认 DataLoader 进程数")
    parser.add_argument("--skip-test", action="store_true", help="仅训练，不自动运行 test.py")
    return parser.parse_args()


def resolve_stage1_path(pattern, sample_num):
    path = Path(pattern.format(n=sample_num)).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path.resolve()


def run_command(cmd, label):
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] >>> 开始 {label}", flush=True)
    print("命令:", " ".join(str(part) for part in cmd), flush=True)
    started = time.perf_counter()
    subprocess.run([str(part) for part in cmd], cwd=str(PROJECT_DIR), check=True)
    elapsed_min = (time.perf_counter() - started) / 60.0
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] <<< 完成 {label}（耗时 {elapsed_min:.1f} 分钟）", flush=True)


def print_final_summary(samples, results_root):
    print("\n================ 多采样点二阶段测试结果汇总 ================", flush=True)
    for n in samples:
        out_dir = results_root / f"loc_dpm_{n}"
        summaries = sorted(out_dir.glob("*_summary.json"))
        if not summaries:
            continue
        with summaries[-1].open(encoding="utf-8") as file:
            s = json.load(file)
        print(
            f"  N={n:2d} | Mean={s['mean_px']:.3f}px, Median={s['median_px']:.3f}px, "
            f"P90={s['p90_px']:.3f}px, S@5px={s['s5px_pct']:.2f}%, "
            f"S@10px={s['s10px_pct']:.2f}%, S@20px={s['s20px_pct']:.2f}%",
            flush=True,
        )


def main():
    args = parse_args()
    data_root = args.data.expanduser().resolve()
    results_root = args.results_root.expanduser().resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    train_script = PROJECT_DIR / "train.py"
    test_script = PROJECT_DIR / "test.py"

    # 启动前一次性检查所有待跑采样点对应的一阶段权重是否存在
    stage1_map = {}
    missing = []
    for n in args.samples:
        ckpt = resolve_stage1_path(args.stage1_pattern, n)
        stage1_map[n] = ckpt
        if not ckpt.is_file():
            missing.append(str(ckpt))
    if missing:
        raise FileNotFoundError("以下一阶段权重文件不存在，请先检查路径:\n  " + "\n  ".join(missing))

    print(f"计划依次运行二阶段采样点列表: {args.samples} | 数据集: {data_root}", flush=True)
    for n in args.samples:
        out_dir = results_root / f"loc_dpm_{n}"
        best_ckpt = out_dir / "Best_Checkpoint.pt"
        best_model = out_dir / "Best_Model.pt"

        if best_ckpt.is_file() or best_model.is_file():
            print(f"\n[跳过训练] 已检测到 {out_dir} 下的最佳权重，直接进入后续步骤。", flush=True)
        else:
            if out_dir.exists() and any(out_dir.iterdir()):
                raise FileExistsError(f"{out_dir} 非空但缺少最佳权重，请先清理残留目录。")
            train_cmd = [
                sys.executable, train_script,
                "--stage1-checkpoint", stage1_map[n],
                "--data", data_root,
                "--out-dir", out_dir,
                "--device", args.device,
            ]
            if args.epochs is not None:
                train_cmd += ["--epochs", str(args.epochs)]
            if args.batch_size is not None:
                train_cmd += ["--batch-size", str(args.batch_size)]
            if args.num_workers is not None:
                train_cmd += ["--num-workers", str(args.num_workers)]
            run_command(train_cmd, f"二阶段 {n}点训练")

        if not args.skip_test:
            existing_summaries = sorted(out_dir.glob("*_summary.json"))
            if existing_summaries:
                print(f"[跳过测试] {out_dir} 下已有测试汇总: {existing_summaries[-1].name}", flush=True)
            else:
                test_cmd = [
                    sys.executable, test_script,
                    "--run-dir", out_dir,
                    "--data", data_root,
                    "--device", args.device,
                ]
                if args.num_workers is not None:
                    test_cmd += ["--num-workers", str(args.num_workers)]
                run_command(test_cmd, f"二阶段 {n}点测试")

    if not args.skip_test:
        print_final_summary(args.samples, results_root)
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] 全部采样点 {args.samples} 二阶段流程已完成。", flush=True)


if __name__ == "__main__":
    main()