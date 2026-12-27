"""

一阶段多采样点自动串联训练与测试脚本（默认依次运行 5 -> 10 -> 15 -> 20 -> 25）。

"""

import argparse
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
        "--config", type=Path, default=PROJECT_DIR / "configs" / "default.json",
        help="基础 JSON 配置文件路径，默认 configs/default.json",
    )
    parser.add_argument(
        "--results-root", type=Path, default=PROJECT_DIR / "results",
        help="结果根目录，默认 results/",
    )
    parser.add_argument(
        "--skip-test", action="store_true",
        help="仅训练，不在每组完成后自动调用 test.py",
    )
    return parser.parse_args()


def run_command(cmd, label):
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] >>> 开始 {label}", flush=True)
    print("命令:", " ".join(str(part) for part in cmd), flush=True)
    started = time.perf_counter()
    subprocess.run([str(part) for part in cmd], cwd=str(PROJECT_DIR), check=True)
    elapsed_min = (time.perf_counter() - started) / 60.0
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] <<< 完成 {label}（耗时 {elapsed_min:.1f} 分钟）", flush=True)


def main():
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    train_script = PROJECT_DIR / "train.py"
    test_script = PROJECT_DIR / "test.py"
    results_root = args.results_root.expanduser().resolve()
    results_root.mkdir(parents=True, exist_ok=True)

    print(f"计划依次运行一阶段采样点列表: {args.samples} | 配置文件: {config_path}", flush=True)

    for sample_num in args.samples:
        out_dir = results_root / f"trace_dpm_{sample_num}"
        best_ckpt = out_dir / "best_model.pt"

        if best_ckpt.is_file():
            print(f"\n[跳过训练] 已检测到 {best_ckpt}，直接进入后续步骤。", flush=True)
        else:
            if out_dir.exists() and any(out_dir.iterdir()):
                raise FileExistsError(f"{out_dir} 非空但缺少 best_model.pt，请先清理残留目录。")
            run_command(
                [sys.executable, train_script, "--config", config_path, "--sample-num", str(sample_num), "--out-dir", out_dir],
                f"{sample_num}点训练",
            )

        if not args.skip_test:
            existing_tests = sorted(out_dir.glob("test_direction_*"))
            if existing_tests:
                print(f"[跳过测试] {out_dir} 下已有测试结果目录: {existing_tests[-1].name}", flush=True)
            else:
                run_command([sys.executable, test_script, "--checkpoint", best_ckpt], f"{sample_num}点测试")

    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] 全部采样点 {args.samples} 训练与测试已完成。", flush=True)


if __name__ == "__main__":
    main()