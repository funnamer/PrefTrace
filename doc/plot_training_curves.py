"""Render the documented SFT, GRPO and Beacon runs from archived metrics."""

import argparse
import json
from pathlib import Path
import re
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "trace/deepseek_flash_single_index_20261205_121604_j551hk"
SFT = RUN / "sft_qwen3_1.7b_24576_e1/adapter/trainer_state.json"
# 归档目录曾误标型号，保留对原始日志路径的兼容。
legacy_sft = RUN / "sft_qwen3_4b_instruct2507_24576_e1/adapter/trainer_state.json"
if not SFT.exists() and legacy_sft.exists():
    SFT = legacy_sft
GRPO = RUN / "grpo_lora40_full_GnZIuf/logs/20261205_174259_csT3PF/train.log"
BEACON = RUN / "beacon_lora40/logs/20261206_015220_XbrexJ/train.log"
STEP = re.compile(r"\bstep:(\d+) - global_seqlen")
METRIC = re.compile(r" - ([\w/.-]+):([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
BLUE, TEAL, ORANGE, INK = "#1d53a3", "#087b70", "#a54617", "#1a263a"
WINDOW = 10
CHECKPOINT_QUESTIONS = 20
CHECKPOINT_ROLLOUTS_PER_QUESTION = 16
CHECKPOINT_MODELS = {"基座": "Base", "LoRA 20": "LoRA 20", "LoRA 40": "LoRA 40", "LoRA 70": "LoRA 70"}


def load_rl(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = STEP.search(line)
            if match is None:
                continue
            step = int(match[1])
            if step in rows:
                raise ValueError(f"Duplicate step {step} in {path}")
            rows[step] = {name: float(value) for name, value in METRIC.findall(line)}
    if sorted(rows) != list(range(1, 150)):
        raise ValueError(f"Expected a completed 149-step training attempt in {path}")
    return rows


def trailing_mean(values):
    return [
        fmean(values[max(0, end - WINDOW):end])
        for end in range(1, len(values) + 1)
    ]


def smooth(axis, steps, values, color, label):
    axis.plot(steps, values, color=color, alpha=0.28, linewidth=1, label=f"{label}, per step")
    axis.plot(steps, trailing_mean(values), color=color, linewidth=2.1, label=f"{label}, trailing mean")


def checkpoints(axis, steps):
    for step in steps:
        axis.axvline(step, color=INK, linewidth=0.8, linestyle=":", alpha=0.55)


def title(fig, heading, subtitle):
    height = fig.get_figheight()
    fig.suptitle(
        heading, x=0.075, y=1 - 0.15 / height,
        ha="left", va="top", color=INK, fontsize=19, fontweight="bold",
    )
    fig.text(0.075, 1 - 0.50 / height, subtitle, va="top", color="#475569", fontsize=10)
    fig.tight_layout(rect=(0.055, 0.055, 0.98, 1 - 0.75 / height), pad=0.8)


def save(fig, output, filename):
    fig.savefig(output / filename, dpi=170, facecolor="white")
    plt.close(fig)


def plot_sft(output):
    state = json.loads(SFT.read_text(encoding="utf-8"))
    rows = [row for row in state["log_history"] if "loss" in row]
    steps = [row["step"] for row in rows]
    if steps != list(range(1, 71)):
        raise ValueError(f"Expected all 70 SFT steps in {SFT}")
    fig, (loss, lr) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, height_ratios=[2, 1])
    smooth(loss, steps, [row["loss"] for row in rows], BLUE, "Training loss")
    aggregate = state["log_history"][-1]["train_loss"]
    loss.axhline(aggregate, color=TEAL, linestyle="--", linewidth=1.1, label=f"Run mean {aggregate:.3f}")
    loss.set_ylabel("Training loss")
    loss.legend(loc="upper right")
    lr.plot(steps, [row["learning_rate"] * 1e5 for row in rows], color=TEAL, linewidth=2)
    lr.set(xlabel="Optimizer step", ylabel="LR (×10⁻⁵)", xlim=(1, 71))
    for axis in (loss, lr):
        checkpoints(axis, (20, 40, 60, 70))
    title(fig, "SFT optimization", "278 trajectories · 1 epoch · dotted lines mark saved checkpoints")
    save(fig, output, "sft-training.png")


def plot_validation(output, report):
    total = CHECKPOINT_QUESTIONS * CHECKPOINT_ROLLOUTS_PER_QUESTION
    rows = {}
    for line in report.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 9 or cells[0] not in CHECKPOINT_MODELS:
            continue
        model = cells[0]
        matches = [re.fullmatch(rf"(\d+)/{total}", cell) for cell in cells[3:5]]
        if model in rows or not all(matches):
            raise ValueError(f"{report}: expected one summary row with /{total} counts for {model}")
        product, strict = (int(match[1]) for match in matches)
        mixed = int(cells[7])
        if not (0 <= strict <= product <= total and 0 <= mixed <= CHECKPOINT_QUESTIONS):
            raise ValueError(f"{report}: invalid counts for {model}")
        rows[model] = (product, strict, mixed)
    if rows.keys() != CHECKPOINT_MODELS.keys():
        raise ValueError(f"{report}: missing checkpoint summary rows")
    product, strict, mixed = zip(*(rows[model] for model in CHECKPOINT_MODELS), strict=True)
    labels = list(CHECKPOINT_MODELS.values())
    x = range(len(labels))
    fig, (rates, groups) = plt.subplots(1, 2, figsize=(10, 4.6), width_ratios=[1.4, 1])
    for values, offset, color, label in (
        (product, -0.18, BLUE, "Product-correct"),
        (strict, 0.18, TEAL, "Strict-correct"),
    ):
        bars = rates.bar([i + offset for i in x], values, 0.34, color=color, label=label)
        rates.bar_label(bars, padding=3, fontsize=9)
    rates.set(ylim=(0, total), ylabel=f"Correct rollouts / {total}")
    rates.legend(loc="upper left")
    bars = groups.bar(x, mixed, 0.54, color=[TEAL, TEAL, ORANGE, TEAL])
    groups.bar_label(bars, padding=3, fontsize=10)
    groups.set(ylim=(0, CHECKPOINT_QUESTIONS + 2), yticks=range(0, CHECKPOINT_QUESTIONS + 1, 5),
               ylabel=f"Mixed strict-outcome groups / {CHECKPOINT_QUESTIONS}")
    for axis in (rates, groups):
        axis.set_xticks(list(x), labels)
    title(fig, "SFT checkpoint selection",
          f"{CHECKPOINT_QUESTIONS} questions × {CHECKPOINT_ROLLOUTS_PER_QUESTION} rollouts per question")
    save(fig, output, "sft-checkpoint-pilot.png")


def plot_grpo(output, grpo):
    steps = sorted(grpo)
    fig, axis = plt.subplots(figsize=(9, 4.5))
    minimum = [grpo[step]["critic/rewards/min"] for step in steps]
    maximum = [grpo[step]["critic/rewards/max"] for step in steps]
    axis.fill_between(steps, minimum, maximum, color=BLUE, alpha=0.09, label="Batch min–max")
    smooth(axis, steps, [grpo[step]["critic/rewards/mean"] for step in steps], BLUE, "Mean reward")
    checkpoints(axis, (35, 70, 105, 149))
    axis.set(xlabel="Optimizer step", ylabel="Trajectory reward", xlim=(1, 151))
    axis.legend(loc="lower left", ncols=3, fontsize=8.5)
    title(fig, "GRPO trajectory reward", "298 training prompts · 16 rollouts per update · dotted lines mark checkpoints")
    save(fig, output, "grpo-reward.png")


def plot_beacon(output, grpo, beacon):
    steps = sorted(beacon)
    fig, ((global_axis, memory), (product, counts)) = plt.subplots(2, 2, figsize=(11, 7.8), sharex=True)
    smooth(global_axis, steps, [grpo[step]["critic/rewards/mean"] for step in steps], BLUE, "GRPO")
    smooth(global_axis, steps, [beacon[step]["critic/rewards/mean"] for step in steps], ORANGE, "Beacon")
    global_axis.set(title="Global trajectory reward", ylabel="Mean reward")
    global_axis.legend(loc="lower left", fontsize=8, ncols=2)
    for axis, phase, color in ((memory, "memory", TEAL), (product, "product", ORANGE)):
        prefix = f"beacon/{phase}"
        low = [beacon[step][f"{prefix}/min_shaped_reward"] for step in steps]
        high = [beacon[step][f"{prefix}/max_shaped_reward"] for step in steps]
        axis.fill_between(steps, low, high, color=color, alpha=0.12, label="Batch min–max")
        values = [beacon[step][f"{prefix}/mean_shaped_reward"] for step in steps]
        smooth(axis, steps, values, color, "Shaped reward")
        axis.set(title=f"{phase.capitalize()}-phase reward", ylabel="Shaped reward", ylim=(-0.04, 1.05))
        axis.legend(loc="lower left", fontsize=8)
        for key, linestyle, label in (
            ("eligible_rollouts", "-", "eligible"),
            ("zero_rollouts", ":", "zero reward"),
        ):
            counts.plot(
                steps, [beacon[step][f"{prefix}/{key}"] for step in steps],
                color=color, linestyle=linestyle, linewidth=1.15, label=f"{phase.capitalize()} {label}",
            )
    counts.set(title="Phase coverage", ylabel="Rollouts / 16", yticks=(0, 4, 8, 12, 16), ylim=(-0.8, 17))
    counts.legend(loc="center left", fontsize=8, ncols=2)
    for axis in (global_axis, memory, product, counts):
        checkpoints(axis, (70, 149))
        axis.set_xlim(1, 151)
    for axis in (product, counts):
        axis.set_xlabel("Optimizer step")
    title(fig, "Beacon phase credit", "Global trajectory reward and local phase signals logged by the completed runs")
    save(fig, output, "beacon-credit.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "doc/figures")
    parser.add_argument("--checkpoint-report", type=Path,
                        help="Render only the SFT checkpoint chart from a 20-question × 16-rollout summary table.")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e3e9f2",
        "grid.linewidth": 0.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "legend.frameon": False,
    })
    if args.checkpoint_report:
        plot_validation(output, args.checkpoint_report)
        return
    grpo, beacon = load_rl(GRPO), load_rl(BEACON)
    plot_sft(output)
    plot_grpo(output, grpo)
    plot_beacon(output, grpo, beacon)


if __name__ == "__main__":
    main()
