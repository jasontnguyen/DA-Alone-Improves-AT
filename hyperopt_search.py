
import csv
import re
import subprocess
import sys
from pathlib import Path

from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

results_dir = Path("results/hyperopt")
results_dir.mkdir(parents=True, exist_ok=True)

space = {
    "prob_scale": hp.uniform("prob_scale", 0.5, 1.5),
    "mag_scale": hp.uniform("mag_scale", 0.5, 1.5),
}

trial_num = 0


def objective(params):
    global trial_num
    trial_num += 1

    prob = params["prob_scale"]
    mag = params["mag_scale"]

    print(f"\nStarting trial {trial_num}", flush=True)
    print(f"Probability: {prob:.4f}", flush=True)
    print(f"Magnitude: {mag:.4f}", flush=True)

    command = [
        sys.executable, "-u", "src/train.py",
        "-a", "paresnet",
        "--depth", "18",
        "--max_iter", "10",
        "--augmentation", "autoaugment",
        "--aa-prob-scale", str(prob),
        "--aa-mag-scale", str(mag),
        "--hyperopt-validation",
        "--epochs", "10",
        "--annealing", "5", "8",
    ]

    log_path = results_dir / f"trial_{trial_num}.log"

    with open(log_path, "w") as f:
        result = subprocess.run(
            command,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"Trial {trial_num} failed. Check {log_path}"
        )

    output = log_path.read_text()

    if "Hyperopt validation: 45000 training images, 5000 validation images" not in output:
        raise RuntimeError("Validation split not confirmed")

    matches = re.findall(
        r"\*\*\s+Acc@1:\s*[\d.]+\s*\|\s*"
        r"FGSM:\s*[\d.]+\s*\|\s*PGD:\s*([\d.]+)",
        output
    )

    if not matches:
        raise RuntimeError("PGD accuracy not found")

    pgd_accuracy = float(matches[-1])

    with open(results_dir / "trials.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            trial_num, prob, mag, pgd_accuracy
        ])

    print(
        f"Trial {trial_num} PGD: {pgd_accuracy:.2f}%",
        flush=True
    )

    return {
        "loss": -pgd_accuracy,
        "status": STATUS_OK
    }


csv_path = results_dir / "trials.csv"

if not csv_path.exists():
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "trial",
            "prob_scale",
            "mag_scale",
            "validation_pgd_accuracy"
        ])

trials = Trials()

best = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=5,
    trials=trials
)

print("\nBest hyperparameters:", best)
print(
    "Best validation PGD accuracy:",
    -min(t["result"]["loss"] for t in trials.trials)
)
