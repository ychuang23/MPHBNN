"""Command-line interface. Heavy dependencies are imported only when requested."""

import argparse
from pathlib import Path

from . import BAYES_SEED, EVIDENCE_LR, FAN_IN_DIVISOR, __version__
from .data import read_training
from .demo import generate_demo
from .evaluate import evaluate


def parser():
    cli = argparse.ArgumentParser(prog="stressbench", description="Flow stress modelling and evaluation")
    cli.add_argument("--version", action="version", version=__version__)
    sub = cli.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Create and evaluate a fictional seven-condition example")
    test = sub.add_parser("evaluate", help="Compare seven models and optionally verify a reference")
    train = sub.add_parser("train", help="Fit the neural baselines and export numeric weights")
    bayes = sub.add_parser("bayes", help="Fit a Laplace posterior and export held-out predictions")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"), help="New example directory")
    for command in (test, train, bayes):
        command.add_argument("--input", required=True, type=Path, help="Directory of input files")
    for command in (demo, train):
        command.add_argument("--seed", type=int, default=42)
    bayes.add_argument("--seed", type=int, default=BAYES_SEED,
                       help="Seed for MAP fitting and posterior draws (default: %(default)s)")
    for command in (demo, test):
        command.add_argument("--plots", action="store_true", help="Render comparisons with Matplotlib")
    test.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    test.add_argument("--reference", type=Path, help="Check model summaries against this CSV")
    test.add_argument("--limits", type=Path, help="CSV of per-condition MPHBNN MAE and RMSE limits")
    test.add_argument("--limit-scope", choices=("case", "mean"), default="case",
                      help="Check both limits per condition (default) or across equal-weight means")
    test.add_argument("--networks", type=Path, help="Override the input networks.npz")
    test.add_argument("--cases", type=Path, help="Override the input cases.csv")
    for command in (train, bayes):
        command.add_argument("--out", required=True, type=Path, help="New output file")
        command.add_argument("--device", default="cpu")
        command.add_argument("--batch-size", type=int, default=256)
        command.add_argument("--cuda-graphs", action="store_true",
                             help="Replay captured updates on a CUDA device")
    train.add_argument("--epochs", type=int, default=25000, help="Epochs per stage")
    train.add_argument("--rho", type=float, default=1e-4, help="Low-fidelity loss multiplier")
    bayes.add_argument("--features", type=Path, required=True, help="Checkpoint with frozen low-fidelity network")
    bayes.add_argument("--epochs", type=int, default=25000)
    bayes.add_argument("--burn-in", type=int, default=10000)
    bayes.add_argument("--frequency", type=int, default=50)
    bayes.add_argument("--hypersteps", type=int, default=50)
    bayes.add_argument("--samples", type=int, default=128, help="Shared posterior draws for all queries")
    bayes.add_argument("--inference", choices=("sampled", "kfac"), default="sampled",
                       help="Sampled or analytic KFAC posterior predictions")
    prior = bayes.add_mutually_exclusive_group()
    prior.add_argument("--prior-precision", type=float,
                       help="Optional common initial precision, optimized per parameter tensor")
    prior.add_argument("--prior-fan-in-divisor", type=float, metavar="D",
                       help=f"Initialize each precision as layer input size / D (default D: {FAN_IN_DIVISOR})")
    bayes.add_argument("--evidence-lr", type=float, default=EVIDENCE_LR,
                       help="Initial Adam rate for log prior precisions (default: %(default)s)")
    bayes.add_argument("--evidence-lr-min", type=float, default=EVIDENCE_LR,
                       help="End rate, no larger than the initial rate (default: %(default)s)")
    bayes.add_argument("--cached-evidence", action=argparse.BooleanOptionalAction, default=True,
                       help="Reuse KFAC spectra on CPU within each evidence update (default: on)")
    bayes.add_argument("--cpu-posterior", action=argparse.BooleanOptionalAction, default=True,
                       help="Rebuild final KFAC in training file order and predict on CPU (default: on)")
    bayes.add_argument("--run-info", type=Path, metavar="FILE",
                       help="Write settings and training selection to a new JSON file")
    return cli


def run(args):
    if args.command == "demo":
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError("Demo directory is not empty. Choose a new --out folder.")
        print("Synthetic example only. Random baselines and a proxy mean do not measure model quality.")
        inputs = args.out / "input"
        generate_demo(inputs, args.seed)
        evaluate(inputs, args.out / "results", plots=args.plots)
    elif args.command == "evaluate":
        evaluate(args.input, args.out, reference=args.reference, plots=args.plots,
                 cases_path=args.cases, weights_path=args.networks, limits=args.limits,
                 limit_scope=args.limit_scope)
    else:
        if args.out.exists():
            raise ValueError(f"Refusing to replace {args.out}. Choose a new --out file.")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.cuda_graphs and not args.device.startswith("cuda"):
            raise ValueError("--cuda-graphs requires --device cuda")
        settings = dict(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                        device=args.device, cuda_graphs=args.cuda_graphs)
        if args.command == "train":
            from .train import train_networks
            low = read_training(args.input / "low.csv")
            high = read_training(args.input / "high.csv")
            history = train_networks(low, high, args.out, rho=args.rho, **settings)
            for name, losses in history.items():
                print(f"{name} final training loss: {losses[-1]:.6g}")
        else:
            from .bayesian import export_predictions
            export_predictions(args.input / "high.csv", args.input / "query.csv",
                               args.features, args.out, burn_in=args.burn_in,
                               frequency=args.frequency, hypersteps=args.hypersteps,
                               samples=args.samples, inference=args.inference,
                               prior_precision=args.prior_precision,
                               prior_fan_in_divisor=args.prior_fan_in_divisor,
                               cached_evidence=args.cached_evidence, run_info=args.run_info,
                               cpu_posterior=args.cpu_posterior,
                               evidence_lr=args.evidence_lr, evidence_lr_min=args.evidence_lr_min,
                               **settings)
    print(f"Output: {args.out}")


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        run(args)
    except ImportError as exc:
        cli.error(f"{exc}. See README.md and docs/training.md for optional dependencies.")
    except (OSError, ValueError, FloatingPointError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
