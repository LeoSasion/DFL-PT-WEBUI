"""Parallel TAE CLI, reusing the ME WebUI training and DFL merger framework."""
from argparse import ArgumentParser
import json
from pathlib import Path


def parser():
    root = ArgumentParser(description="TAEQI2.1: frozen encoder, optional decoder training, PyTorch LIAE")
    sub = root.add_subparsers(dest="command", required=True)
    train = sub.add_parser("web-train", aliases=["train"])
    train.add_argument("--src", "--training-data-src-dir", required=True)
    train.add_argument("--dst", "--training-data-dst-dir", required=True)
    train.add_argument("--model", "--model-dir", required=True, help="Dedicated model instance directory")
    train.add_argument("--name", help="Model name (default TAE); required when initializing from a parent")
    train.add_argument("--vae-weights", help="Pinned TAEQI2.1 safetensors path; defaults to bundled pretrained asset")
    from me_backend.cli_options import config_options
    config_options(train)
    train.add_argument("--resolution", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--device", default="cuda")
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--steps", type=int, default=0, help="Updates this invocation; 0 uses time/target bound")
    train.add_argument("--target-iterations", type=int, default=0)
    train.add_argument("--max-minutes", type=float, default=60)
    train.add_argument("--stop-at-utc", help="Fixed ISO 8601 deadline with timezone; includes preparation on resumed runs")
    saves = train.add_mutually_exclusive_group()
    saves.add_argument("--save-every", type=int, help="Override hourly checkpoint saves with an iteration interval")
    saves.add_argument("--save-interval-minutes", type=int, help="Checkpoint interval in minutes (1..1440, default 60)")
    train.add_argument("--backup-every", type=int, help="Backup interval in updates; defaults to each periodic save")
    train.add_argument("--backup-keep", type=int, default=3, help="Automatic generations to keep (2..32)")
    train.add_argument("--preview-every", type=int, default=100)
    startup = train.add_mutually_exclusive_group()
    startup.add_argument("--resume", action="store_true")
    startup.add_argument("--initialize-from", help="Stopped TAE pretraining model directory for a new identity model")
    train.add_argument("--initialize-sha256", help="Expected parent tae.pt SHA256 from inspect-pretraining")
    train.add_argument("--reset-data-state", action="store_true")
    train.add_argument("--pretraining", action="store_true", help="Use one common SRC/DST pool, with deterministic 5 percent source-group holdout")
    train.add_argument("--debug-samples", action="store_true")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("checkpoint")
    parent = sub.add_parser("inspect-pretraining", help="Verify a stopped pretraining model without loading its dataset")
    parent.add_argument("--model", "--model-dir", required=True)
    parent.add_argument("--vae-weights")
    tune = sub.add_parser("tune", help="Benchmark a stopped identity checkpoint in memory only")
    for option in ("model", "src", "dst"):
        tune.add_argument("--" + option, required=True)
    tune.add_argument("--device", default="cuda:0")
    tune.add_argument("--vae-weights")
    tune.add_argument("--checkpoint-sha256")
    tune.add_argument("--steps", type=int, default=8)
    tune.add_argument("--timeout-seconds", type=int, default=600)
    evaluate = sub.add_parser("evaluate", help="Evaluate a stopped TAE model on fixed probes without training")
    evaluate.add_argument("--model", "--model-dir", required=True)
    evaluate.add_argument("--evaluation-root", required=True, help="Isolated evaluation directory for this model key")
    evaluate.add_argument("--model-key", help="Optional expected TAE evaluation key")
    manifest = evaluate.add_mutually_exclusive_group(required=True)
    manifest.add_argument("--create-manifest", action="store_true")
    manifest.add_argument("--manifest", help="Existing fixed TAE manifest in this evaluation directory")
    evaluate.add_argument("--src")
    evaluate.add_argument("--dst")
    evaluate.add_argument("--pretraining-holdout", action="store_true", help="Use only the recorded validation split")
    evaluate.add_argument("--deep-metrics", action="store_true", help="Use locally verified LPIPS and SFace assets")
    evaluate.add_argument("--pool", help="Relocated pretraining pool for --pretraining-holdout")
    evaluate.add_argument("--vae-weights")
    evaluate.add_argument("--checkpoint-sha256")
    evaluate.add_argument("--result-file", help="New JSON job receipt outside the model, inputs and evaluation directory")
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--timeout-seconds", type=int, default=120)
    for command in ("list-backups", "restore-backup", "recover-save"):
        backup = sub.add_parser(command)
        backup.add_argument("--model", "--model-dir", required=True)
        if command == "recover-save":
            backup.add_argument("--expected-journal")
        if command == "restore-backup":
            backup.add_argument("--backup-id", required=True)
    retain = sub.add_parser("retain-evaluation")
    retain.add_argument("--model", required=True)
    retain.add_argument("--snapshot-id", required=True)
    retain.add_argument("--checkpoint-sha256", required=True)
    validate = sub.add_parser("validate-data")
    validate.add_argument("--src", required=True)
    validate.add_argument("--dst", required=True)
    config_options(validate)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    from core.torch_runtime_switch import assert_runtime_available
    assert_runtime_available(Path(__file__).resolve().parents[2])
    if args.command in {"web-train", "train"}:
        import torch
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        from tae.train import train_web
        train_web(args)
    elif args.command == "inspect":
        from tae.checkpoint import read_checkpoint
        value = read_checkpoint(args.checkpoint)
        print(json.dumps({key: value[key] for key in ("format", "version", "config", "iteration", "vae_weights", "vae_sha256", "vae_contract", "architecture")}, indent=2))
    elif args.command == "inspect-pretraining":
        from tae.engine import TAEEngine
        print(json.dumps(TAEEngine.inspect_pretraining(args.model, weights=args.vae_weights), ensure_ascii=False),
              flush=True)
    elif args.command == "tune":
        import torch
        from tae.tuning import tune
        torch.set_num_threads(4)
        print(json.dumps(tune(args)), flush=True)
    elif args.command == "evaluate":
        from tae.evaluation import run_evaluation
        print(json.dumps(run_evaluation(args), ensure_ascii=False), flush=True)
    elif args.command == "retain-evaluation":
        from me_backend.checkpoint_backup import retain_evaluation
        print(json.dumps(retain_evaluation(args.model, args.snapshot_id, args.checkpoint_sha256)), flush=True)
    elif args.command == "recover-save":
        from me_backend.checkpoint_publication import recover_save
        print(json.dumps(recover_save(args.model, "TAE", expected_journal=args.expected_journal)), flush=True)
    elif args.command in {"list-backups", "restore-backup"}:
        from me_backend.checkpoint_backup import list_backups, restore_backup
        if args.command == "list-backups":
            result = {"model": str(Path(args.model).resolve()),
                      "backups": list_backups(args.model, verify=True, family="TAE")}
        else:
            result = restore_backup(args.model, args.backup_id, family="TAE")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    else:
        from tae.config import TrainConfig
        from tae.data import build_pair
        from me_backend.web_bridge import load_config_options
        with build_pair(args.src, args.dst, TrainConfig.from_dict(load_config_options(args)), 0) as pair:
            print(json.dumps({side: {"count": len(data.paths), "fingerprint": data.fingerprint,
                "source_groups": len(data.groups)} for side, data in (("src", pair.source_data), ("dst", pair.destination_data))}, indent=2))


if __name__ == "__main__":
    main()
