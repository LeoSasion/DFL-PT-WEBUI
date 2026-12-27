"""Only for run-isolated. Synthetic CPU codec and initialized tensors, no training."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
assert root.parent.name.startswith("dflsn-webui-tests-")
assert Path(os.environ["DFLSN_ISOLATED_TEST_ROOT"]).resolve() == root.parent
sys.path.insert(0, str(root / "tools" / "tests"))
from test_tae_checkpoint_backup import BackupCodec, cli, model
from me_backend import checkpoint_publication as publication

# The inventory checks a codec identifier. Only the isolated test interpreter
# substitutes a tiny test codec for that identifier, never the real weights.
BackupCodec.weight_sha256 = sys.argv[1]
sys.modules["tae.vae"] = SimpleNamespace(TAEQI21Codec=lambda *args, **kwargs: BackupCodec())
project = root / "workspace" / "model"
if sys.argv[2] == "interrupt":
    directory = project / "interrupted"
    directory.mkdir(parents=True)
    checkpoint = directory / "me.pt"
    def crash_after_weight(source, target):
        os.replace(source, target)
        os._exit(53)
    publication._replace = crash_after_weight
    metadata = dict(model_class="ME", modelClass="ME", checkpoint="me.pt", name=directory.name,
                    version=1, format="me-pytorch", iteration=12, config={})
    publication.publish_checkpoint(checkpoint, lambda file: file.write_bytes(b"synthetic weights"),
                                   metadata, publication.generation(checkpoint))
elif sys.argv[2] == "fixture":
    directory = project / "evaluated"
    directory.mkdir(exist_ok=True)
    model(directory, int(sys.argv[3]))
else:
    assert sys.argv[2] in {"retain-evaluation", "restore-backup", "list-backups"}
    assert Path(sys.argv[sys.argv.index("--model")+1]).resolve() == project / "evaluated"
    cli.main(sys.argv[2:])
