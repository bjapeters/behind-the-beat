"""Assemble a fresh working copy from the tracked source and asset bundles."""
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def assemble(destination):
    for name in ("Behind_the_Beat_Live", "training", "Mac_IMU_Setup"):
        with ZipFile(ROOT / (name + ".zip")) as bundle:
            bundle.extractall(destination)
    live = destination / "Behind_the_Beat_Live"
    with ZipFile(ROOT / "joint-runtime.zip") as runtime:
        for name in ("current.f32", "graph.f32", "joint_score.f32"):
            runtime.extract(name, live)
    for pattern in ("*.js", "*.maxpat"):
        for source in ROOT.glob(pattern):
            copy2(source, live)
    for name in ("train_joint.py", "train_predicted_decoder.py", "joint_metrics.json"):
        copy2(ROOT / name, destination)
    training = destination / "training"
    for name in ("train", "train_score", "paths", "original_plan", "validation_graph", "eval"):
        copy2(ROOT / (name + ".py"), training)
    for name in ("build_data.py", "evaluate.py"):
        copy2(ROOT / name, training / "groove-eval")
    sensors = destination / "Mac_IMU_Setup"
    for launcher in sensors.glob("*.command"):
        launcher.chmod(0o755)
    copy2(ROOT / "run.py", sensors / "sender")
    for name in ("ble", "menu", "osc", "protocol", "settings", "__init__"):
        copy2(ROOT / (name + ".py"), sensors / "sender/utils")


if __name__ == "__main__":
    target = ROOT / "instrument"
    if target.exists():
        raise SystemExit("Move the existing instrument folder before rebuilding.")
    with TemporaryDirectory(dir=ROOT) as temp:
        build = Path(temp) / "instrument"
        assemble(build)
        build.rename(target)
    print(target / "Behind_the_Beat_Live/Movement_Triangle.maxpat")
