"""Resolve EasyColor capture families and per-sequence calibration."""
from pathlib import Path
import os

CFG = Path(__file__).resolve().parents[1] / "cfg"
DEFAULT_ROOT = Path("/media") / Path.home().name / "T7/SLAM_DATASET"
DATA_ROOT = Path(os.environ.get("SVBA_DATA_ROOT", DEFAULT_ROOT)).expanduser().resolve() / "EasyColor-Dataset"

# Sequence groups documented by EasyColor/config/livo2_{1,2}.yaml.
FASTLIVO2_PROFILES = {
    **dict.fromkeys(("Retail_Street", "CBD_Building_01", "Bright_Screen_Wall"), 1),
    **dict.fromkeys(("HKU_Landmark", "HKU_Centennial_Garden", "HKU_Main_Building",
                     "Main_Building", "HKU_Cultural_Center_01", "HKU_Cultural_Center_02",
                     "HKU_Lecture_Center_01", "HKU_Lecture_Center_02",
                     "CBD_Building_02", "CBD_Building_03"), 2),
}


def mounted_path(path):
    """Some sequences are on the second T7 mount on the training machine."""
    path = Path(path)
    base = DEFAULT_ROOT
    if not path.exists() and base in path.parents:
        alternate = (base.parent.parent / "T71" / base.name) / path.relative_to(base)
        if alternate.exists():
            return alternate
    return path


def capture_root(dataset, supplied):
    if supplied is not None:
        return Path(supplied)
    if dataset.lower() == "oxfordspires":
        return mounted_path(DATA_ROOT.parent / "OxfordSpires")
    if dataset.lower() == "replica":
        return mounted_path(DATA_ROOT.parent / "Replica")
    if dataset.lower() == "kitti":
        return mounted_path(DATA_ROOT / "Kitti")
    return mounted_path(DATA_ROOT / ("fastlivo2" if dataset.lower() == "fastlivo2" else "r3lio"))


def calibration_path(source, supplied=None, dataset="EasyColor"):
    if supplied is not None:
        return Path(supplied).resolve()
    source = Path(source)
    if dataset.lower() == "oxfordspires" or (source/"oxford_spires.json").is_file():
        return source / "calibration.yaml"
    if dataset.lower() == "kitti" or source.parent.name.lower() == "kitti":
        if source.name == "07":
            return CFG / "easycolor_kitti_07.yaml"
        raise ValueError(f"No registered EasyColor KITTI calibration for {source.name}; supply --calibration")
    if dataset.lower() == "fastlivo2" or source.parent.name.lower() == "fastlivo2":
        profile = FASTLIVO2_PROFILES.get(source.name)
        if profile is None:
            raise ValueError(f"No EasyColor FAST-LIVO2 calibration for {source.name}; supply --calibration")
        return CFG / f"easycolor_livo2_{profile}.yaml"
    return CFG / "easycolor_r3lio_calibration.yaml"
