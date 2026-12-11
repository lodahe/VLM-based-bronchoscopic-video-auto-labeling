"""Where things live. See the "Data layout" section of the README.

On Colab the project root is the Google Drive folder mounted at /content/drive/MyDrive/VLM,
and anything read many times (source images, the resized image set) is staged on local disk
under /content, because reading thousands of small files through the Drive mount can stall.
Elsewhere, set VLM_ROOT (and optionally VLM_WORK) or pass --project-root / --work.
"""
import os
from pathlib import Path

COLAB_DRIVE_ROOT = Path("/content/drive/MyDrive/VLM")


def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def mount_drive():
    """Mount Google Drive on Colab; a no-op elsewhere."""
    if in_colab() and not (COLAB_DRIVE_ROOT.parent).is_dir():
        from google.colab import drive
        drive.mount("/content/drive")


def project_root(override=None):
    if override:
        return Path(override)
    if in_colab():
        return COLAB_DRIVE_ROOT
    return Path(os.environ.get("VLM_ROOT", "E:/VLM"))


def work_dir(root, override=None):
    """Local scratch for staging sources and resized images."""
    if override:
        return Path(override)
    if in_colab():
        return Path("/content/frame_cache")
    return Path(os.environ.get("VLM_WORK", str(Path(root) / "tmp_frame_cache")))


def bronchoscopy_data(root):
    return Path(root) / "data/bronchoscopy"


def dataset_dir(root, version):
    return bronchoscopy_data(root) / "processed" / version


def run_dir(root, run_name):
    return Path(root) / "runs" / run_name
