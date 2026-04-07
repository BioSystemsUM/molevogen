"""
Deployment utility helpers shared by reg_api.py.
All functions are standalone (no class state) to keep them easily testable.
"""

import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Conda helpers
# ---------------------------------------------------------------------------

def conda_executable() -> str:
    """Return the path to the conda executable, or raise FileNotFoundError."""
    conda = shutil.which("conda")
    if conda:
        return conda
    for candidate in [
        os.path.expanduser("~/miniconda3/bin/conda"),
        os.path.expanduser("~/anaconda3/bin/conda"),
        os.path.expanduser("~/conda/bin/conda"),
    ]:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "conda not found. Please install Miniconda/Anaconda and ensure "
        "'conda' is on your PATH."
    )


# ---------------------------------------------------------------------------
# predinhib environment
# ---------------------------------------------------------------------------

def ensure_predinhib_env(deployment_dir: Path) -> None:
    """Install the predinhib conda environment from predinhib_env.yml if not present."""
    conda = conda_executable()
    result = subprocess.run([conda, "env", "list"], capture_output=True, text=True)
    if "predinhib" in result.stdout:
        return  # already installed

    env_file = deployment_dir / "predinhib_env.yml"
    if not env_file.exists():
        raise FileNotFoundError(
            f"predinhib environment not found and environment file missing: {env_file}. "
            "Please run: conda env create -f predinhib_env.yml"
        )

    print("📦 predinhib conda environment not found — installing from predinhib_env.yml …")
    print("   This may take several minutes on the first run.")
    subprocess.run([conda, "env", "create", "-f", str(env_file)], check=True)
    print("✅ predinhib environment installed successfully.")


def find_predinhib_python() -> str:
    """Return the path to the predinhib Python interpreter."""
    for candidate in [
        os.path.expanduser("~/miniconda3/envs/predinhib/bin/python"),
        os.path.expanduser("~/anaconda3/envs/predinhib/bin/python"),
        os.path.expanduser("~/conda/envs/predinhib/bin/python"),
    ]:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "Could not find the predinhib Python interpreter after installation. "
        "Pass predinhib_python= explicitly or update config.py."
    )


# ---------------------------------------------------------------------------
# KPGT environment
# ---------------------------------------------------------------------------

KPGT_ROOT_CANDIDATES = [
    os.path.expanduser("~/predator/KPGT"),
    os.path.expanduser("~/KPGT"),
    "./KPGT",
]


def ensure_kpgt_env(deployment_dir: Path) -> None:
    """Install KPGT conda env, clone repo, and download pretrained weights if needed."""
    conda = conda_executable()

    # 1. Conda environment
    env_list = subprocess.run([conda, "env", "list"], capture_output=True, text=True).stdout
    if "KPGT" not in env_list:
        env_file = deployment_dir / "kpgt_env.yml"
        if not env_file.exists():
            raise FileNotFoundError(
                f"KPGT conda environment not found and environment file missing: {env_file}. "
                "Please run: conda env create -f kpgt_env.yml"
            )
        print("📦 KPGT conda environment not found — installing from kpgt_env.yml …")
        print("   This may take several minutes on the first run.")
        subprocess.run([conda, "env", "create", "-f", str(env_file)], check=True)
        print("✅ KPGT conda environment installed.")

    # 2. KPGT repository
    kpgt_candidates = [
        os.path.expanduser("~/predator/KPGT"),
        os.path.expanduser("~/KPGT"),
    ]
    if not any(Path(p).exists() for p in kpgt_candidates):
        if not shutil.which("git"):
            raise FileNotFoundError(
                "git not found. Please install git or clone KPGT manually:\n"
                "  git clone https://github.com/lihan97/KPGT.git ~/KPGT"
            )
        clone_target = os.path.expanduser("~/KPGT")
        print("📡 Cloning KPGT repository to ~/KPGT …")
        subprocess.run(["git", "clone", "https://github.com/lihan97/KPGT.git", clone_target], check=True)
        print("✅ KPGT repository cloned.")

    # 3. Pretrained model weights — download and extract if missing
    kpgt_root = next((p for p in kpgt_candidates if Path(p).exists()), None)
    if kpgt_root:
        model_path = Path(kpgt_root) / "models" / "pretrained" / "base" / "base.pth"
        if not model_path.exists():
            url = "https://figshare.com/ndownloader/files/35369662"
            print("⬇️  Downloading KPGT pretrained weights (~427 MB) …")
            downloader = shutil.which("wget") or shutil.which("curl")
            if downloader is None:
                raise FileNotFoundError(
                    "Neither wget nor curl found. Please download the pretrained weights manually:\n"
                    "  URL : https://figshare.com/s/d488f30c23946cf6898f\n"
                    f"  Unzip and place contents into: {Path(kpgt_root) / 'models'}"
                )
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
                zip_path = tmp.name
            try:
                if "wget" in downloader:
                    cmd = [downloader, "-q", "--show-progress", "-O", zip_path, url]
                else:
                    cmd = [downloader, "-L", "--progress-bar", "-o", zip_path, url]
                subprocess.run(cmd, check=True)
                models_dir = Path(kpgt_root) / "models"
                models_dir.mkdir(parents=True, exist_ok=True)
                print(f"📦 Extracting to {models_dir} …")
                with zipfile.ZipFile(zip_path) as zf:
                    zf.extractall(models_dir)
            finally:
                Path(zip_path).unlink(missing_ok=True)
            print("✅ KPGT pretrained weights downloaded and extracted.")


def find_kpgt_root() -> str:
    """Return the path to the KPGT installation directory."""
    for candidate in KPGT_ROOT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "Could not find KPGT installation. "
        "Pass kpgt_root= explicitly or update config.py."
    )


def find_kpgt_python() -> str:
    """Return the path to the KPGT conda env Python interpreter."""
    for candidate in [
        os.path.expanduser("~/miniconda3/envs/KPGT/bin/python"),
        os.path.expanduser("~/anaconda3/envs/KPGT/bin/python"),
        os.path.expanduser("~/conda/envs/KPGT/bin/python"),
    ]:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(
        "Could not find the KPGT Python interpreter. "
        "Pass kpgt_env_python= explicitly or update config.py."
    )


def find_kpgt_model(kpgt_root: str) -> str:
    """Return the path to the KPGT base pretrained model weights."""
    model_path = Path(kpgt_root) / "models" / "pretrained" / "base" / "base.pth"
    if model_path.exists():
        return str(model_path)
    raise FileNotFoundError(
        f"Could not find KPGT pretrained model at {model_path}. "
        "Pass kpgt_model_path= explicitly or update config.py."
    )
