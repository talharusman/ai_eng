"""
Prepare a fresh Google Colab machine. Run from a notebook with:  %run colab_setup.py

Installs the packages, starts Ollama, downloads the model, builds the index.
"""

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sh(command):
    print(f"$ {command}")
    subprocess.run(command, shell=True, check=True)


def ollama_up():
    try:
        urllib.request.urlopen("http://127.0.0.1:11434", timeout=2)
        return True
    except OSError:
        return False


has_gpu = shutil.which("nvidia-smi") is not None
os.environ.setdefault("OLLAMA_MODEL", "qwen3:8b" if has_gpu else "qwen3:1.7b")
os.environ["PYTHONPATH"] = str(ROOT / "src")
os.environ["TQDM_DISABLE"] = "1"
if not has_gpu:
    print("WARNING: no GPU. Use Runtime > Change runtime type > T4 GPU, then run again.")

print("[1/4] Python packages")
sh(f'{sys.executable} -m pip install -q "mcp>=2.0.0" chromadb ollama sentence-transformers pytest pytest-asyncio')

print("[2/4] Ollama server")
if not shutil.which("ollama"):
    sh("apt-get -qq update && apt-get -qq install -y zstd pciutils")
    sh("curl -fsSL https://ollama.com/install.sh | sh")
if not ollama_up():
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(60):
        if ollama_up():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama did not start")

print(f"[3/4] Download the model {os.environ['OLLAMA_MODEL']}")
sh(f"ollama pull {os.environ['OLLAMA_MODEL']}")

print("[4/4] Build the search index")
sh(f"cd {ROOT} && {sys.executable} -m server.indexer")
print("\nSetup finished.")
