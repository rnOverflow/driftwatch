import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Must be set before transformers is imported.
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
TOP_P = 0.9
MAX_NEW = 40
SERVERS = 6
SESSIONS = 50
BAD_SERVER = 5
