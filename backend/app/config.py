from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    host: str
    port: int
    openrouter_api_key: str
    fast_model: str
    planner_model: str
    default_block_minutes: int
    default_reflection_minutes: int
    hpc_ssh_host: str
    hpc_remote_dir: str

    @property
    def db_path(self) -> Path:
        return self.data_dir / "planner.db"

    @property
    def mirror_dir(self) -> Path:
        return self.data_dir / "data"


def get_settings() -> Settings:
    raw_dir = os.environ.get("FOCUSGRAPH_DATA_DIR", "~/.adhd-planner")
    data_dir = Path(os.path.expanduser(raw_dir)).resolve()
    return Settings(
        data_dir=data_dir,
        host=os.environ.get("FOCUSGRAPH_HOST", "127.0.0.1"),
        port=int(os.environ.get("FOCUSGRAPH_PORT", "7420")),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
        fast_model=os.environ.get("OPENROUTER_FAST_MODEL", "google/gemini-2.5-flash").strip(),
        planner_model=os.environ.get("OPENROUTER_PLANNER_MODEL", "anthropic/claude-sonnet-4.5").strip(),
        default_block_minutes=int(os.environ.get("FOCUS_BLOCK_MINUTES", "90")),
        default_reflection_minutes=int(os.environ.get("REFLECTION_MINUTES", "10")),
        hpc_ssh_host=os.environ.get("HPC_SSH_HOST", "").strip(),
        hpc_remote_dir=os.environ.get("HPC_REMOTE_DIR", "~/.adhd-planner").strip(),
    )
