from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    mode: str = "demo"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""

    @classmethod
    def from_env(cls, data_dir=None):
        mode = os.getenv("CARE_MODE", "demo").lower()
        if mode not in {"demo", "llm"}:
            raise ValueError("CARE_MODE must be demo or llm")
        return cls(
            data_dir=Path(data_dir or os.getenv("CARE_DATA_DIR", ROOT / "runtime")),
            mode=mode,
            llm_base_url=os.getenv("LLM_BASE_URL", "").rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").rstrip("/"),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", ""),
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
        )

    @property
    def llm_configured(self):
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)

    @property
    def embedding_config(self):
        if not (self.embedding_base_url and self.embedding_model):
            return None
        return {"base_url": self.embedding_base_url, "api_key": self.embedding_api_key,
                "model": self.embedding_model}
