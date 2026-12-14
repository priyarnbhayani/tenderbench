from __future__ import annotations
from pathlib import Path
import hashlib
import json
from typing import Any

class DiskCache:
    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode('utf-8')).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding='utf-8'))

    def set(self, key: str, value: Any) -> Path:
        path = self._path(key)
        path.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
        return path
