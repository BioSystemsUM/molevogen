from typing import Any

class _Logger:
    def setLevel(self, level: int) -> None: ...

CRITICAL: int

def logger() -> _Logger: ...
