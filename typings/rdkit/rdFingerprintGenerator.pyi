from typing import Any

class Generator:
    def GetFingerprint(self, mol: Any) -> Any: ...


def GetMorganGenerator(radius: int = 2, fpSize: int = 2048) -> Generator: ...
