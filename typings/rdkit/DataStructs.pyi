from typing import Any, Sequence, List

def TanimotoSimilarity(fp1: Any, fp2: Any) -> float: ...

# Compute Tanimoto similarities between `fp` and each fingerprint in `fps`.
# If `returnVector` is True some RDKit variants may return a vector-like object;
# we type as a list of floats for simplicity.
def BulkTanimotoSimilarity(fp: Any, fps: Sequence[Any], returnVector: bool = False) -> List[float]: ...
