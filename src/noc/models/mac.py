import math


def predict_mac(allele_counts_per_locus, max_noc: int | None = None) -> int:
    """MAC = ceil(max allele count / 2). Giới hạn trên theo max_noc nếu cung cấp."""
    counts = [int(c) for c in allele_counts_per_locus]
    if not counts:
        return 1
    max_alleles = max(counts)
    if max_alleles <= 0:
        return 1
    pred = math.ceil(max_alleles / 2)
    if max_noc is not None:
        pred = min(pred, int(max_noc))
    return int(max(1, pred))
