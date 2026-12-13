from collections import Counter

MIN_FLAGGED = 6


def diagnose(signals: set[str], flagged_servers: list[int]) -> str:
    """Name the likely fault. flagged_servers has one entry per flagged record."""
    if "odd_script" in signals:
        return "corrupt"
    if len(flagged_servers) >= MIN_FLAGGED:
        _, top = Counter(flagged_servers).most_common(1)[0]
        if 2 * top >= len(flagged_servers):
            return "misroute"
    if "top_shortfall" in signals:
        return "top_drop"
    return "unknown"
