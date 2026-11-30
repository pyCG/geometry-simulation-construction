def hms(sec: float) -> str:
    """Computing time as 0h00m00s, the form of every result of the thesis."""
    sec = int(round(sec))
    return "%dh%02dm%02ds" % (sec // 3600, sec % 3600 // 60, sec % 60)
