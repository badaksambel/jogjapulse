"""Calendar of the device panel: delivery-batch days and panel regimes (no Spark dependency).

The source data arrive in daily batches that start at 07:00 WIB (00:00 UTC), so the size of the device
panel changes at 07:00, not at local midnight (validation/panel_regimes.py shows this on the released
files). Counts are therefore comparable within a batch day, 07:00-06:59 WIB, and a daily total used for
normalisation should be taken over that window.

Regimes are the three stretches between the documented changes of the provider's application panel
(1 January and 16 February 2022). Smaller discontinuities inside a regime are listed by
validation/panel_regimes.py.
"""
import pandas as pd

BATCH_START_HOUR = 7  # WIB; 00:00 UTC
PERIOD = ("2021-12-01", "2022-04-30")
REGIME_STARTS = ("2021-12-01", "2022-01-01", "2022-02-16")  # batch days on which a regime begins
REGIME_LABELS = ("1 Dec-31 Dec", "1 Jan-15 Feb", "16 Feb-30 Apr")
# Batch days that contain all 24 hours of the collection period: the batch day before 1 December holds
# only 00:00-06:59 of 1 December, and that of 30 April lacks 00:00-06:59 of 1 May.
COMPLETE_BATCH_DAYS = ("2021-12-01", "2022-04-29")


def batch_day(date, hour):
    """Batch day of (date, hour) columns in WIB: hours before 07:00 belong to the previous day's batch."""
    return pd.to_datetime(date) - pd.to_timedelta((hour < BATCH_START_HOUR).astype(int), unit="D")


def regime(day):
    """Regime number (1-3) of a batch day."""
    day = pd.to_datetime(day)
    starts = pd.to_datetime(list(REGIME_STARTS))
    return sum((day >= s).astype(int) for s in starts)
