"""Warning shown whenever a model or descriptor format from before the public release is used."""
from __future__ import annotations

import warnings


class LegacyModelWarning(FutureWarning):
    """A pre-release (deprecated) model or descriptor format is in use.

    Inference still runs and gives the same results as the code the model was
    trained with, but this support will be removed in a future version.
    Retrain the model with the current tomographia to stop using it.
    Silence it with ``warnings.simplefilter("ignore", LegacyModelWarning)``.
    """


def warn_legacy(what: str, replacement: str, stacklevel: int = 3) -> None:
    warnings.warn(
        f"{what} uses a pre-release tomographIA format, which is deprecated. "
        f"Inference is allowed and reproduces the results of the code it was trained with, "
        f"but this support will be removed in a future version: {replacement}.",
        LegacyModelWarning, stacklevel=stacklevel)
