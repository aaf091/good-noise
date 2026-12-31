"""Runtime compatibility shims for good-noise.

Import this BEFORE speechbrain/whisper so model fetching works across the
dependency versions found in the wild. Keeping the fixes here means we never
patch site-packages, so a deployment can pin whatever it likes and still run.

Shim 1 - huggingface_hub removed the `use_auth_token` kwarg (renamed to
`token`). SpeechBrain <=1.0.3 still passes it, so every pretrained-model fetch
dies with TypeError before a single sample is processed. We translate the
kwarg instead of pinning either package.

Shim 2 - torchaudio installed as a CPU build alongside a CUDA torch has no
working audio backend, which makes SpeechBrain's loaders fail. good-noise reads
audio with soundfile anyway, so we only need to stop the backend probe from
exploding.
"""

from __future__ import annotations

import sys
import warnings

_APPLIED = False


def _patch_hf_auth_token() -> bool:
    """Translate the removed `use_auth_token` kwarg into `token`."""
    try:
        import huggingface_hub as hf
    except ImportError:
        return False

    import inspect

    try:
        params = inspect.signature(hf.hf_hub_download).parameters
    except (TypeError, ValueError):
        return False

    if "use_auth_token" in params:
        return False  # old hub, nothing to do

    original = hf.hf_hub_download

    try:
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:  # pragma: no cover - very old hub
        EntryNotFoundError = ()

    def _shimmed(*args, **kwargs):
        if "use_auth_token" in kwargs:
            legacy = kwargs.pop("use_auth_token")
            # False/None mean "anonymous" in the old API; only forward a real token.
            if legacy not in (False, None) and "token" not in kwargs:
                kwargs["token"] = legacy
        try:
            return original(*args, **kwargs)
        except EntryNotFoundError as exc:
            # SpeechBrain probes for an OPTIONAL `custom.py` in every pretrained
            # repo and expects a missing file to surface as ValueError (see
            # speechbrain/inference/interfaces.py `except ValueError`). Newer hubs
            # raise RemoteEntryNotFoundError, an OSError subclass, which sails past
            # that handler and kills the load. Translate only this case, and only
            # for SpeechBrain: transformers also probes for optional files, such as
            # adapter_config.json, and treats a ValueError as fatal.
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if caller.split(".")[0] != "speechbrain":
                raise
            raise ValueError(f"entry not found: {exc}") from exc

    _shimmed.__wrapped__ = original
    hf.hf_hub_download = _shimmed

    # SpeechBrain imports the symbol directly in some versions.
    try:
        from speechbrain.utils import fetching as _fetching

        if getattr(_fetching, "huggingface_hub", None) is not None:
            _fetching.huggingface_hub.hf_hub_download = _shimmed
    except Exception:
        pass

    return True


def _quiet_torchaudio_backend_probe() -> None:
    warnings.filterwarnings(
        "ignore", message=".*torchaudio backend.*", category=UserWarning
    )
    warnings.filterwarnings("ignore", message=".*pynvml.*", category=FutureWarning)


def apply() -> dict:
    """Apply all shims once. Returns a dict describing what was patched."""
    global _APPLIED
    if _APPLIED:
        return {"already_applied": True}

    report = {
        "hf_use_auth_token_shim": _patch_hf_auth_token(),
    }
    _quiet_torchaudio_backend_probe()
    _APPLIED = True
    return report


# Applying on import is deliberate: any module that imports compat wants the
# environment fixed, and the shims are idempotent and side-effect free.
apply()
