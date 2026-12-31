"""Import this BEFORE anything imports unsloth / datasets.

Some unsloth versions import `datasets.features._torchcodec` at import time
(for an audio-decoder patch) and only catch ImportError. If the installed
torchcodec wheel was built for a different CUDA/torch than the venv's torch,
loading it raises OSError (e.g. "libnvrtc.so.13: cannot open shared object
file") and `import unsloth` crashes, even though this project never decodes
audio or video.

disable_broken_torchcodec() tries to import torchcodec once; if its native
library can't load, it hides torchcodec so every later `import torchcodec`
raises a clean ImportError, which unsloth/datasets already handle as
"torchcodec not installed". A working torchcodec is left untouched.
"""

import sys
import warnings


def disable_broken_torchcodec() -> bool:
    """Returns True if torchcodec was broken and has been disabled."""
    if "torchcodec" in sys.modules:
        return sys.modules["torchcodec"] is None
    try:
        import torchcodec  # noqa: F401
        return False
    except ImportError:
        return False            # not installed: nothing to do
    except (OSError, RuntimeError) as e:
        for name in [m for m in sys.modules if m == "torchcodec" or m.startswith("torchcodec.")]:
            del sys.modules[name]
        sys.modules["torchcodec"] = None   # makes `import torchcodec` raise ImportError
        try:
            import datasets.config as dcfg
            dcfg.TORCHCODEC_AVAILABLE = False
        except Exception:
            pass
        warnings.warn(f"torchcodec could not load ({e}); disabled it (not needed for text models). "
                      f"To silence this: pip uninstall -y torchcodec")
        return True
