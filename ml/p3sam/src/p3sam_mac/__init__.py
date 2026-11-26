"""P3-SAM (Tencent Hunyuan3D-Part) on Apple Silicon.

Importing this package registers pure-PyTorch shims for ``spconv`` and ``torch_scatter``
in ``sys.modules`` (and leaves ``flash_attn`` absent) before the vendored Sonata backbone
is imported. Public API: :func:`p3sam_mac.segment.segment`.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from . import scatter_shim as _scatter_shim  # noqa: E402
from . import spconv_shim as _spconv_shim  # noqa: E402

_spconv_shim.install()
_scatter_shim.install()


def segment(mesh_path, **kw):
    from .segment import segment as _segment

    return _segment(mesh_path, **kw)


__all__ = ["segment"]
