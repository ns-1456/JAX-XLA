# Triton Flash Attention kernels (optional: pip install -e ".[triton]")
# Exports: flash1_forward, flash1_backward, flash2_forward, flash2_backward,
#          flash3_forward, flash3_backward, flash_sparse_forward

__all__ = [
    "flash1_forward", "flash1_backward",
    "flash2_forward", "flash2_backward",
    "flash3_forward", "flash3_backward",
    "flash_sparse_forward",
]

try:
    from kernels.flash1_fwd import flash1_forward
    from kernels.flash1_bwd import flash1_backward
    from kernels.flash2_fwd import flash2_forward
    from kernels.flash2_bwd import flash2_backward
    from kernels.flash3_fwd import flash3_forward
    from kernels.flash3_bwd import flash3_backward
    from kernels.flash_sparse_fwd import flash_sparse_forward
except ImportError:
    flash1_forward = None
    flash1_backward = None
    flash2_forward = None
    flash2_backward = None
    flash3_forward = None
    flash3_backward = None
    flash_sparse_forward = None
