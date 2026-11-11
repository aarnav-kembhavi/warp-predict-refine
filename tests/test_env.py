"""Phase 0A acceptance: the environment works end to end."""

import pytest


def test_package_imports():
    import wpr

    assert wpr.__version__


def test_cuda_visible():
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available(), "CUDA not visible to torch"


@pytest.mark.gpu
def test_cupy_rawkernel_shares_memory_with_torch():
    """A CuPy RawKernel writes into a torch tensor through DLPack with zero copy."""
    torch = pytest.importorskip("torch")
    cp = pytest.importorskip("cupy")

    kernel = cp.RawKernel(
        r"""
        extern "C" __global__
        void add_index(float* x, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) x[i] += (float)i;
        }
        """,
        "add_index",
    )

    n = 1000
    t = torch.ones(n, device="cuda", dtype=torch.float32)
    c = cp.from_dlpack(t)
    assert c.data.ptr == t.data_ptr(), "DLPack made a copy"

    kernel(((n + 255) // 256,), (256,), (c, cp.int32(n)))

    expected = torch.arange(n, device="cuda", dtype=torch.float32) + 1
    # The torch tensor sees the kernel's writes without any transfer.
    assert torch.equal(t, expected)

    back = torch.from_dlpack(c)
    assert back.data_ptr() == t.data_ptr()
