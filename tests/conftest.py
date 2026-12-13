import pytest


@pytest.fixture
def gpu():
    """Training integration tests need a real GPU. Pure transition tests run on CPU."""
    import jax
    try:
        return jax.devices("gpu")[0]
    except (RuntimeError, IndexError):
        pytest.skip("USRL training requires a JAX GPU")
