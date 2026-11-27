# Create or sync the Spark's Python environment from uv.lock.
setup:
    uv sync --locked

run:
    @uv run ./main.py

fmt:
    nix fmt

check:
    nix fmt -- --check
    nix flake check
