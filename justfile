# Create or sync the Spark's Python environment from uv.lock.
setup:
    uv sync --locked

[positional-arguments]
train *args:
    @uv run python train.py "$@"

# Extract food and drink items from a caption using a saved checkpoint.
[positional-arguments]
run checkpoint caption *args:
    @uv run python inference.py "$@"

# Inspect next-token predictions for an expected extraction.
[positional-arguments]
score *args:
    @uv run python score.py "$@"

fmt:
    nix fmt

check:
    nix fmt -- --check
    nix flake check
