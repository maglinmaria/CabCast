"""Navigation definitions and selection helpers for the dashboard shell."""

WORKSPACES = (
    "Overview",
    "Demand Explorer",
    "Forecast & Positioning",
    "MLOps & Monitoring",
)

# Kept as an import-compatible name for any downstream dashboard helpers.
SECTIONS = WORKSPACES


def resolve_section(selection: str | None) -> str:
    """Return a known workspace or the Overview workspace by default."""
    return selection if selection in WORKSPACES else WORKSPACES[0]
