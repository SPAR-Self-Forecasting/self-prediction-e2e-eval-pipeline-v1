"""Shared Rich console for the package.

All library code that writes to the terminal should go through this console so
that Rich can coordinate rendering with any active progress bars.
"""

from rich.console import Console

console = Console(stderr=True)
