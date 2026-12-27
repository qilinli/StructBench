"""Where ``datagen`` obtains its solvers: its one composition root (ADR-0082).

Only this module imports ``structbench.solvers``. A stage's entry point takes
the registry from here and hands it on.
"""

from structbench.solvers import default_registry

__all__ = ["default_registry"]
