"""Root-level multitask module.

The autograder imports: from multitask import MultiTaskPerceptionModel
This file re-exports from models.multitask so imports from both locations work.
"""

from models.multitask import MultiTaskPerceptionModel  # noqa: F401

__all__ = ["MultiTaskPerceptionModel"]
