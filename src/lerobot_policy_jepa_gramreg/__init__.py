"""lerobot_policy_jepa_gramreg: Contact-Transitive & Controllability-Gramian JEPA policy plugin for LeRobot."""

try:
    import lerobot  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "lerobot is not installed. Install lerobot>=0.7.0 to use lerobot_policy_jepa_gramreg."
    ) from exc

from lerobot_policy_jepa_gramreg.configuration_jepa_gramreg import JEPAGramRegConfig
from lerobot_policy_jepa_gramreg.modeling_jepa_gramreg import JEPAGramRegPolicy
from lerobot_policy_jepa_gramreg.processor_jepa_gramreg import (
    make_jepa_gramreg_pre_post_processors,
)

__version__ = "0.8.0"

__all__ = [
    "JEPAGramRegConfig",
    "JEPAGramRegPolicy",
    "make_jepa_gramreg_pre_post_processors",
    "__version__",
]
