from .backbone_policy import BackbonePolicy
from .imported_policy import ImportedPolicy

# Backward compatibility alias. Prefer using BackbonePolicy or ImportedPolicy directly.
ActorCriticPolicy = BackbonePolicy

__all__ = ["BackbonePolicy", "ImportedPolicy", "ActorCriticPolicy"]
