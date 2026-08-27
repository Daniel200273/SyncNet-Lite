"""SyncNet-Lite: end-to-end multitask text -> speech + facial animation."""

__version__ = "0.1.0"

from .config import Config, load_config
from .losses import compute_loss
from .models import SyncNetLite

__all__ = ["Config", "load_config", "compute_loss", "SyncNetLite", "__version__"]
