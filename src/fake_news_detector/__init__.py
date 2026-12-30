"""FakeNewsDetector — fake news & viral forward risk checker (EN + Roman Urdu)."""
from .credibility import DISCLAIMER, Analysis, analyze
from .model import FakeNewsModel, get_default_model

__version__ = "0.1.0"
__all__ = ["__version__", "analyze", "Analysis", "FakeNewsModel",
           "get_default_model", "DISCLAIMER"]
