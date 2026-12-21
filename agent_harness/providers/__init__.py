from .base import Provider
from .mock import MockProvider, call, say

__all__ = ["Provider", "MockProvider", "call", "say", "make_provider"]


def make_provider(name: str, model: str = None, **kwargs):
    """Lazy construction so optional dependencies are only imported when used."""
    if name == "ollama":
        from .ollama_provider import OllamaProvider
        return OllamaProvider(model=model, **kwargs) if model else OllamaProvider(**kwargs)
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(model=model, **kwargs) if model else AnthropicProvider(**kwargs)
    raise ValueError(f"Unknown provider '{name}'. Choose: ollama, anthropic")
