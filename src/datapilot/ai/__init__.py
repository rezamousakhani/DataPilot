"""Provider-independent AI interfaces.

Only the abstraction is re-exported here. The concrete HTTP provider is
imported explicitly from :mod:`datapilot.ai.openai_provider` so that importing
the abstraction never pulls in ``httpx``.
"""

from datapilot.ai.provider import ChatProvider, ProviderResult

__all__ = ["ChatProvider", "ProviderResult"]
