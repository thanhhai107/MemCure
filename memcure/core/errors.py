"""Explicit failures at component boundaries."""


class ConfigurationError(ValueError):
    """Configuration is malformed or inconsistent."""


class UnsupportedCapability(RuntimeError):
    """An adapter cannot provide a requested operation or state view."""


class IntegrationUnavailable(NotImplementedError):
    """An external integration has not been implemented and verified."""


class TransportExhausted(IntegrationUnavailable):
    """A provider kept failing on the network (rate limit, timeout, 5xx) after the bounded retries."""


class PluginContractError(IntegrationUnavailable):
    """A registered plugin returned a value that violates its declared contract."""
