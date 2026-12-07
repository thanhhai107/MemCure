"""Normalize incoming observations and format completed memory exchanges."""

from dataclasses import asdict

from memcure.core.errors import ConfigurationError
from memcure.core.schemas import ExternalObservation


def observation(task):
    typed = getattr(task, "observation", None)
    if typed is None:
        return None
    if not isinstance(typed, ExternalObservation):
        raise ConfigurationError("Task observation must be an ExternalObservation")
    return asdict(typed)


def exchange_content(task, response):
    incoming = observation(task)
    text = f"User: {task.prompt}"
    if incoming:
        text += f"\nObservation ({incoming['channel']}, source={incoming['source']}): " + incoming["content"]
    return text + f"\nAssistant: {response}"
