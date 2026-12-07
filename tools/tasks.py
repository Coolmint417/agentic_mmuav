"""Cooperative tool requests; the runtime is the sole simulation step owner."""
from dataclasses import dataclass
from typing import Any


@dataclass
class PlanningRequest:
    optimizer: Any
    arguments: dict

    def compute(self):
        return self.optimizer.optimize(**self.arguments)


@dataclass
class ComputationRequest:
    """Pure snapshot processing on the existing runtime executor."""
    function: Any
    arguments: dict

    def compute(self):
        return self.function(**self.arguments)


def attach_energy(result, delta):
    """Attach an EnergyDelta summary dictionary without overwriting existing keys."""
    if delta is None or not isinstance(result, dict) or "energy" in result:
        return result
    return {**result, "energy": delta.to_dict()}


def execute_synchronously(task, environment):
    """Headless compatibility driver. Interactive applications use EnvironmentRuntime."""
    meter = getattr(environment, "energy_meter", None)
    span = meter.start_span() if meter is not None else None
    response = None
    error = None
    try:
        while True:
            try:
                request = task.throw(error) if error is not None else task.send(response)
            except StopIteration as finished:
                delta = meter.finish_span(span) if (span is not None and meter is not None) else None
                span = None
                return attach_energy(finished.value, delta)
            response = error = None
            try:
                if isinstance(request, (PlanningRequest, ComputationRequest)):
                    response = request.compute()
                else:
                    environment.step()
            except Exception as exc:
                error = exc
    finally:
        if span is not None and meter is not None:
            meter.cancel_span(span)
