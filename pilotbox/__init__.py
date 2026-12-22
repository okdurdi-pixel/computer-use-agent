"""Pilotbox: computer-use agent core in a simulated sandbox (no real browser)."""
from .agent import PilotboxAgent, ScriptedPlanner, Trajectory, replay
from .environment import Element, Observation, SimulatedEnvironment, build_shop_environment
from .grounding import ground, parse_instruction
from .policy import Action, Decision, Policy, SchemaError

__all__ = ["Action", "Decision", "Element", "Observation", "PilotboxAgent",
           "Policy", "SchemaError", "ScriptedPlanner", "SimulatedEnvironment",
           "Trajectory", "build_shop_environment", "ground", "parse_instruction", "replay"]
__version__ = "0.1.0"
