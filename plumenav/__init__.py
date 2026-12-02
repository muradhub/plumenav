"""PlumeNav: autonomous UAV localisation and quantification of methane leaks."""

from .estimation import ForwardModel, LikelihoodConfig, Prior, SourceTermEstimator
from .mission import MissionConfig, MissionResult, run_mission
from .plume import gaussian_plume
from .puff import PuffPlume, Source
from .scenarios import PROFILES, STRATEGIES, Scenario, sample_scenario

__version__ = "0.1.0"

__all__ = [
    "PROFILES",
    "STRATEGIES",
    "ForwardModel",
    "LikelihoodConfig",
    "MissionConfig",
    "MissionResult",
    "Prior",
    "PuffPlume",
    "Scenario",
    "Source",
    "SourceTermEstimator",
    "gaussian_plume",
    "run_mission",
    "sample_scenario",
]
