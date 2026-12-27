"""
Teleion Track 5 — 3D Contour-Vector Octrees, Specialist Micro-Model Fleets,
Adaptive FiLM+LoRA HyperNetworks, and Closed-Loop Agentic Critic-Refiner Suite.

Pure Python standard library implementation with zero mandatory external dependencies.
"""
from __future__ import annotations

from .contour_vector_octree import (
    ContourVectorOctree,
    IsotropicSparseOctree,
    StudioSDFScene,
    run_contour_octree_benchmark,
)
from .micromodel_hypernet_film import (
    AdaptiveFiLMLoRAHyperNet,
    MonolithicUniformMLP,
    SpecialistMicroModelFleet,
    run_micromodel_hypernet_benchmark,
)
from .agentic_critic_refiner_loop import (
    AgenticCriticRefinerOrchestrator,
    run_agentic_loop_and_save_benchmark,
)

__all__ = [
    "StudioSDFScene",
    "IsotropicSparseOctree",
    "ContourVectorOctree",
    "run_contour_octree_benchmark",
    "MonolithicUniformMLP",
    "SpecialistMicroModelFleet",
    "AdaptiveFiLMLoRAHyperNet",
    "run_micromodel_hypernet_benchmark",
    "AgenticCriticRefinerOrchestrator",
    "run_agentic_loop_and_save_benchmark",
]
