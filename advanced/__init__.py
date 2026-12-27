"""
Teleion Adaptive Quadtree Hyperrealism — Advanced Track 4 Package
=================================================================
Exports:
  - Bidirectional Multigrid V-Cycle & Temporal FB-Consistent Optical Flow
  - 4-Expert Frequency + Multiplicative PBR Ensemble & Identity Drift Guard
  - Procedural Anti-Shimmer GLSL Toolkit Verifier & Toksvig/LEADR/STBN Benchmarks
"""
from .bidirectional_vcycle_and_flow import (
    TemporalFlowMetrics,
    VCycleMetrics,
    run_bidirectional_temporal_flow_benchmark,
    run_bidirectional_vcycle_benchmark,
    stbn_blue_noise,
)
from .frequency_multiplicative_ensemble import (
    EnsembleMetrics,
    ExpertOutput,
    compute_chroma_bleed_error,
    compute_halo_overshoot_index,
    compute_identity_drift_score,
    run_ensemble_benchmark,
)
from .procedural_antishimmer_shaders import (
    REQUIRED_GLSL_SYMBOLS,
    benchmark_gabor_worley_bandlimit,
    benchmark_stbn_blue_noise,
    benchmark_toksvig_leadr_zoom,
    toksvig_leadr_effective_roughness,
    verify_glsl_toolkit,
)

__all__ = [
    "VCycleMetrics",
    "TemporalFlowMetrics",
    "stbn_blue_noise",
    "run_bidirectional_vcycle_benchmark",
    "run_bidirectional_temporal_flow_benchmark",
    "ExpertOutput",
    "EnsembleMetrics",
    "compute_halo_overshoot_index",
    "compute_chroma_bleed_error",
    "compute_identity_drift_score",
    "run_ensemble_benchmark",
    "REQUIRED_GLSL_SYMBOLS",
    "verify_glsl_toolkit",
    "toksvig_leadr_effective_roughness",
    "benchmark_toksvig_leadr_zoom",
    "benchmark_stbn_blue_noise",
    "benchmark_gabor_worley_bandlimit",
]
