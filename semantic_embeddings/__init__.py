"""
Teleion Embedding-Driven Semantic Region Selection & Transformation Engine
==========================================================================
Pure Python standard-library implementation of continuous 8D semantic embedding
region selection (cosine similarity + edge-guided bilateral alpha matting) and
6 physically consistent photographic portrait/fashion transformations.
"""
from .embedding_region_engine import (
    EMBEDDING_DIM,
    GARMENT_MATERIALS,
    REGION_NAMES,
    REGION_PROTOTYPES,
    EmbeddingSelectionResult,
    PortraitStudioPlate,
    build_semantic_focus_quadtree,
    compute_identity_lock_metrics,
    generate_portrait_fashion_plate,
    kelvin_to_rgb,
    probe_embedding_at,
    run_all_semantic_embedding_benchmarks,
    select_region_by_embedding,
    transform_consented_warmth_identity_guard,
    transform_face_micro_detail_quadtree,
    transform_fold_preserving_clothing_swap,
    transform_ic_light_relight,
    transform_luma_preserving_recolor,
    transform_material_fabric_swap,
)

__all__ = [
    "EMBEDDING_DIM",
    "GARMENT_MATERIALS",
    "REGION_NAMES",
    "REGION_PROTOTYPES",
    "EmbeddingSelectionResult",
    "PortraitStudioPlate",
    "build_semantic_focus_quadtree",
    "compute_identity_lock_metrics",
    "generate_portrait_fashion_plate",
    "kelvin_to_rgb",
    "probe_embedding_at",
    "run_all_semantic_embedding_benchmarks",
    "select_region_by_embedding",
    "transform_consented_warmth_identity_guard",
    "transform_face_micro_detail_quadtree",
    "transform_fold_preserving_clothing_swap",
    "transform_ic_light_relight",
    "transform_luma_preserving_recolor",
    "transform_material_fabric_swap",
]
