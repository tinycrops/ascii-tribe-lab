"""Fast structural tests for the generative legibility assay."""
from __future__ import annotations

from .assay import VariantEnv
from .variants import apehex_variants


def test_variants_preserve_provenance():
    variants = apehex_variants()
    assert variants[0].provenance["source_id"] == "apehex:animals/232"
    assert all("content_sha256" in variant.provenance for variant in variants)


def test_variant_enters_world_without_changing_identity():
    variant = apehex_variants()[-1]
    env = VariantEnv(variant, seed=0)
    env.reset()
    cat = next(entity for entity in env.entities if entity.label == "cat")
    assert cat.entity_id == "cat-01"
    assert cat.canvas.w == variant.canvas.w


if __name__ == "__main__":
    test_variants_preserve_provenance()
    test_variant_enters_world_without_changing_identity()
    print("2 tests passed")
