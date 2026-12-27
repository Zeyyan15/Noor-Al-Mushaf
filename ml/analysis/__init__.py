"""Recitation analysis (Phase 2 research prototypes; ``docs/RECITATION_ANALYSIS_DESIGN.md``).

- ``lag``: where the highlight falls behind, from saved E0 timelines (statuses only).
- ``forced_alignment``: CTC forced alignment of known passage words on S1 letter posteriors.
- ``mistakes``: mistake observations (tracker events, letter-level posterior evidence).
- ``reference_comparison``: selected-Qari comparison on aligned word segments (gated).

None of these modules is wired into the live application, none modifies a frozen module, and
none has been validated on annotated audio. Every observation they produce is labelled with
its evidence level; nothing here is a confirmed mistake or a Tajweed judgement.
"""
