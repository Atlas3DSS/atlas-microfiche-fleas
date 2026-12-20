"""Atomic primitives for Atlas Microfiche and 4-bit LoRA Fleas.

Provides offline-reproducible implementations of QR-SVD LoRA Flea
distillation, packed uint8 INT4 Microfiche wire formats, damped AWQ
quantization repair, Belnap four-state routing, multi-tap Plato Key
weight-tamper detection, clean-room acoustic TTS, and deterministic
seeding helpers.

SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""

from .awq_thin_svd import (
    AWQRepairReport,
    compute_damped_awq_thin_svd,
    quantize_symmetric_group,
)
from .belnap_router import (
    BelnapRouteDecision,
    BelnapZipfianRouter,
    nnls_top2_unmix,
)
from .cleanroom_tts import (
    CleanRoomConv1DSkeleton,
    VoicingGatedSpeakerFlea,
    vocode_64band_minphase_24k,
)
from .flea_svd import (
    FleaDistillReport,
    StepSchedule,
    distill_lora_state_dict,
    pack_int4_nibbles,
    unpack_int4_nibbles,
)
from .microfiche_wire import (
    LongContextAlphaPolicy,
    MicroficheSheet,
    fused_rank6_oproj_forward,
)
from .plato_key import (
    MultiTapPlatoKey,
    PlatoKeyVerdict,
    recommended_taps_for_architecture,
)
from .repro import collect_repro_metadata, set_deterministic_seed

__all__ = [
    "AWQRepairReport",
    "BelnapRouteDecision",
    "BelnapZipfianRouter",
    "CleanRoomConv1DSkeleton",
    "FleaDistillReport",
    "LongContextAlphaPolicy",
    "MicroficheSheet",
    "MultiTapPlatoKey",
    "PlatoKeyVerdict",
    "StepSchedule",
    "VoicingGatedSpeakerFlea",
    "collect_repro_metadata",
    "compute_damped_awq_thin_svd",
    "distill_lora_state_dict",
    "fused_rank6_oproj_forward",
    "nnls_top2_unmix",
    "pack_int4_nibbles",
    "quantize_symmetric_group",
    "recommended_taps_for_architecture",
    "set_deterministic_seed",
    "unpack_int4_nibbles",
    "vocode_64band_minphase_24k",
]
