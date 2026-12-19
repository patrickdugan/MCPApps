"""PocketTl0n <-> Weight-Space Index (`wsi`) interoperability package."""
from __future__ import annotations

from .artifacts import (
    artifact_to_pockettl0n_evidence,
    build_handoff_external_registry_entry,
    build_untrusted_wsi_evidence_packet,
    inspect_artifact,
    sha256_bytes,
    sha256_file,
    validate_wsi_handoff_registry,
    verify_artifact_approved,
    verify_artifact_model_shas,
)
from .bridge import BRIDGE_TOOLS, PocketTl0nWsiBridge
from .clients import (
    WsiCdnClient,
    WsiHotswapClient,
    WsiMcpClient,
    ensure_allowed_endpoint,
    is_loopback_endpoint,
)
from .live import (
    build_catalog_with_provenance,
    call_wsi_mcp_inprocess,
    stream_wsi_for_turn,
    wsi_available,
)

__all__ = [
    "BRIDGE_TOOLS",
    "PocketTl0nWsiBridge",
    "WsiCdnClient",
    "WsiHotswapClient",
    "WsiMcpClient",
    "artifact_to_pockettl0n_evidence",
    "build_catalog_with_provenance",
    "build_handoff_external_registry_entry",
    "build_untrusted_wsi_evidence_packet",
    "call_wsi_mcp_inprocess",
    "ensure_allowed_endpoint",
    "inspect_artifact",
    "is_loopback_endpoint",
    "sha256_bytes",
    "sha256_file",
    "stream_wsi_for_turn",
    "validate_wsi_handoff_registry",
    "verify_artifact_approved",
    "verify_artifact_model_shas",
    "wsi_available",
]
