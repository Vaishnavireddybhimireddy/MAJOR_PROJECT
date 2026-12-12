"""Component-by-component unit and API tests for CBAM, EfficientNet-B0, U-Net, and Multi-Task models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from src.data.inspect import inspect_dataset
from src.models.cbam import CBAM, ChannelAttention, SpatialAttention
from src.models.efficientnet import EfficientNetB0Encoder, EfficientNetClassifier
from src.models.multitask_model import (
    WheatMultiTaskModel,
    build_model,
    inspect_model_architecture,
    summarize_model_parameters,
)
from src.models.unet import EnhancedUNetDecoder


def test_cbam_component_standalone() -> None:
    x = torch.randn(2, 64, 32, 32)
    ca = ChannelAttention(64, reduction=16)
    sa = SpatialAttention(kernel_size=7)
    cbam = CBAM(64, reduction=16, spatial_kernel=7)

    ca_out = ca(x)
    assert ca_out.shape == (2, 64, 1, 1)
    assert (ca_out >= 0.0).all() and (ca_out <= 1.0).all()

    sa_out = sa(x)
    assert sa_out.shape == (2, 1, 32, 32)
    assert (sa_out >= 0.0).all() and (sa_out <= 1.0).all()

    y, attn = cbam(x, return_attention=True)
    assert y.shape == x.shape
    assert attn["channel_attention"].shape == (2, 64, 1, 1)
    assert attn["spatial_attention"].shape == (2, 1, 32, 32)


def test_encoder_and_classification_baselines_standalone() -> None:
    x = torch.randn(2, 3, 256, 256)
    enc = EfficientNetB0Encoder(pretrained=False, use_cbam=True)
    feats = enc(x)
    assert feats["c1"].shape == (2, 16, 128, 128)
    assert feats["c2"].shape == (2, 24, 64, 64)
    assert feats["c3"].shape == (2, 40, 32, 32)
    assert feats["c4"].shape == (2, 112, 16, 16)
    assert feats["c5"].shape == (2, 1280, 8, 8)

    base = build_model("efficientnet_b0", pretrained=False)
    cbam_cls = build_model("efficientnet_b0_cbam", pretrained=False)
    assert isinstance(base, EfficientNetClassifier)
    out_b = base(x, return_features=True)
    out_c = cbam_cls(x, return_features=True)
    assert out_b["logits"].shape == (2, 9)
    assert out_b["seg_logits"] is None
    assert out_c["logits"].shape == (2, 9)
    assert summarize_model_parameters(cbam_cls)["total_params"] > summarize_model_parameters(base)["total_params"]


def test_unet_decoder_and_multitask_freeze_unfreeze() -> None:
    x = torch.randn(2, 3, 256, 256)
    enc = EfficientNetB0Encoder(pretrained=False, use_cbam=True)
    decoder = EnhancedUNetDecoder(encoder_channels=enc.OUT_CHANNELS, use_cbam=True)
    skips = enc(x)
    seg_logits, dec_feats = decoder(skips, target_size=(256, 256), return_features=True)
    assert seg_logits.shape == (2, 1, 256, 256)
    assert dec_feats["d1"].shape == (2, 256, 16, 16)
    assert dec_feats["d4"].shape == (2, 32, 128, 128)

    model = build_model("multitask_unet", pretrained=False)
    assert isinstance(model, WheatMultiTaskModel)
    out = model(x, return_features=True)
    assert out["logits"].shape == (2, 9)
    assert out["seg_logits"].shape == (2, 1, 256, 256)
    assert "c5" in out["features"] and "d4" in out["features"]

    full_params = summarize_model_parameters(model)
    assert full_params["frozen_params"] == 0

    model.freeze_encoder()
    frozen_params = summarize_model_parameters(model)
    assert frozen_params["frozen_params"] > 3_000_000
    assert frozen_params["trainable_params"] > 0

    model.unfreeze_encoder()
    unfrozen_params = summarize_model_parameters(model)
    assert unfrozen_params["frozen_params"] == 0

    arch = inspect_model_architecture(model, input_shape=(1, 3, 256, 256))
    assert arch["supports_segmentation"] is True
    assert arch["classification_output_shape"] == [1, 9]
    assert arch["segmentation_output_shape"] == [1, 1, 256, 256]
    assert len(arch["skip_connections"]) == 4
    assert len(arch["layers"]) > 20


def test_model_architecture_and_feature_map_api(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"
    (dataset_dir / "Brown Rust").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((128, 128, 3), 140, dtype=np.uint8), mode="RGB").save(
        dataset_dir / "Brown Rust" / "sample.png"
    )
    inspect_dataset(
        dataset_dir=dataset_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        expected_classes=("Brown Rust",),
        project_root=tmp_path,
    )

    app = create_app(
        project_root=tmp_path,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
    )
    client = TestClient(app)

    list_res = client.get("/api/models/list")
    assert list_res.status_code == 200
    assert len(list_res.json()["architectures"]) == 3

    arch_res = client.get("/api/models/architecture?arch_key=multitask_unet&freeze_encoder=true")
    assert arch_res.status_code == 200
    arch_data = arch_res.json()
    assert arch_data["parameter_summary"]["frozen_params"] > 3_000_000

    ext_res = client.post(
        "/api/models/feature-maps/extract",
        json={
            "arch_key": "multitask_unet",
            "image_id": "Brown Rust/sample.png",
            "pretrained": False,
            "device_preference": "cpu",
        },
    )
    assert ext_res.status_code == 200
    ext_data = ext_res.json()
    sid = ext_data["session_id"]

    # Check 4D channel heatmap pagination
    ch_res = client.get(
        f"/api/models/feature-maps/channels?session_id={sid}&layer_key=c3&page=1&page_size=8"
    )
    assert ch_res.status_code == 200
    assert ch_res.json()["total_channels"] == 40
    assert len(ch_res.json()["channels"]) == 8
    assert client.get(ch_res.json()["channels"][0]["heatmap_url"]).status_code == 200

    # Check 1D and 4D tensor slice inspection
    slice_1d = client.get(
        f"/api/models/feature-maps/slice?session_id={sid}&layer_key=classification_logits_1d"
    )
    assert slice_1d.status_code == 200
    assert slice_1d.json()["ndim"] == 1
    assert slice_1d.json()["shape"] == [9]

    slice_4d = client.get(
        f"/api/models/feature-maps/slice?session_id={sid}&layer_key=c3&channel=0&row_count=8&col_count=8"
    )
    assert slice_4d.status_code == 200
    assert slice_4d.json()["ndim"] == 4
    assert slice_4d.json()["shape"] == [1, 40, 32, 32]
