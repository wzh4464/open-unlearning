"""
Comprehensive tests for LMCleaner core components.

Tests cover:
- Data structures (AuditRecord, StepRecord, StepLog)
- HVP computation (exact, GGN, diagonal)
- Correction computation and application
- Utility functions
"""

import pytest
import torch
import torch.nn as nn

from trainer.unlearn.lmcleaner_core import (
    AuditRecord,
    StepRecord,
    StepLog,
    HVPConfig,
    hvp_fisher,
    hvp_ggn,
    hvp_diagonal,
    hvp_apply,
    compute_correction,
    apply_correction,
    compute_noise_sigma,
    inject_privacy_noise,
    _flatten,
    _unflatten_like,
    _set_flat_params,
    _get_flat_params,
    compute_param_update_vector,
    clone_parameters,
)


# ============================================================================
# Test Fixtures
# ============================================================================

# simple_model and batch_data fixtures are defined in conftest.py

@pytest.fixture
def hvp_config():
    """Create default HVP config for tests (using GGN for backward compatibility)"""
    return HVPConfig(mode="GGN", damping=1e-4, device="cpu")


@pytest.fixture
def hvp_config_fisher():
    """Create Fisher HVP config (paper Algorithm 1)"""
    return HVPConfig(mode="fisher", damping=0.0, device="cpu")


# ============================================================================
# Test Data Structures
# ============================================================================

class TestAuditRecord:
    """Test AuditRecord dataclass"""

    def test_initialization(self):
        """Test basic initialization"""
        record = AuditRecord(tz=10, tau=20, K_used=5, v_norm=1.5)
        assert record.tz == 10
        assert record.tau == 20
        assert record.K_used == 5
        assert record.v_norm == 1.5

    def test_dict_behavior(self):
        """Test dict-like behavior"""
        record = AuditRecord(tz=10, tau=20)
        assert record['tz'] == 10
        assert record['tau'] == 20
        assert 'K_used' in record

    def test_default_values(self):
        """Test default field values"""
        record = AuditRecord()
        assert record.tz == 0
        assert record.tau == 0
        assert record.K_used == 0
        assert record.v_norm == 0.0
        assert record.hvp_calls == 0
        assert record.mode == "GGN"
        assert record.damping == 0.0
        # New Phase 4 fields
        assert record.noise_sigma == 0.0
        assert record.noise_injected is False
        assert record.epsilon == 0.0
        assert record.delta == 0.0

    def test_privacy_fields(self):
        """Test privacy-related fields for Phase 4"""
        record = AuditRecord(
            tz=10,
            tau=20,
            noise_sigma=0.5,
            noise_injected=True,
            epsilon=1.0,
            delta=1e-5
        )
        assert record.noise_sigma == 0.5
        assert record.noise_injected is True
        assert record.epsilon == 1.0
        assert record.delta == 1e-5
        assert record['noise_sigma'] == 0.5
        assert record['noise_injected'] is True


class TestStepRecord:
    """Test StepRecord dataclass"""

    def test_initialization_required_fields(self):
        """Test initialization with required fields only"""
        record = StepRecord(step_id=5, eta=0.01, batch_id="batch_1")
        assert record.step_id == 5
        assert record.eta == 0.01
        assert record.batch_id == "batch_1"
        assert record.u is None
        assert record.gbar is None

    def test_initialization_all_fields(self):
        """Test initialization with all fields"""
        u = torch.randn(100)
        gbar = torch.randn(100)
        record = StepRecord(
            step_id=5,
            eta=0.01,
            batch_id="batch_1",
            u=u,
            gbar=gbar
        )
        assert torch.equal(record.u, u)
        assert torch.equal(record.gbar, gbar)

    def test_repr(self):
        """Test string representation"""
        record = StepRecord(step_id=5, eta=0.01, batch_id="batch_1")
        repr_str = repr(record)
        assert "step=5" in repr_str
        assert "eta=0.01" in repr_str
        assert "batch_1" in repr_str


class TestStepLog:
    """Test StepLog circular buffer"""

    def test_initialization(self):
        """Test basic initialization"""
        log = StepLog(max_size=10)
        assert log.max_size == 10
        assert len(log.buffer) == 0
        assert len(log.step_map) == 0

    def test_add_single_record(self):
        """Test adding a single record"""
        log = StepLog(max_size=10)
        record = StepRecord(step_id=1, eta=0.01, batch_id="b1")
        log.add(record)

        assert len(log.buffer) == 1
        assert 1 in log.step_map
        assert log.get(1) == record

    def test_add_multiple_records(self):
        """Test adding multiple records"""
        log = StepLog(max_size=10)
        for i in range(5):
            record = StepRecord(step_id=i, eta=0.01, batch_id=f"b{i}")
            log.add(record)

        assert len(log.buffer) == 5
        assert len(log.step_map) == 5
        for i in range(5):
            assert log.get(i) is not None

    def test_buffer_overflow(self):
        """Test circular buffer overflow behavior"""
        log = StepLog(max_size=3)

        # Add 5 records to a buffer of size 3
        for i in range(5):
            record = StepRecord(step_id=i, eta=0.01, batch_id=f"b{i}")
            log.add(record)

        # Buffer should only contain last 3 records
        assert len(log.buffer) == 3
        assert log.get(0) is None  # Oldest records removed
        assert log.get(1) is None
        assert log.get(2) is not None
        assert log.get(3) is not None
        assert log.get(4) is not None

    def test_getitem(self):
        """Test __getitem__ method"""
        log = StepLog(max_size=10)
        record = StepRecord(step_id=5, eta=0.01, batch_id="b5")
        log.add(record)

        assert log[5] == record
        assert log[99] is None

    def test_has_range(self):
        """Test has_range method"""
        log = StepLog(max_size=10)
        for i in range(5, 10):
            record = StepRecord(step_id=i, eta=0.01, batch_id=f"b{i}")
            log.add(record)

        assert log.has_range(5, 9) is True
        assert log.has_range(5, 10) is False  # 10 not in log
        assert log.has_range(0, 5) is False  # 0-4 not in log

    def test_clear(self):
        """Test clear method"""
        log = StepLog(max_size=10)
        for i in range(5):
            record = StepRecord(step_id=i, eta=0.01, batch_id=f"b{i}")
            log.add(record)

        log.clear()
        assert len(log.buffer) == 0
        assert len(log.step_map) == 0


# ============================================================================
# Test HVP Configuration
# ============================================================================

class TestHVPConfig:
    """Test HVPConfig class"""

    def test_default_initialization(self):
        """Test default values (paper-aligned defaults)"""
        cfg = HVPConfig()
        # Default is now "fisher" to match paper Algorithm 1
        assert cfg.mode == "fisher"
        # Default damping is 0 to match paper (no damping)
        assert cfg.damping == 0.0
        assert cfg.rank == 10
        assert cfg.device == "cuda"
        assert cfg.dtype == torch.float32

    def test_custom_initialization(self):
        """Test custom values"""
        cfg = HVPConfig(
            mode="exact",
            damping=1e-3,
            rank=20,
            device="cpu",
            dtype=torch.float64
        )
        assert cfg.mode == "exact"
        assert cfg.damping == 1e-3
        assert cfg.rank == 20
        assert cfg.device == "cpu"
        assert cfg.dtype == torch.float64

    def test_hessian_mode_compatibility(self):
        """Test hessian_mode attribute for compatibility"""
        cfg = HVPConfig(mode="diag")
        assert cfg.hessian_mode == "diag"

    def test_fisher_mode(self):
        """Test fisher mode initialization"""
        cfg = HVPConfig(mode="fisher", damping=0.0)
        assert cfg.mode == "fisher"
        assert cfg.hessian_mode == "fisher"

    def test_invalid_mode_raises_error(self):
        """Test that invalid mode raises ValueError"""
        with pytest.raises(ValueError, match="Unknown mode"):
            HVPConfig(mode="invalid_mode")


# ============================================================================
# Test Utility Functions
# ============================================================================

class TestUtilityFunctions:
    """Test utility functions"""

    def test_flatten_single_tensor(self):
        """Test flattening a single tensor"""
        t = torch.randn(3, 4)
        flat = _flatten([t])
        assert flat.shape == (12,)

    def test_flatten_multiple_tensors(self):
        """Test flattening multiple tensors"""
        t1 = torch.randn(3, 4)
        t2 = torch.randn(5)
        flat = _flatten([t1, t2])
        assert flat.shape == (17,)

    def test_flatten_empty_list(self):
        """Test flattening empty list"""
        flat = _flatten([])
        assert flat.shape == (0,)

    def test_unflatten_like(self):
        """Test unflattening to target shapes"""
        t1 = torch.randn(3, 4)
        t2 = torch.randn(5)
        flat = _flatten([t1, t2])

        unflat = _unflatten_like(flat, [t1, t2])
        assert len(unflat) == 2
        assert unflat[0].shape == t1.shape
        assert unflat[1].shape == t2.shape

    def test_flatten_unflatten_roundtrip(self):
        """Test flatten/unflatten preserves values"""
        t1 = torch.randn(3, 4)
        t2 = torch.randn(5)
        flat = _flatten([t1, t2])
        unflat = _unflatten_like(flat, [t1, t2])

        assert torch.allclose(unflat[0], t1)
        assert torch.allclose(unflat[1], t2)

    def test_compute_param_update_vector(self):
        """Test parameter update vector computation"""
        old = [torch.ones(3, 4), torch.ones(5)]
        new = [torch.ones(3, 4) * 2, torch.ones(5) * 3]

        update = compute_param_update_vector(old, new)
        assert update.shape == (17,)
        assert torch.allclose(update[:12], torch.ones(12))
        assert torch.allclose(update[12:], torch.ones(5) * 2)

    def test_clone_parameters(self, simple_model):
        """Test parameter cloning"""
        cloned = clone_parameters(simple_model)

        # Check all parameters are cloned
        original_params = [p for p in simple_model.parameters() if p.requires_grad]
        assert len(cloned) == len(original_params)

        # Check they're on CPU
        for p in cloned:
            assert p.device.type == 'cpu'

        # Check they're detached
        for p in cloned:
            assert not p.requires_grad


# ============================================================================
# Test Privacy Noise (Paper Phase 4)
# ============================================================================

class TestPrivacyNoise:
    """Test privacy noise injection functions for Phase 4"""

    def test_compute_noise_sigma_basic(self):
        """Test basic noise sigma computation (Theorem 2)"""
        delta_det = 1.0
        epsilon = 1.0
        delta = 1e-5

        sigma = compute_noise_sigma(delta_det, epsilon, delta)

        # σ = (Δ_det / ε) * sqrt(2 * log(1.25 / δ))
        import math
        expected = (1.0 / 1.0) * math.sqrt(2 * math.log(1.25 / 1e-5))
        assert abs(sigma - expected) < 1e-6

    def test_compute_noise_sigma_scaling(self):
        """Test that sigma scales correctly with parameters"""
        # Larger delta_det -> larger sigma
        sigma1 = compute_noise_sigma(1.0, 1.0, 1e-5)
        sigma2 = compute_noise_sigma(2.0, 1.0, 1e-5)
        assert sigma2 > sigma1

        # Larger epsilon -> smaller sigma (more privacy budget)
        sigma3 = compute_noise_sigma(1.0, 2.0, 1e-5)
        assert sigma3 < sigma1

    def test_compute_noise_sigma_invalid_epsilon(self):
        """Test that invalid epsilon raises error"""
        with pytest.raises(ValueError, match="epsilon must be > 0"):
            compute_noise_sigma(1.0, 0.0, 1e-5)
        with pytest.raises(ValueError, match="epsilon must be > 0"):
            compute_noise_sigma(1.0, -1.0, 1e-5)

    def test_compute_noise_sigma_invalid_delta(self):
        """Test that invalid delta raises error"""
        with pytest.raises(ValueError, match="delta must be in"):
            compute_noise_sigma(1.0, 1.0, 0.0)
        with pytest.raises(ValueError, match="delta must be in"):
            compute_noise_sigma(1.0, 1.0, 1.0)
        with pytest.raises(ValueError, match="delta must be in"):
            compute_noise_sigma(1.0, 1.0, 1.5)

    def test_compute_noise_sigma_invalid_delta_det(self):
        """Test that negative delta_det raises error"""
        with pytest.raises(ValueError, match="delta_det must be >= 0"):
            compute_noise_sigma(-1.0, 1.0, 1e-5)

    def test_compute_noise_sigma_zero_delta_det(self):
        """Test that delta_det=0 returns sigma=0 (valid edge case)"""
        sigma = compute_noise_sigma(0.0, 1.0, 1e-5)
        assert sigma == 0.0

    def test_inject_privacy_noise_basic(self):
        """Test basic noise injection"""
        v = torch.zeros(100)
        sigma = 1.0

        v_noisy, noise_norm = inject_privacy_noise(v, sigma)

        # With zero input, output should be approximately N(0, σ²)
        assert v_noisy.shape == v.shape
        assert noise_norm == pytest.approx(v_noisy.norm().item())
        # Check that noise was actually added
        assert not torch.allclose(v_noisy, v)

    def test_inject_privacy_noise_zero_sigma(self):
        """Test that zero sigma returns unchanged vector"""
        v = torch.randn(100)
        v_noisy, noise_norm = inject_privacy_noise(v, 0.0)

        assert torch.allclose(v_noisy, v)
        assert noise_norm == 0

    def test_inject_privacy_noise_reproducibility(self):
        """Test reproducibility with generator"""
        v = torch.zeros(100)
        sigma = 1.0

        gen1 = torch.Generator().manual_seed(42)
        gen2 = torch.Generator().manual_seed(42)

        v_noisy1, norm1 = inject_privacy_noise(v, sigma, generator=gen1)
        v_noisy2, norm2 = inject_privacy_noise(v, sigma, generator=gen2)

        assert torch.allclose(v_noisy1, v_noisy2)
        assert norm1 == norm2

    def test_inject_privacy_noise_statistics(self):
        """Test that noise has approximately correct statistics"""
        v = torch.zeros(10000)
        sigma = 2.0

        v_noisy, _ = inject_privacy_noise(v, sigma)

        # Mean should be close to 0
        assert abs(v_noisy.mean().item()) < 0.1
        # Std should be close to sigma
        assert abs(v_noisy.std().item() - sigma) < 0.2


# ============================================================================
# Test HVP Computation
# ============================================================================

class TestHVPComputation:
    """Test HVP computation functions"""

    def test_hvp_fisher_basic(self, simple_model, batch_data):
        """Test basic Fisher HVP computation (paper Algorithm 1)"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)

        hvp = hvp_fisher(simple_model, batch_data, v, params)

        assert hvp.shape == v.shape
        assert not torch.isnan(hvp).any()
        assert not torch.isinf(hvp).any()

    def test_hvp_fisher_rank_one(self, simple_model, batch_data):
        """Test that Fisher HVP is rank-1 (Hv = g * (g^T v))"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        # Use two different v vectors
        v1 = torch.randn(param_count)
        v2 = torch.randn(param_count)

        hvp1 = hvp_fisher(simple_model, batch_data, v1, params)
        hvp2 = hvp_fisher(simple_model, batch_data, v2, params)

        # For rank-1 matrix, Hv1 and Hv2 should be parallel (same direction)
        # Hv = g * (g^T v), so Hv1 / Hv2 = (g^T v1) / (g^T v2) for all elements
        # This means the ratio should be constant (where hvp2 != 0)
        mask = torch.abs(hvp2) > 1e-6
        if mask.any():
            ratios = hvp1[mask] / hvp2[mask]
            # All ratios should be approximately equal
            assert torch.std(ratios).item() < 0.1

    def test_hvp_ggn_basic(self, simple_model, batch_data):
        """Test basic GGN HVP computation"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)

        hvp = hvp_ggn(simple_model, batch_data, v, params)

        assert hvp.shape == v.shape
        assert not torch.isnan(hvp).any()
        assert not torch.isinf(hvp).any()

    def test_hvp_ggn_without_labels(self, simple_model):
        """Test GGN HVP without labels (should raise error)"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)
        batch_data_no_labels = {'input_ids': torch.randn(4, 10)}

        # When no labels provided, model returns loss=None, causing TypeError in autograd
        with pytest.raises(TypeError):
            hvp_ggn(simple_model, batch_data_no_labels, v, params)

    def test_hvp_diagonal_with_precomputed(self, simple_model, batch_data):
        """Test diagonal HVP with precomputed diag_H"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)
        diag_H = torch.ones(param_count) * 0.5

        hvp = hvp_diagonal(simple_model, batch_data, v, diag_H, params)

        assert hvp.shape == v.shape
        assert torch.allclose(hvp, v * 0.5)

    def test_hvp_apply_ggn_mode(self, simple_model, batch_data, hvp_config):
        """Test hvp_apply with GGN mode"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)

        step_rec = StepRecord(
            step_id=1,
            eta=0.01,
            batch_id="b1",
            batch_data=batch_data
        )

        hvp = hvp_apply(v, step_rec, hvp_config, simple_model)

        assert hvp.shape == v.shape
        assert not torch.isnan(hvp).any()

    def test_hvp_apply_diag_mode(self, simple_model, batch_data):
        """Test hvp_apply with diagonal mode"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)
        diag_H = torch.ones(param_count) * 0.5

        cfg = HVPConfig(mode="diag", device="cpu")
        step_rec = StepRecord(
            step_id=1,
            eta=0.01,
            batch_id="b1",
            batch_data=batch_data,
            diag_H=diag_H
        )

        hvp = hvp_apply(v, step_rec, cfg, simple_model)

        assert torch.allclose(hvp, v * 0.5)

    def test_hvp_apply_fisher_mode(self, simple_model, batch_data):
        """Test hvp_apply with fisher mode (paper Algorithm 1)"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)

        cfg = HVPConfig(mode="fisher", device="cpu")
        step_rec = StepRecord(
            step_id=1,
            eta=0.01,
            batch_id="b1",
            batch_data=batch_data
        )

        hvp = hvp_apply(v, step_rec, cfg, simple_model)

        assert hvp.shape == v.shape
        assert not torch.isnan(hvp).any()

    def test_hvp_apply_missing_batch_data(self, simple_model):
        """Test hvp_apply with missing batch data"""
        param_count = sum(p.numel() for p in simple_model.parameters() if p.requires_grad)
        v = torch.randn(param_count)
        hvp_config = HVPConfig(mode="GGN", device="cpu")

        step_rec = StepRecord(
            step_id=1,
            eta=0.01,
            batch_id="b1",
            batch_data=None
        )

        with pytest.raises(ValueError, match="No batch data found"):
            hvp_apply(v, step_rec, hvp_config, simple_model)

    def test_hvp_fisher_matches_manual_formula(self, simple_model, batch_data):
        """Test that hvp_fisher computes Hv = g * (g^T v) exactly"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)

        # Get HVP from function
        hvp = hvp_fisher(simple_model, batch_data, v, params)

        # Manually compute g and verify Hv = g * (g^T v)
        simple_model.zero_grad()
        outputs = simple_model(**batch_data)
        loss = outputs.loss if hasattr(outputs, "loss") and outputs.loss is not None else \
            torch.nn.functional.cross_entropy(
                outputs.logits.view(-1, outputs.logits.size(-1)),
                batch_data["labels"].view(-1)
            )
        grads = torch.autograd.grad(loss, params)
        g = _flatten([grad.detach() for grad in grads])

        # Expected: Hv = g * (g^T v)
        expected_hvp = g * torch.dot(g, v)

        assert torch.allclose(hvp, expected_hvp, atol=1e-5), \
            f"HVP mismatch: max diff = {(hvp - expected_hvp).abs().max()}"

    def test_hvp_fisher_rank_one_robust(self, simple_model, batch_data):
        """Test rank-1 property with robustness check for zero gradients"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        v1 = torch.randn(param_count)
        v2 = torch.randn(param_count)

        hvp1 = hvp_fisher(simple_model, batch_data, v1, params)
        hvp2 = hvp_fisher(simple_model, batch_data, v2, params)

        # Verify both HVPs have some non-zero elements
        assert hvp1.norm() > 1e-6 or hvp2.norm() > 1e-6, \
            "Both HVPs are too small to verify rank-1 property"

        # For rank-1 matrix, Hv1 and Hv2 should be parallel
        mask = (torch.abs(hvp2) > 1e-6) & (torch.abs(hvp1) > 1e-6)
        if mask.any():
            ratios = hvp1[mask] / hvp2[mask]
            assert torch.std(ratios).item() < 0.1, \
                f"Ratio std too high: {torch.std(ratios).item()}"

    def test_hvp_apply_low_rank_fallback_to_fisher(self, simple_model, batch_data):
        """Test that low-rank HVP falls back to the Fisher implementation"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)
        v = torch.randn(param_count)

        step_rec = StepRecord(
            step_id=1,
            eta=0.01,
            batch_id="b1",
            batch_data=batch_data
        )

        # Get result from low_rank mode (should fall back to fisher)
        cfg_low_rank = HVPConfig(mode="low_rank", device="cpu")
        hvp_low_rank = hvp_apply(v, step_rec, cfg_low_rank, simple_model)

        # Get result from fisher mode directly
        cfg_fisher = HVPConfig(mode="fisher", device="cpu")
        hvp_fisher_direct = hvp_apply(v, step_rec, cfg_fisher, simple_model)

        # They should be equal
        assert torch.allclose(hvp_low_rank, hvp_fisher_direct, atol=1e-5), \
            "low_rank fallback does not match fisher"


# ============================================================================
# Test Correction Computation
# ============================================================================

class TestCorrectionComputation:
    """Test correction computation and application"""

    def test_compute_correction_basic(self, simple_model, batch_data, hvp_config):
        """Test basic correction computation"""
        # Setup step log
        step_log = StepLog(max_size=100)
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        # Add forget step (tz=10)
        u_tz = torch.randn(param_count)
        step_log.add(StepRecord(
            step_id=10,
            eta=0.01,
            batch_id="forget",
            u=u_tz,
            batch_data=batch_data
        ))

        # Add subsequent steps
        for i in range(11, 15):
            step_log.add(StepRecord(
                step_id=i,
                eta=0.01,
                batch_id=f"b{i}",
                batch_data=batch_data
            ))

        # Compute correction
        v, audit = compute_correction(
            tz=10,
            tau=15,
            K=3,
            step_log=step_log,
            cfg=hvp_config,
            model=simple_model
        )

        assert v.shape == (param_count,)
        assert not torch.isnan(v).any()
        assert audit.tz == 10
        assert audit.tau == 15
        assert audit.K_used == 3
        assert audit.hvp_calls == 3

    def test_compute_correction_k_zero(self, simple_model, batch_data, hvp_config):
        """Test correction with K=0"""
        step_log = StepLog(max_size=100)
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        u_tz = torch.randn(param_count)
        step_log.add(StepRecord(
            step_id=10,
            eta=0.01,
            batch_id="forget",
            u=u_tz
        ))

        v, audit = compute_correction(
            tz=10,
            tau=15,
            K=0,
            step_log=step_log,
            cfg=hvp_config,
            model=simple_model
        )

        # With K=0, v should be -u_tz
        assert torch.allclose(v, -u_tz)
        assert audit.K_used == 0
        assert audit.hvp_calls == 0

    @pytest.mark.parametrize("noise_mode", ["isotropic", "subspace"])
    @pytest.mark.parametrize("bound", [None, 0.0, -1.0, float("inf"), float("nan")])
    def test_noise_rejects_missing_or_invalid_bound(
        self, simple_model, hvp_config, noise_mode, bound
    ):
        with pytest.raises(ValueError, match="delta_det"):
            compute_correction(
                tz=1,
                tau=2,
                K=0,
                step_log=None,
                initial_record=StepRecord(1, 0.01, "forget", u=torch.ones(2)),
                cfg=hvp_config,
                model=simple_model,
                epsilon=1.0,
                noise_mode=noise_mode,
                delta_det=bound,
            )

    def test_compute_correction_with_privacy_noise(self, simple_model, hvp_config):
        """Test correction computation with Phase 4 privacy noise"""
        step_log = StepLog(max_size=100)
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        u_tz = torch.randn(param_count)
        step_log.add(StepRecord(
            step_id=10,
            eta=0.01,
            batch_id="forget",
            u=u_tz
        ))

        # Compute correction with privacy noise (epsilon > 0)
        v, audit = compute_correction(
            tz=10,
            tau=15,
            K=0,
            step_log=step_log,
            cfg=hvp_config,
            model=simple_model,
            epsilon=1.0,
            delta=1e-5,
            delta_det=2.5,
        )

        # Check that noise was injected
        assert audit.noise_injected is True
        assert audit.epsilon == 1.0
        assert audit.delta == 1e-5
        assert audit.delta_cert == 2.5
        assert audit.noise_sigma > 0

        # v should NOT equal -u_tz due to noise
        assert not torch.allclose(v, -u_tz)

    def test_compute_correction_without_privacy_noise(self, simple_model, hvp_config):
        """Test correction computation without privacy noise (epsilon=0)"""
        step_log = StepLog(max_size=100)
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        u_tz = torch.randn(param_count)
        step_log.add(StepRecord(
            step_id=10,
            eta=0.01,
            batch_id="forget",
            u=u_tz
        ))

        # Compute correction without privacy noise (default epsilon=0)
        v, audit = compute_correction(
            tz=10,
            tau=15,
            K=0,
            step_log=step_log,
            cfg=hvp_config,
            model=simple_model
        )

        # Check that noise was NOT injected
        assert audit.noise_injected is False
        assert audit.epsilon == 0.0
        assert audit.noise_sigma == 0.0

        # v should equal -u_tz
        assert torch.allclose(v, -u_tz)

    def test_compute_correction_missing_step(self, simple_model, hvp_config):
        """Test correction with missing step record"""
        step_log = StepLog(max_size=100)

        with pytest.raises(ValueError, match="Step 10 not found"):
            compute_correction(
                tz=10,
                tau=15,
                K=3,
                step_log=step_log,
                cfg=hvp_config,
                model=simple_model
            )

    def test_apply_correction(self, simple_model):
        """Test applying correction to parameters"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        # Save original parameters
        original = [p.clone() for p in params]

        # Create correction vector
        v = torch.ones(param_count) * 0.1

        # Apply correction
        apply_correction(v, params)

        # Check parameters were updated
        for orig, updated in zip(original, params):
            assert not torch.allclose(orig, updated)

    def test_apply_correction_size_mismatch(self, simple_model):
        """Test apply_correction with size mismatch"""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        v = torch.ones(10)  # Wrong size

        with pytest.raises((ValueError, RuntimeError), match="(Vector size mismatch|shape .* is invalid)"):
            apply_correction(v, params)


# ============================================================================
# Test Historical Parameter Reconstruction (Paper Algorithm 1)
# ============================================================================

class TestHistoricalParameterReconstruction:
    """Test that HVP is computed at historical θ[s], not current θ[τ]."""

    def test_set_get_flat_params_roundtrip(self, simple_model):
        """Test that _set_flat_params and _get_flat_params are inverses."""
        original = _get_flat_params(simple_model).clone()
        new_params = torch.randn_like(original)
        _set_flat_params(simple_model, new_params)
        retrieved = _get_flat_params(simple_model)
        assert torch.allclose(retrieved, new_params)
        # Restore
        _set_flat_params(simple_model, original)

    def test_historical_params_used_in_hvp(self, simple_model, batch_data):
        """
        Verify that when u[t] vectors are available, HVP is computed at θ[s]
        rather than θ[τ], producing different results.

        Setup: Create a step_log with u[t] vectors that represent a non-trivial
        parameter trajectory. Then compare correction computed with and without
        historical parameter reconstruction.
        """
        # Fixed seed for deterministic, reproducible test
        rng_state = torch.get_rng_state()
        torch.manual_seed(0)
        try:
            params = [p for p in simple_model.parameters() if p.requires_grad]
            param_count = sum(p.numel() for p in params)

            # Create step log with u vectors (simulating training history)
            step_log = StepLog(max_size=100)

            # Step 10 (forget step): u[10] = θ[11] - θ[10]
            u_tz = torch.randn(param_count) * 0.01
            step_log.add(StepRecord(
                step_id=10, eta=0.01, batch_id="forget",
                u=u_tz, batch_data=batch_data
            ))

            # Steps 11-13: subsequent steps with u vectors and batch_data
            for i in range(11, 14):
                u_i = torch.randn(param_count) * 0.01
                step_log.add(StepRecord(
                    step_id=i, eta=0.01, batch_id=f"b{i}",
                    u=u_i, batch_data=batch_data
                ))

            cfg = HVPConfig(mode="fisher", damping=0.0, device="cpu")

            # Compute correction WITH historical parameters (u vectors available)
            v_historical, audit_hist = compute_correction(
                tz=10, tau=14, K=3,
                step_log=step_log, cfg=cfg, model=simple_model
            )

            # Now create a step_log WITHOUT u vectors (only for propagation steps)
            # This forces fallback to θ[τ]
            step_log_no_u = StepLog(max_size=100)
            step_log_no_u.add(StepRecord(
                step_id=10, eta=0.01, batch_id="forget",
                u=u_tz, batch_data=batch_data  # Need u for Phase 1
            ))
            for i in range(11, 14):
                step_log_no_u.add(StepRecord(
                    step_id=i, eta=0.01, batch_id=f"b{i}",
                    u=None, batch_data=batch_data  # No u -> fallback to θ[τ]
                ))

            v_current, audit_curr = compute_correction(
                tz=10, tau=14, K=3,
                step_log=step_log_no_u, cfg=cfg, model=simple_model
            )

            # Both should have done 3 HVP calls
            assert audit_hist.hvp_calls == 3
            assert audit_curr.hvp_calls == 3

            # The corrections should differ because HVP was evaluated at
            # different parameter points
            assert not torch.allclose(v_historical, v_current, atol=1e-6), \
                "Historical and current-param corrections should differ"
        finally:
            # Restore RNG state even if assertions fail
            torch.set_rng_state(rng_state)

    def test_model_params_restored_after_correction(self, simple_model, batch_data):
        """Verify model parameters are restored to θ[τ] after compute_correction."""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        # Save original θ[τ]
        theta_tau = _get_flat_params(simple_model).clone()

        # Create step log with u vectors
        step_log = StepLog(max_size=100)
        u_tz = torch.randn(param_count) * 0.01
        step_log.add(StepRecord(
            step_id=10, eta=0.01, batch_id="forget",
            u=u_tz, batch_data=batch_data
        ))
        for i in range(11, 14):
            step_log.add(StepRecord(
                step_id=i, eta=0.01, batch_id=f"b{i}",
                u=torch.randn(param_count) * 0.01,
                batch_data=batch_data
            ))

        cfg = HVPConfig(mode="fisher", damping=0.0, device="cpu")

        compute_correction(
            tz=10, tau=14, K=3,
            step_log=step_log, cfg=cfg, model=simple_model
        )

        # Model should be back to θ[τ]
        theta_after = _get_flat_params(simple_model)
        assert torch.allclose(theta_tau, theta_after, atol=1e-7), \
            "Model parameters should be restored to θ[τ] after correction"

    def test_fallback_when_u_missing(self, simple_model, batch_data):
        """When some u[t] are missing, should fall back to θ[τ] gracefully."""
        # Capture θ before to verify restoration after fallback
        theta_before = _get_flat_params(simple_model).clone()

        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        step_log = StepLog(max_size=100)
        u_tz = torch.randn(param_count) * 0.01
        step_log.add(StepRecord(
            step_id=10, eta=0.01, batch_id="forget",
            u=u_tz, batch_data=batch_data
        ))

        # Step 11 has u, but step 12 doesn't -> fallback
        step_log.add(StepRecord(
            step_id=11, eta=0.01, batch_id="b11",
            u=torch.randn(param_count) * 0.01, batch_data=batch_data
        ))
        step_log.add(StepRecord(
            step_id=12, eta=0.01, batch_id="b12",
            u=None, batch_data=batch_data  # Missing u
        ))
        step_log.add(StepRecord(
            step_id=13, eta=0.01, batch_id="b13",
            u=torch.randn(param_count) * 0.01, batch_data=batch_data
        ))

        cfg = HVPConfig(mode="fisher", damping=0.0, device="cpu")

        # Should not crash, just fall back
        v, audit = compute_correction(
            tz=10, tau=14, K=3,
            step_log=step_log, cfg=cfg, model=simple_model
        )

        assert audit.hvp_calls == 3
        assert not torch.isnan(v).any()

        # Model parameters should be restored after fallback-based correction
        theta_after = _get_flat_params(simple_model)
        assert torch.allclose(theta_before, theta_after, atol=1e-7), \
            "Model parameters should be restored after fallback correction"

    def test_k_zero_unchanged_with_historical(self, simple_model, batch_data):
        """With K=0, no propagation occurs so historical params are irrelevant."""
        params = [p for p in simple_model.parameters() if p.requires_grad]
        param_count = sum(p.numel() for p in params)

        step_log = StepLog(max_size=100)
        u_tz = torch.randn(param_count)
        step_log.add(StepRecord(
            step_id=10, eta=0.01, batch_id="forget", u=u_tz
        ))

        cfg = HVPConfig(mode="fisher", damping=0.0, device="cpu")
        v, audit = compute_correction(
            tz=10, tau=15, K=0,
            step_log=step_log, cfg=cfg, model=simple_model
        )

        assert torch.allclose(v, -u_tz)
        assert audit.K_used == 0
        assert audit.hvp_calls == 0


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
