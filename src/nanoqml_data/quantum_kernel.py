"""Dependency-free exact statevector feature maps and kernel diagnostics."""

from __future__ import annotations

import numpy as np


FEATURE_MAPS = ("angle", "reupload", "zz", "phase_coupling")


def scale_angles(features: np.ndarray, angle_scale: float = 1.0) -> np.ndarray:
    """Smoothly bound standardized/PCA features to rotation angles."""
    if angle_scale <= 0:
        raise ValueError("angle_scale must be positive")
    return angle_scale * np.pi * np.tanh(np.asarray(features, dtype=float) / 3.0)


def _apply_ry(states: np.ndarray, qubit: int, theta: np.ndarray) -> None:
    size = states.shape[1]
    mask = 1 << qubit
    zero = np.flatnonzero((np.arange(size) & mask) == 0)
    one = zero | mask
    a, b = states[:, zero].copy(), states[:, one].copy()
    c, s = np.cos(theta / 2.0)[:, None], np.sin(theta / 2.0)[:, None]
    states[:, zero] = c * a - s * b
    states[:, one] = s * a + c * b


def _apply_rz(states: np.ndarray, qubit: int, theta: np.ndarray) -> None:
    basis = np.arange(states.shape[1])
    signs = np.where((basis & (1 << qubit)) == 0, -1.0, 1.0)
    states *= np.exp(0.5j * theta[:, None] * signs[None, :])


def _apply_h(states: np.ndarray, qubit: int) -> None:
    size = states.shape[1]
    mask = 1 << qubit
    zero = np.flatnonzero((np.arange(size) & mask) == 0)
    one = zero | mask
    a, b = states[:, zero].copy(), states[:, one].copy()
    states[:, zero] = (a + b) / np.sqrt(2.0)
    states[:, one] = (a - b) / np.sqrt(2.0)


def _apply_cnot(states: np.ndarray, control: int, target: int) -> None:
    basis = np.arange(states.shape[1])
    permutation = np.where((basis & (1 << control)) != 0, basis ^ (1 << target), basis)
    states[:] = states[:, permutation]


def _apply_rzz(states: np.ndarray, left: int, right: int, theta: np.ndarray) -> None:
    basis = np.arange(states.shape[1])
    z_left = np.where((basis & (1 << left)) == 0, 1.0, -1.0)
    z_right = np.where((basis & (1 << right)) == 0, 1.0, -1.0)
    states *= np.exp(-0.5j * theta[:, None] * (z_left * z_right)[None, :])


def _column(angles: np.ndarray, position: int) -> np.ndarray:
    return angles[:, position % angles.shape[1]]


def feature_map_states(
    features: np.ndarray, qubits: int, depth: int, feature_map: str,
    angle_scale: float = 1.0,
) -> np.ndarray:
    """Encode rows as exact statevectors using a fixed, non-trainable circuit."""
    if feature_map not in FEATURE_MAPS:
        raise ValueError(f"Unknown feature map: {feature_map}")
    if qubits <= 0 or qubits > 14 or depth <= 0:
        raise ValueError("qubits must be 1--14 and depth must be positive")
    angles = scale_angles(features, angle_scale)
    if angles.ndim != 2 or angles.shape[1] == 0:
        raise ValueError("features must be a nonempty 2-D matrix")
    states = np.zeros((len(angles), 1 << qubits), dtype=np.complex128)
    states[:, 0] = 1.0

    if feature_map in {"zz", "phase_coupling"}:
        for q in range(qubits):
            _apply_h(states, q)

    for layer in range(depth):
        offset = layer * qubits
        if feature_map == "angle":
            for q in range(qubits):
                _apply_ry(states, q, _column(angles, offset + q))
        elif feature_map == "reupload":
            for q in range(qubits):
                _apply_ry(states, q, _column(angles, offset + q))
            if qubits > 1:
                for q in range(qubits - 1):
                    _apply_cnot(states, q, q + 1)
                _apply_cnot(states, qubits - 1, 0)
        else:
            for q in range(qubits):
                _apply_rz(states, q, _column(angles, offset + q))
            if qubits > 1:
                for q in range(qubits):
                    left, right = q, (q + 1) % qubits
                    theta = _column(angles, offset + q) * _column(angles, offset + q + 1) / np.pi
                    _apply_rzz(states, left, right, theta)
            if layer + 1 < depth:
                for q in range(qubits):
                    _apply_h(states, q)
    norms = np.linalg.norm(states, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-10):
        raise RuntimeError("Feature-map simulation produced non-normalized states")
    return states


def quantum_kernel(left_states: np.ndarray, right_states: np.ndarray | None = None) -> np.ndarray:
    if right_states is None:
        right_states = left_states
    return np.abs(left_states @ right_states.conj().T) ** 2


def kernel_diagnostics(kernel: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    k = np.asarray(kernel, dtype=float)
    y = np.asarray(labels)
    if k.shape != (len(y), len(y)):
        raise ValueError("Training kernel and label sizes differ")
    n = len(y)
    center = np.eye(n) - np.ones((n, n)) / n
    kc = center @ k @ center
    target = (y[:, None] == y[None, :]).astype(float)
    yc = center @ target @ center
    denom = np.linalg.norm(kc) * np.linalg.norm(yc)
    alignment = float(np.sum(kc * yc) / denom) if denom > 0 else 0.0
    eigenvalues = np.linalg.eigvalsh((k + k.T) / 2.0)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    probabilities = eigenvalues / max(eigenvalues.sum(), 1e-15)
    nonzero = probabilities[probabilities > 0]
    effective_rank = float(np.exp(-np.sum(nonzero * np.log(nonzero))))
    off_diagonal = k[~np.eye(n, dtype=bool)]
    return {
        "kernel_target_alignment": alignment,
        "effective_rank": effective_rank,
        "largest_eigenvalue_fraction": float(probabilities[-1]),
        "off_diagonal_mean": float(off_diagonal.mean()),
        "off_diagonal_variance": float(off_diagonal.var()),
    }


def resource_estimate(qubits: int, depth: int, feature_map: str) -> dict[str, int]:
    if feature_map == "angle":
        single, two = qubits * depth, 0
    elif feature_map == "reupload":
        single, two = qubits * depth, (qubits if qubits > 1 else 0) * depth
    else:
        single = qubits + qubits * depth + (qubits * (depth - 1) if depth > 1 else 0)
        two = (qubits if qubits > 1 else 0) * depth
    return {
        "qubits": qubits, "data_reupload_depth": depth,
        "single_qubit_gates": single, "two_qubit_gates": two,
        "statevector_dimension": 1 << qubits,
    }
