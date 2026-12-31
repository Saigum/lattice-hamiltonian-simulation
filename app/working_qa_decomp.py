"""
Heisenberg time-evolution circuit builder
=========================================

Streamlit app for building a small open-chain Heisenberg Hamiltonian and
synthesizing a product-formula circuit for

    U(t) = exp(-i t H).

Important design choice in this version:
    The pretty visualization is generated from the SAME product-formula
    sequence that is used to build the Qiskit implementation circuit.

There is no matplotlib / pylatex / mpl circuit drawer in this app. The circuit
view is a custom SVG/HTML diagram, with a custom text fallback.

Run:
    streamlit run heisenberg_qiskit_streamlit_app.py
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from scipy.linalg import expm

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector


# -----------------------------------------------------------------------------
# Page setup + CSS
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Heisenberg time-evolution circuit builder",
    page_icon="🧲",
    layout="wide",
)

st.markdown(
    """
    <style>
    .pretty-circuit-box {
        overflow-x: auto;
        white-space: pre;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                     "Liberation Mono", "DejaVu Sans Mono", monospace;
        font-size: 0.86rem;
        line-height: 1.35;
        padding: 0.9rem 1rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(128, 128, 128, 0.28);
        background: rgba(127, 127, 127, 0.08);
        margin-bottom: 0.65rem;
    }
    .note-box {
        padding: 0.8rem 1rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: rgba(127, 127, 127, 0.07);
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Term:
    """One Pauli term c P acting on one or two qubits."""

    name: str
    pauli: str
    qubits: Tuple[int, ...]
    coeff: float
    family: str


@dataclass(frozen=True)
class SeqOp:
    """One actual exponential exp(-i tau * coeff * Pauli)."""

    term: Term
    tau: float
    step: int
    segment: str


@dataclass(frozen=True)
class CircuitColumn:
    """
    A visual / scheduling column.

    All ops in a column act on disjoint qubits, so they can be drawn vertically
    aligned. The Qiskit circuit is built by appending exactly these ops in this
    exact column order.
    """

    ops: Tuple[SeqOp, ...]
    title: str
    step: int
    segment: str


# -----------------------------------------------------------------------------
# Formatting helpers
# -----------------------------------------------------------------------------

SUBSCRIPT = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def sub_num(x: int) -> str:
    return str(x).translate(SUBSCRIPT)


def fmt_float(x: float, digits: int = 5) -> str:
    """Compact numeric formatting for gate labels."""
    if abs(x) < 5e-13:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{digits}g}"


def fmt_complex_matrix(M: np.ndarray, precision: int = 3) -> str:
    """Readable text rendering for a small complex matrix."""
    return np.array2string(
        M,
        precision=precision,
        suppress_small=True,
        max_line_width=140,
    )


def parse_float_list(text: str, expected_len: int, default: float = 0.0) -> List[float]:
    """Parse a comma-separated float list and pad/truncate to expected_len."""
    try:
        values = [float(x.strip()) for x in text.split(",") if x.strip() != ""]
    except ValueError:
        values = []

    if len(values) < expected_len:
        values = values + [default] * (expected_len - len(values))
    if len(values) > expected_len:
        values = values[:expected_len]
    return values


def sanitize_initial_state(bitstring: str, n: int) -> str:
    """Return a valid n-bit computational-basis label."""
    bitstring = bitstring.strip().replace(" ", "")
    if len(bitstring) != n or any(ch not in "01" for ch in bitstring):
        return "0" * n
    return bitstring


# -----------------------------------------------------------------------------
# Hamiltonian construction
# -----------------------------------------------------------------------------


def make_term(pauli: str, qubits: Sequence[int], coeff: float, family: str) -> Term:
    """Construct a display-friendly Term."""
    qtxt = "".join(sub_num(q) for q in qubits)
    name = f"{pauli}{qtxt}"
    return Term(name=name, pauli=pauli, qubits=tuple(qubits), coeff=float(coeff), family=family)


def build_base_columns(
    n: int,
    jx: float,
    jy: float,
    jz: float,
    z_fields: Sequence[float],
    parallel_even_odd: bool = True,
) -> List[List[Term]]:
    """
    Build the base product-formula layer order.

    The app implements one first-order layer as

        XX even pairs, XX odd pairs,
        YY even pairs, YY odd pairs,
        ZZ even pairs, ZZ odd pairs,
        local Z fields.

    This is a standard nearest-neighbor scheduling: non-overlapping pair gates
    are in the same column and can be visualized as parallel boxes.
    """
    columns: List[List[Term]] = []

    coupling_specs = [
        ("XX", jx, "XX"),
        ("YY", jy, "YY"),
        ("ZZ", jz, "ZZ"),
    ]

    for pauli, coeff, family in coupling_specs:
        if abs(coeff) < 1e-14:
            continue

        if parallel_even_odd:
            even_terms = [
                make_term(pauli, [j, j + 1], coeff, family)
                for j in range(0, n - 1, 2)
            ]
            odd_terms = [
                make_term(pauli, [j, j + 1], coeff, family)
                for j in range(1, n - 1, 2)
            ]
            if even_terms:
                columns.append(even_terms)
            if odd_terms:
                columns.append(odd_terms)
        else:
            for j in range(n - 1):
                columns.append([make_term(pauli, [j, j + 1], coeff, family)])

    z_terms = [
        make_term("Z", [j], float(zj), "Z-field")
        for j, zj in enumerate(z_fields)
        if abs(float(zj)) > 1e-14
    ]
    if z_terms:
        columns.append(z_terms)

    return columns


def flatten_terms(columns: Sequence[Sequence[Term]]) -> List[Term]:
    out: List[Term] = []
    for col in columns:
        out.extend(col)
    return out


def build_sparse_op_from_terms(n: int, terms: Sequence[Term]) -> SparsePauliOp:
    """Build a SparsePauliOp from our app-level Term objects."""
    sparse_terms = [
        (term.pauli, list(term.qubits), complex(term.coeff))
        for term in terms
        if abs(term.coeff) > 1e-14
    ]
    if not sparse_terms:
        return SparsePauliOp.from_sparse_list([("I", [0], 0.0)], num_qubits=n)
    return SparsePauliOp.from_sparse_list(sparse_terms, num_qubits=n).simplify(atol=1e-12)


def build_single_term_op(term: Term) -> SparsePauliOp:
    """Build the local cP operator for a single Term.

    This operator has len(term.qubits) qubits and is appended to exactly those
    qubits in the larger circuit.
    """
    return SparsePauliOp.from_list([(term.pauli, complex(term.coeff))]).simplify(atol=1e-12)


def hamiltonian_as_text(H: SparsePauliOp) -> str:
    """Display SparsePauliOp terms in a readable form."""
    lines = []
    for pauli, coeff in zip(H.paulis, H.coeffs):
        coeff_real = float(np.real_if_close(coeff))
        lines.append(f"{coeff_real:+.6g} * {pauli.to_label()}")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Product-formula sequence generation
# -----------------------------------------------------------------------------


def scale_base_columns(
    base_columns: Sequence[Sequence[Term]],
    tau: float,
    step: int,
    segment: str,
    reverse: bool = False,
) -> List[CircuitColumn]:
    """Turn base Term columns into actual exponential columns with time tau."""
    cols = list(base_columns)
    if reverse:
        cols = list(reversed(cols))

    out: List[CircuitColumn] = []
    for col in cols:
        terms = list(col)
        if reverse:
            # Terms in one column act on disjoint qubits, so internal order is irrelevant.
            # Keeping it reversed makes the textual sequence explicitly symmetric.
            terms = list(reversed(terms))
        ops = tuple(SeqOp(term=t, tau=tau, step=step, segment=segment) for t in terms)
        if ops:
            title = ops[0].term.family
            if len(ops) > 1:
                title += " parallel"
            out.append(CircuitColumn(ops=ops, title=title, step=step, segment=segment))
    return out


def suzuki2_columns(
    base_columns: Sequence[Sequence[Term]],
    tau: float,
    step: int,
    segment: str,
) -> List[CircuitColumn]:
    """
    Second-order symmetric product formula:

        S2(tau) = S1_forward(tau/2) S1_reverse(tau/2)
    """
    return (
        scale_base_columns(base_columns, tau / 2.0, step, segment + "a", reverse=False)
        + scale_base_columns(base_columns, tau / 2.0, step, segment + "b", reverse=True)
    )


def suzuki4_columns(
    base_columns: Sequence[Sequence[Term]],
    tau: float,
    step: int,
    segment: str,
) -> List[CircuitColumn]:
    """
    Fourth-order Suzuki construction from S2:

        S4(t) = S2(p t)^2 S2((1 - 4p)t) S2(p t)^2,
        p = 1 / (4 - 4^(1/3)).

    The middle segment has a negative time coefficient. This is normal for the
    fourth-order formula.
    """
    p = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
    pieces = [p * tau, p * tau, (1.0 - 4.0 * p) * tau, p * tau, p * tau]
    out: List[CircuitColumn] = []
    for idx, piece_tau in enumerate(pieces, start=1):
        out.extend(suzuki2_columns(base_columns, piece_tau, step, f"{segment}.{idx}"))
    return out


def build_product_formula_columns(
    base_columns: Sequence[Sequence[Term]],
    t: float,
    reps: int,
    formula_name: str,
) -> List[CircuitColumn]:
    """
    Build the exact product-formula column sequence used both for visualization
    and for the Qiskit implementation circuit.
    """
    if reps <= 0:
        raise ValueError("reps must be positive")

    dt = t / reps
    columns: List[CircuitColumn] = []

    for step in range(1, reps + 1):
        if formula_name == "LieTrotter":
            columns.extend(scale_base_columns(base_columns, dt, step, "LT", reverse=False))
        elif formula_name == "SuzukiTrotter order 2":
            columns.extend(suzuki2_columns(base_columns, dt, step, "S2"))
        elif formula_name == "SuzukiTrotter order 4":
            columns.extend(suzuki4_columns(base_columns, dt, step, "S4"))
        else:
            columns.extend(scale_base_columns(base_columns, dt, step, "LT", reverse=False))

    return columns


# -----------------------------------------------------------------------------
# Qiskit implementation circuit
# -----------------------------------------------------------------------------


def build_implementation_circuit(n: int, columns: Sequence[CircuitColumn]) -> QuantumCircuit:
    """
    Build the actual Qiskit implementation circuit from the same columns that
    are displayed by the pretty renderer.

    Each SeqOp implements exp(-i tau * coeff * P) using Qiskit's exact one-term
    PauliEvolutionGate. The product of these gates is the product-formula
    approximation.
    """
    qc = QuantumCircuit(n, name="U_pf(t)")
    for col in columns:
        for op in col.ops:
            single_h = build_single_term_op(op.term)
            gate = PauliEvolutionGate(single_h, time=op.tau)
            theta = op.tau * op.term.coeff
            gate.label = f"exp[-i {fmt_float(theta)} {op.term.name}]"
            qc.append(gate, list(op.term.qubits))
    return qc


def transpile_to_basis(qc: QuantumCircuit) -> QuantumCircuit:
    """Lower to a compact universal basis for stats and verification."""
    # decompose first so PauliEvolutionGate gets expanded before basis transpilation.
    return transpile(
        qc.decompose(reps=6),
        basis_gates=["rx", "ry", "rz", "h", "s", "sdg", "x", "cx"],
        optimization_level=0,
    )


# -----------------------------------------------------------------------------
# Custom pretty rendering: SVG + text fallback
# -----------------------------------------------------------------------------


def op_label_lines(op: SeqOp) -> Tuple[str, str]:
    theta = op.tau * op.term.coeff
    line1 = op.term.name
    line2 = f"θ={fmt_float(theta)}"
    return line1, line2


def make_svg_circuit_html(
    n: int,
    columns: Sequence[CircuitColumn],
    max_width_px: int = 2600,
) -> str:
    """Create a scrollable SVG circuit diagram for the actual implementation."""
    wire_gap = 74
    top = 70
    left = 100
    col_gap = 126
    right = 80
    box_w = 104
    one_h = 42
    pad_y = 23

    width = left + max(len(columns), 1) * col_gap + right
    height = top + (n - 1) * wire_gap + 95

    def y_for(q: int) -> int:
        return top + q * wire_gap

    svg_parts: List[str] = []
    svg_parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    svg_parts.append(
        """
        <defs>
          <style>
            .wire { stroke: #8b8f98; stroke-width: 1.5; }
            .gate { fill: #fbfbfc; stroke: #111827; stroke-width: 1.4; }
            .gateText { fill: #111827; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; text-anchor: middle; dominant-baseline: middle; }
            .smallText { fill: #374151; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; text-anchor: middle; }
            .qLabel { fill: #e5e7eb; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; text-anchor: end; dominant-baseline: middle; }
            .topText { fill: #d1d5db; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; text-anchor: middle; }
            .sep { stroke: #6b7280; stroke-width: 1; stroke-dasharray: 4 6; opacity: 0.55; }
          </style>
        </defs>
        """
    )

    # Wires and labels.
    x0 = 68
    x1 = width - 42
    for q in range(n):
        y = y_for(q)
        svg_parts.append(f'<line class="wire" x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" />')
        svg_parts.append(f'<text class="qLabel" x="{x0 - 12}" y="{y}">q_{q}</text>')

    # Step separators and titles.
    previous_step = None
    for idx, col in enumerate(columns):
        x = left + idx * col_gap
        if col.step != previous_step:
            if idx != 0:
                sx = x - col_gap / 2
                svg_parts.append(f'<line class="sep" x1="{sx}" y1="30" x2="{sx}" y2="{height - 38}" />')
            svg_parts.append(
                f'<text class="topText" x="{x}" y="28">step {col.step}</text>'
            )
            previous_step = col.step
        else:
            # Small segment title, useful for Suzuki formulas.
            if idx % 2 == 0:
                svg_parts.append(
                    f'<text class="topText" x="{x}" y="28">{html.escape(col.segment)}</text>'
                )

        svg_parts.append(
            f'<text class="topText" x="{x}" y="48">{html.escape(col.title)}</text>'
        )

        # Draw gates.
        for op in col.ops:
            qubits = list(op.term.qubits)
            q_min = min(qubits)
            q_max = max(qubits)
            y_min = y_for(q_min)
            y_max = y_for(q_max)
            if len(qubits) == 1:
                rect_h = one_h
                rect_y = y_min - rect_h / 2
            else:
                rect_h = (y_max - y_min) + 2 * pad_y
                rect_y = y_min - pad_y
            rect_x = x - box_w / 2

            line1, line2 = op_label_lines(op)
            svg_parts.append(
                f'<rect class="gate" x="{rect_x}" y="{rect_y}" width="{box_w}" height="{rect_h}" rx="8" />'
            )
            cy = rect_y + rect_h / 2
            svg_parts.append(
                f'<text class="gateText" x="{x}" y="{cy - 8}">{html.escape(line1)}</text>'
            )
            svg_parts.append(
                f'<text class="smallText" x="{x}" y="{cy + 11}">{html.escape(line2)}</text>'
            )

    svg_parts.append("</svg>")
    svg = "".join(svg_parts)

    # The wrapper is dark-friendly. The SVG itself uses black gates on white boxes
    # because that remains legible in both light and dark Streamlit themes.
    return f"""
    <div style="overflow-x:auto; overflow-y:hidden; width:100%; max-width:{max_width_px}px;
                border:1px solid rgba(128,128,128,0.25); border-radius:12px;
                padding:8px; background:#0f1117;">
      {svg}
    </div>
    """


def make_actual_sequence_text(columns: Sequence[CircuitColumn]) -> str:
    """Pretty non-wrapping text fallback corresponding to the actual implementation."""
    lines: List[str] = []
    last_step = None
    for cidx, col in enumerate(columns, start=1):
        if col.step != last_step:
            if lines:
                lines.append("")
            lines.append(f"step {col.step}")
            lines.append("─" * 72)
            last_step = col.step

        header = f"  column {cidx:03d} | {col.segment:<6} | {col.title}"
        lines.append(header)
        for op in col.ops:
            theta = op.tau * op.term.coeff
            qtxt = ",".join(f"q{q}" for q in op.term.qubits)
            lines.append(
                f"      {op.term.name:<8} on ({qtxt:<7}) : exp[-i * {fmt_float(theta):>10} * {op.term.name}]"
            )
    return "\n".join(lines)


def render_pretty_text_block(text: str):
    st.markdown(
        f'<div class="pretty-circuit-box">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Verification helpers
# -----------------------------------------------------------------------------


def exact_unitary_from_hamiltonian(H: SparsePauliOp, t: float) -> np.ndarray:
    """Dense exact unitary exp(-i t H). Only suitable for small n."""
    return expm(-1j * t * H.to_matrix())


def remove_global_phase(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Return U multiplied by a global phase so phase * U ≈ V."""
    overlap = np.vdot(V.reshape(-1), U.reshape(-1))
    if abs(overlap) < 1e-15:
        return U
    phase = np.conj(overlap / abs(overlap))
    return phase * U


def phase_adjusted_operator_error(U_impl: np.ndarray, U_exact: np.ndarray) -> float:
    """Spectral-norm error after removing irrelevant global phase."""
    U_aligned = remove_global_phase(U_impl, U_exact)
    return float(np.linalg.norm(U_aligned - U_exact, ord=2))


def state_fidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    """Pure-state fidelity |<a|b>|^2."""
    return float(abs(np.vdot(psi_a, psi_b)) ** 2)


def verify_circuit(
    H: SparsePauliOp,
    impl_qc: QuantumCircuit,
    t: float,
    initial_state: str,
) -> Dict[str, float]:
    """Compare the product-formula circuit against exact exp(-iHt)."""
    U_impl = Operator(impl_qc).data
    U_exact = exact_unitary_from_hamiltonian(H, t)

    op_error = phase_adjusted_operator_error(U_impl, U_exact)

    psi0 = Statevector.from_label(initial_state)
    psi_impl = psi0.evolve(impl_qc).data
    psi_exact = U_exact @ psi0.data
    fid = state_fidelity(psi_impl, psi_exact)

    return {
        "phase_adjusted_operator_error": op_error,
        "state_fidelity": fid,
    }


# -----------------------------------------------------------------------------
# Exact 2-qubit block helper
# -----------------------------------------------------------------------------


def two_qubit_heisenberg_block_unitary(
    jx: float,
    jy: float,
    jz: float,
    z0: float,
    z1: float,
    tau: float,
) -> Tuple[SparsePauliOp, np.ndarray]:
    """
    Exact 2-qubit unitary for

        H2 = Jx XX + Jy YY + Jz ZZ + z0 Z0 + z1 Z1.

    The returned matrix is in Qiskit's computational basis ordering.
    """
    terms = [
        ("XX", [0, 1], complex(jx)),
        ("YY", [0, 1], complex(jy)),
        ("ZZ", [0, 1], complex(jz)),
        ("Z", [0], complex(z0)),
        ("Z", [1], complex(z1)),
    ]
    H2 = SparsePauliOp.from_sparse_list(terms, num_qubits=2).simplify(atol=1e-12)
    return H2, expm(-1j * tau * H2.to_matrix())


# -----------------------------------------------------------------------------
# Sidebar UI
# -----------------------------------------------------------------------------

st.sidebar.header("Hamiltonian parameters")

n = st.sidebar.slider("number of qubits / spins n", min_value=2, max_value=8, value=4, step=1)

jx = st.sidebar.number_input("Jx coefficient for XX", value=1.0, step=0.1, format="%.6f")
jy = st.sidebar.number_input("Jy coefficient for YY", value=1.0, step=0.1, format="%.6f")
jz = st.sidebar.number_input("Jz coefficient for ZZ", value=1.0, step=0.1, format="%.6f")

z_default = ",".join(["0.2" if i % 2 == 0 else "-0.2" for i in range(n)])
z_text = st.sidebar.text_input("z_j fields, comma-separated", value=z_default)
z_fields = parse_float_list(z_text, expected_len=n, default=0.0)

st.sidebar.header("Evolution parameters")

evolution_time = st.sidebar.number_input("evolution time t", value=0.25, min_value=0.0, step=0.05, format="%.6f")

formula_name = st.sidebar.selectbox(
    "product formula",
    ["LieTrotter", "SuzukiTrotter order 2", "SuzukiTrotter order 4"],
    index=0,
)

trotter_reps = st.sidebar.slider("Trotter repetitions", min_value=1, max_value=16, value=4, step=1)

parallel_even_odd = st.sidebar.checkbox(
    "parallelize disjoint nearest-neighbor gates in the view/implementation",
    value=True,
)

initial_state = st.sidebar.text_input("initial state bitstring", value="0" * n)
initial_state = sanitize_initial_state(initial_state, n)

st.sidebar.header("Rendering")

render_mode = st.sidebar.radio(
    "circuit view",
    ["Pretty SVG: actual product formula", "Pretty text: actual product formula", "Qiskit text: implementation circuit", "Qiskit text: decomposed basis circuit"],
    index=0,
)

max_svg_width = st.sidebar.slider("SVG viewport width", min_value=900, max_value=3600, value=2400, step=100)


# -----------------------------------------------------------------------------
# Main app
# -----------------------------------------------------------------------------

st.title("Heisenberg time-evolution circuit builder")
st.caption(
    "Build and verify a product-formula approximation to "
    "U(t) = exp(-i t H) for a small open-chain Heisenberg model."
)

left_col, right_col = st.columns([3.2, 1.2])

base_columns = build_base_columns(
    n=n,
    jx=jx,
    jy=jy,
    jz=jz,
    z_fields=z_fields,
    parallel_even_odd=parallel_even_odd,
)
base_terms = flatten_terms(base_columns)
H = build_sparse_op_from_terms(n, base_terms)

pf_columns = build_product_formula_columns(
    base_columns=base_columns,
    t=evolution_time,
    reps=trotter_reps,
    formula_name=formula_name,
)
impl_qc = build_implementation_circuit(n, pf_columns)
compiled_qc = transpile_to_basis(impl_qc)

with left_col:
    st.subheader("Hamiltonian")
    st.latex(
        r"H = \sum_{j=0}^{n-2}\left(J_x X_jX_{j+1} + J_y Y_jY_{j+1} + J_z Z_jZ_{j+1}\right)"
        r" + \sum_{j=0}^{n-1} z_j Z_j"
    )

    with st.expander("Show SparsePauliOp terms", expanded=True):
        st.code(hamiltonian_as_text(H), language="text")

    st.subheader("Actual product-formula circuit")
    st.markdown(
        """
        <div class="note-box">
        This is generated from the
        exact product-formula sequence that is used to build the Qiskit implementation circuit.
        Each box is one implemented exponential of the form <code>exp[-i θ P]</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if render_mode == "Pretty SVG: actual product formula":
        html_doc = make_svg_circuit_html(n=n, columns=pf_columns, max_width_px=max_svg_width)
        # Height scales with qubit count. The HTML itself scrolls horizontally.
        components.html(html_doc, height=110 + 74 * n, scrolling=True)
    elif render_mode == "Pretty text: actual product formula":
        render_pretty_text_block(make_actual_sequence_text(pf_columns))
    elif render_mode == "Qiskit text: implementation circuit":
        # fold=-1 prevents Qiskit's text drawer from inserting broken continuation arrows.
        st.code(str(impl_qc.draw(output="text", fold=-1)), language="text")
    else:
        st.code(str(compiled_qc.draw(output="text", fold=-1)), language="text")

    with st.expander("Show the exact implementation sequence as text"):
        render_pretty_text_block(make_actual_sequence_text(pf_columns))

    with st.expander("Exact size-2 block unitary"):
        st.markdown(
            "For a 2-qubit block, there absolutely **is** a concrete 4×4 unitary. "
            "The only reason the paper talks about oracles is that it is proving a general "
            "black-box sparse-Hamiltonian algorithm. For this explicit Heisenberg chain, "
            "we can just write down local Pauli terms."
        )
        block_tau = evolution_time / trotter_reps if trotter_reps > 0 else evolution_time
        pair_index = st.selectbox("pair/block", list(range(n - 1)), format_func=lambda j: f"qubits ({j}, {j + 1})")
        use_pair_fields = st.checkbox("include this pair's local z fields in the 2-qubit block", value=True)
        z0 = z_fields[pair_index] if use_pair_fields else 0.0
        z1 = z_fields[pair_index + 1] if use_pair_fields else 0.0
        H2, U2 = two_qubit_heisenberg_block_unitary(jx, jy, jz, z0, z1, block_tau)
        st.write(f"Using τ = t / reps = `{fmt_float(block_tau)}`")
        st.code("H2 terms:\n" + hamiltonian_as_text(H2), language="text")
        st.code("U2 = exp(-i τ H2):\n" + fmt_complex_matrix(U2, precision=3), language="text")

with right_col:
    st.subheader("Circuit statistics")

    stats = {
        "product_formula": formula_name,
        "num_product_columns": len(pf_columns),
        "num_exponential_boxes": sum(len(c.ops) for c in pf_columns),
        "implementation_depth": compiled_qc.depth(),
        "implementation_size": compiled_qc.size(),
        "implementation_gate_counts": dict(compiled_qc.count_ops()),
    }
    st.json(stats)

    st.subheader("Verification against exact expm")

    if n > 6:
        st.warning(
            "Exact dense verification is disabled for n > 6 because expm on a "
            "2^n × 2^n matrix becomes expensive. Reduce n to verify exactly."
        )
    else:
        try:
            metrics = verify_circuit(H, impl_qc, evolution_time, initial_state)
            st.metric(
                "phase-adjusted operator error",
                f"{metrics['phase_adjusted_operator_error']:.3e}",
            )
            st.metric(
                "state fidelity",
                f"{metrics['state_fidelity']:.12f}",
            )
            st.caption(
                "Increase Trotter repetitions or use a higher-order Suzuki formula; "
                "the operator error should generally decrease."
            )
        except Exception as exc:
            st.error(f"Verification failed: {exc}")

    st.subheader("Current parameters")
    st.json(
        {
            "n": n,
            "Jx": jx,
            "Jy": jy,
            "Jz": jz,
            "z_fields": z_fields,
            "evolution_time": evolution_time,
            "product_formula": formula_name,
            "trotter_reps": trotter_reps,
            "initial_state": initial_state,
            "parallel_even_odd": parallel_even_odd,
        }
    )

st.divider()

st.markdown(
    """
### What the boxes mean

Each displayed box is an actual gate inserted into the implementation circuit:

\[
\exp(-i\,\theta P), \qquad \theta = \tau c,
\]

where `c` is the coefficient of the Pauli term and `τ` is the product-formula
substep time. For example, an `XX₀₁` box with `θ=0.0625` means

\[
\exp(-i\,0.0625\,X_0X_1).
\]

For `n=4`, the Hamiltonian acts on a 16-dimensional Hilbert space, so the full
unitary is a 16×16 matrix. Each nearest-neighbor 2-qubit block is a 4×4 unitary.
The app shows one such exact 4×4 block in the expander above.

The oracle-based implementation in the paper is for a **general sparse matrix**
Hamiltonian accessed as a black box. For this local Heisenberg chain, we do not
need those oracles: the Hamiltonian is explicitly given as Pauli strings, so the
circuit can be built directly from local Pauli exponentials.
"""
)
