# Lattice Hamiltonian Simulation by Lieb-Robinson Decomposition: A Study and Reproduction

Course project for Quantum Algorithms by **Rijul Saigal, Sairam Narendra Babu and Harshvardhan Pandey** (April 2026).

This repository studies and reproduces parts of the algorithm of Haah, Hastings, Kothari and Low, *Quantum Algorithm for Simulating Real Time Evolution of Lattice Hamiltonians* ([arXiv:1801.03922](https://arxiv.org/abs/1801.03922); SIAM Journal on Computing 52(6), 2021). The algorithm and its optimality proof are theirs. We do not propose a new algorithm. Our contribution is a written walkthrough of their argument, a T-gate cost script, and an interactive circuit builder.

**Live app:** https://qc-rt-circuitbuilder.streamlit.app/ (also linked from https://saigum.github.io/heisenberg-app/)

## Summary

Simulating the time evolution of quantum systems was one of the earliest motivations for quantum computing, yet for a lattice of n qubits evolved for time T the truncated Taylor series method costs O(n²T polylog(nT/ε)) gates once each O(n) gate oracle query is counted. Haah, Hastings, Kothari and Low showed that geometric locality removes this extra factor of n. Because a local Hamiltonian spreads information at a bounded Lieb-Robinson velocity, the evolution of the whole lattice can be cut into overlapping blocks that are evolved forward, while each overlap is evolved backward to cancel the double counting. Our report works through the lemmas behind this decomposition, the resulting cost of O(Tn polylog(Tn/ε)) two-qubit gates at depth O(T polylog(Tn/ε)), and the matching lower bound of Ω̃(Tn) gates. We also estimate T-gate counts for the 1D Heisenberg model and built a Qiskit app that compiles and checks the decomposed circuits for small chains. The report concludes that, for the 1D Heisenberg model in a non-homogeneous field, the T-gate advantage over quantum signal processing appears only above about 100 qubits (ε = 10⁻³, ℓ = 7).

## Motivation

Product formulas (Trotterization) and linear combinations of unitaries write a Hamiltonian as a sum of few-body terms. They exploit locality in that sense, but they do not use the geometry of a lattice when bounding the cost. This matters for lattice Hamiltonians, where each term acts only on qubits within unit distance of each other, and most of all for systems with a large spacetime volume nT. Prior methods did not combine a linear dependence on n with a polylogarithmic dependence on 1/ε.

The Lieb-Robinson bound is the key observation. Two distant regions of a lattice cannot influence each other much within a short time, so the evolution of a region depends, up to an error that decays exponentially in distance, only on nearby terms. For a 1D chain split into a block A and a block Y ∪ B that overlap on Y,

```
e^{-itH}  ≈  e^{-itH_{Y∪B}} · e^{+itH_Y} · e^{-itH_A}
```

with error O(e^{-μℓ}), where ℓ is the length of the overlap. Repeating the split along the chain, and then along each of the D dimensions, leaves O((L/ℓ)^D) small blocks. Each block can be simulated with any existing method, for example quantum signal processing.

## What the report covers

The full report is [`report/QA_Final_Report.pdf`](report/QA_Final_Report.pdf) (11 pages).

1. **Problem setup.** Hamiltonian simulation with error measured in spectral norm, and the definition of a geometrically local Hamiltonian on a D-dimensional lattice.
2. **Related work.** Trotterization, higher-order product formulas, linear combinations of unitaries, and the truncated Taylor series method.
3. **Lemmas.** The interaction-picture lemma (with our own proof of the bound ‖U_A − U_B‖ ≤ tδ), the Lieb-Robinson bound, and the three-region lemma that justifies the forward, backward, forward decomposition.
4. **Algorithm.** The 1D overlapping-block decomposition (Figure 1 of the report) and its extension to D dimensions, giving error O(e^{-μℓ} D L^D / ℓ), ℓ = O(log(TL/ε)), and a total gate count of O(Tn polylog(Tn/ε)).
5. **Optimality.** Any depth-T circuit of local 2-qubit gates is the evolution of a piecewise constant 1D Hamiltonian; depth-T circuits compute at least 2^{Ω̃(Tn)} Boolean functions; G non-local gates compute at most 2^{Õ(G log n)}. Together these give a lower bound of Ω̃(Tn) gates for n ≤ T ≤ 2^n, and Ω̃(T²) when T ≤ n.

## Findings

From the report's conclusion:

- The decomposition is a generic framework. Any subroutine can be used to simulate the local blocks, chosen to fit the cost model at hand.
- The decomposition error carries a prefactor of e^{v_LR t}, which the analysis treats as constant because each step evolves for time O(1). Long evolution times must therefore be sliced, U(T) = U(t_M, t_{M−1}) ⋯ U(t_1, 0), and the decomposition applied to each slice.
- For the 1D Heisenberg model in a non-homogeneous magnetic field, the T-gate improvement over quantum signal processing (Low and Chuang) appears only for more than about 100 qubits, at ε = 10⁻³ and overlap ℓ = 7.
- So the algorithm cannot be applied directly to long-time simulations or to small systems, which makes it a fairly niche method in practice.

## T-gate count script

[`code/TgateComplexity.py`](code/TgateComplexity.py) estimates T-gate counts for the 1D Heisenberg model with T = n. It uses the Lieb-Robinson error fit from Figure 2 of Haah et al., ε_LR = α (tβ / (ℓ + γ))^(ℓ + γ) with α = 0.175, β = 7.9, γ = 0.95, and compares three costs:

- Lieb-Robinson decomposition plus QSP on each block, for ℓ = 7, 8, 9;
- QSP on the whole chain without decomposition;
- an optimized Trotter estimate.

Run it from the repository root (needs `numpy` and `matplotlib`):

```bash
pip install numpy matplotlib
python code/TgateComplexity.py
```

It does two things:

1. Prints a step-by-step walkthrough for n = 50, ℓ = 7, ε = 10⁻³: the block evolution time, the number of blocks, the QSP order and T gates per block, and the totals for the three methods.
2. Plots T-gate count against system size (n = 10 to 200, ε = 10⁻³), saves it as `figure3_reproduction.png` in the **current working directory**, and calls `plt.show()`. On a machine without a display, set `MPLBACKEND=Agg`.

The committed output is below.

![T-gate count against system size for the 1D Heisenberg model, T = n, ε = 0.001](code/figure3_reproduction.png)

This figure is an attempted reproduction of Figure 3 of Haah et al. under the script's simplified cost model. It does **not** show the crossover described in the report: across n = 10 to 200, the Lieb-Robinson plus QSP curves stay above both baselines, and the walkthrough for n = 50 prints about 7.6 million T gates for the decomposition against about 0.95 million for Trotter and 6,400 for whole-chain QSP. The report's 100-qubit conclusion should not be read off this plot. See Limitations.

## Interactive app

[`app/heisenberg_qiskit_streamlit_app.py`](app/heisenberg_qiskit_streamlit_app.py) is a Streamlit app that builds an open-chain Heisenberg Hamiltonian

```
H = Σ_{j=0}^{n-2} (J_x X_j X_{j+1} + J_y Y_j Y_{j+1} + J_z Z_j Z_{j+1}) + Σ_{j=0}^{n-1} z_j Z_j
```

and synthesizes a Qiskit product-formula circuit for U(T) = exp(−iTH). In the sidebar you can set:

- the chain length (2 to 10 qubits), the couplings J_x, J_y, J_z and the site fields z_j;
- the total time T, the number of time slices, the product formula (Lie-Trotter, or Suzuki-Trotter of order 2 or 4) and the repetitions per block;
- a **Lieb-Robinson block decomposition toggle**, with a recursive split depth and an overlap size ℓ.

The app draws the circuit from the same block sequence used to build the Qiskit circuit. It checks the result against the exact unitary (computed with `scipy.linalg.expm`), reporting the phase-adjusted operator error and the state fidelity for a chosen initial bitstring. It also compares gate counts for the direct, time-sliced and block-decomposed circuits, with a Clifford+T estimate that assigns a user-set T cost to each arbitrary-angle Rz.

Run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/heisenberg_qiskit_streamlit_app.py
```

[`app/working_qa_decomp.py`](app/working_qa_decomp.py) is an earlier version of the same app, without the block decomposition (chains of up to 8 qubits).

## Repository layout

```
.
├── README.md
├── report/
│   ├── QA_Final_Report.pdf       final report (11 pages)
│   ├── main.tex                  LaTeX source (earlier draft, see note)
│   └── references.bib
├── code/
│   ├── TgateComplexity.py        T-gate count comparison
│   └── figure3_reproduction.png  output of the script
└── app/
    ├── heisenberg_qiskit_streamlit_app.py   Streamlit circuit builder
    ├── working_qa_decomp.py                 earlier version of the app
    └── requirements.txt
```

**Note on the LaTeX source.** `report/main.tex` is an earlier draft of the report. It does not contain the final version's 1D decomposition figure, the D-dimensional error analysis, the full optimality section or the conclusions, and `references.bib` lists only part of the final bibliography. The PDF is the reference version.

## Limitations

- This is a study of an existing algorithm. The theorems, the decomposition and the optimality argument are due to Haah, Hastings, Kothari and Low.
- The T-gate script uses rough cost models. Its QSP cost function `qsp_tgate_count` does not use its evolution-time argument, so the whole-chain QSP baseline does not grow with T even though T = n, and is likely an underestimate. Its outputs disagree with the report's crossover conclusion, as noted above.
- The app computes the exact unitary as a dense matrix, so it is limited to small chains (at most 10 qubits). Its Clifford+T numbers are estimates, since arbitrary-angle rotations need approximate synthesis.
- The decomposition needs time slicing for long evolution times, and its advantage appears only for large systems (see Findings).

## Citation

The algorithm studied here:

```bibtex
@article{Haah_2021,
  title   = {Quantum Algorithm for Simulating Real Time Evolution of Lattice Hamiltonians},
  author  = {Haah, Jeongwan and Hastings, Matthew B. and Kothari, Robin and Low, Guang Hao},
  journal = {SIAM Journal on Computing},
  volume  = {52},
  number  = {6},
  pages   = {FOCS18-250--FOCS18-284},
  year    = {2021},
  doi     = {10.1137/18M1231511},
  note    = {arXiv:1801.03922}
}
```

## Authors

Rijul Saigal, Sairam Narendra Babu and Harshvardhan Pandey.
