import numpy as np
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# Constants from the paper's numerical fit
# (Figure 2: epsilon_LR = alpha * (t*beta / (ell+gamma))^(ell+gamma))
# ─────────────────────────────────────────────
LR_ALPHA = 0.175
LR_BETA  = 7.9
LR_GAMMA = 0.95

def lr_error(ell: int, t: float) -> float:
    """
    Lieb-Robinson decomposition error for a single m=1 split,
    from the numerical fit in Figure 2 of Haah et al.
    
    Args:
        ell: overlap size (number of sites)
        t:   evolution time of each block (O(1))
    """
    exponent = ell + LR_GAMMA
    base = (t * LR_BETA) / (ell + LR_GAMMA)
    return LR_ALPHA * (base ** exponent)

def qsp_tgate_count(n_sites: int, t: float, eps: float) -> int:
    """
    T-gate count for QSP (quantum signal processing) simulation
    of an n-site block for time t to error eps.
    
    From Appendix E: uses Jacobi-Anger expansion truncated at order q,
    where the error is ~32*(alpha*t)^q / (2^q * q!).
    
    Rough estimate: q ~ log(1/eps), and each QSP query costs O(n) T-gates.
    We use: T_gates ≈ 2 * q * 4 * n_sites * ceil(alpha_norm * t)
    where alpha_norm = 4 * n_sites (operator norm of H for Heisenberg).
    """
    alpha_norm = 4 * n_sites          # sum of |h_j| coefficients
    q = int(np.ceil(np.log(32.0 / eps) / np.log(2))) + 1
    # Each QSP step costs O(n) Clifford+T gates; T fraction ~constant
    t_per_query = 4 * n_sites         # rough T-gate count per oracle call
    return 2 * q * t_per_query

def trotter_tgate_count(n_sites: int, T: float, eps: float) -> int:
    """
    T-gate count for Lie-Trotter-Suzuki simulation (optimized over order/step).
    
    From [CMN+17] benchmark: for 5th-order Trotter the cost scales as
        O(n * (n*T/eps)^(1/5) * T)
    so for T = n:  O(n^(1 + 6/5) / eps^(1/5))
    which is ~O(n^3) for fixed eps when T=n.
    """
    r = (n_sites * T / eps) ** (1.0 / 5.0)      # number of Trotter steps
    gates_per_step = 4 * n_sites                  # each 2-qubit exp costs ~4 T-gates
    return int(5 * gates_per_step * r * T)

def lr_qsp_tgate_count(
    n_sites: int,
    T: float,
    ell: int,
    eps: float,
    verbose: bool = False
) -> dict:
    """
    T-gate count for the Lieb-Robinson + QSP algorithm of Haah et al.
    
    The algorithm decomposes e^{-iHT} into m blocks via Lieb-Robinson bounds,
    then simulates each block with QSP.
    
    Steps:
        1. Choose block evolution time t such that LR error per block ~ eps/(3m)
        2. Number of blocks: m = 2*T*n / (t * ell)   [from Eq.(12)/(13)]
        3. Each block is on ~ell sites, simulated to accuracy eps_block = eps/(3m)
        4. Total: m * qsp_cost(ell, t, eps_block)
    
    Returns a dict with gate count and intermediate quantities.
    """
    # Solve for block evolution time t:
    # We need lr_error(ell, t) <= eps / (3*m), where m = 2*T*n/(t*ell)
    # Iterate to find consistent (t, m) pair
    t = 1.0      # start with t = O(1)
    for _ in range(100):
        m = max(1, int(np.ceil(2 * T * n_sites / (t * ell))))
        eps_lr_budget = eps / 3.0          # half the error budget to LR
        eps_block     = eps / (3.0 * m)    # remaining budget per QSP block

        # Check if LR error is within budget; if not, shrink t
        err = lr_error(ell, t)
        if err > eps_lr_budget / m:
            t *= 0.9
        else:
            break   # converged

    t = max(t, 1e-3)
    m = max(1, int(np.ceil(2 * T * n_sites / (t * ell))))
    eps_block = max(eps / (3.0 * m), 1e-15)

    # Cost of simulating each small block (size ~ell) with QSP
    block_cost = qsp_tgate_count(ell, t, eps_block)
    total_cost = m * block_cost

    result = {
        "total_T_gates": total_cost,
        "num_blocks":    m,
        "block_size":    ell,
        "block_time":    round(t, 4),
        "eps_per_block": eps_block,
        "lr_error":      lr_error(ell, t),
    }
    if verbose:
        print(f"n={n_sites}, T={T:.1f}, ell={ell}, eps={eps}")
        for k, v in result.items():
            print(f"  {k}: {v:.4g}")
    return result

# ─────────────────────────────────────────────
# Reproduce Figure 3: T-gate count vs system size
# ─────────────────────────────────────────────
def plot_figure3(eps=1e-3, alpha=1.0, ell_values=(7, 8, 9)):
    sizes = list(range(10, 210, 5))
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    colors = {7: 'steelblue', 8: 'darkorange', 9: 'seagreen'}
    
    # LR + QSP curves
    for ell in ell_values:
        costs = []
        for n in sizes:
            T = alpha * n
            r = lr_qsp_tgate_count(n, T, ell, eps)
            costs.append(r["total_T_gates"])
        ax.plot(sizes, costs, color=colors[ell], marker='o', markersize=4,
                linewidth=1.5, label=f'ℓ = {ell}')
    
    # QSP-only baseline: O(n^3) complexity
    qsp_only = [qsp_tgate_count(n, alpha * n, eps) for n in sizes]
    ax.plot(sizes, qsp_only, color='tomato', linestyle='--', linewidth=1.5,
            marker='o', markersize=4, label='QSP only (no decomp)')
    
    # Trotter baseline
    trotter = [trotter_tgate_count(n, alpha * n, eps) for n in sizes]
    ax.plot(sizes, trotter, color='black', linewidth=1.5,
            marker='o', markersize=4, label='Trotter (opt.)')
    
    ax.set_xlabel('System size (n)', fontsize=12)
    ax.set_ylabel('T gate count', fontsize=12)
    ax.set_title(f'T-gate count: 1D Heisenberg, T=n, ε={eps}', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig('figure3_reproduction.png', dpi=150)
    plt.show()

# ─────────────────────────────────────────────
# Walk through: step-by-step for a single system
# ─────────────────────────────────────────────
def heisenberg_lr_walkthrough(n=50, ell=7, eps=1e-3):
    """
    Detailed walk-through of the LR decomposition for the 1D Heisenberg model:
    
        H = sum_{j=0}^{n-2} (X_j X_{j+1} + Y_j Y_{j+1} + Z_j Z_{j+1} + h_j Z_j)
    
    The algorithm decomposes e^{-iHT} with T = n into blocks using Eq. (12):
    
        e^{-itH} ≈ e^{-it H_{j<b}} · e^{+it H_{a<=j<b}} · e^{-it H_{j>=a}}
    
    where the overlap [a, b) has ell sites.
    """
    T = float(n)

    print(f"\n{'='*60}")
    print(f" LR decomposition walk-through for 1D Heisenberg")
    print(f" n={n} sites, T={T}, ell={ell}, eps={eps}")
    print(f"{'='*60}")

    # Step 1: find block time t
    t = 1.0
    for _ in range(200):
        m_est = max(1, int(np.ceil(2 * T * n / (t * ell))))
        if lr_error(ell, t) > eps / (3 * m_est):
            t *= 0.95
        else:
            break
    t = max(t, 1e-3)
    m = max(1, int(np.ceil(2 * T * n / (t * ell))))
    
    print(f"\nStep 1 — Choose block evolution time")
    print(f"  Block time t = {t:.4f}")
    print(f"  LR error per split: {lr_error(ell, t):.2e}  (need < {eps/(3*m):.2e})")
    
    print(f"\nStep 2 — Number and layout of blocks")
    print(f"  m = ceil(2*T*n / (t*ell)) = ceil(2*{T}*{n} / ({t:.3f}*{ell})) = {m}")
    print(f"  Each block covers ~{ell} sites for time t={t:.4f}")
    
    print(f"\nStep 3 — Decompose using Eq.(12): m=1 case")
    print(f"  e^{{-itH}} ≈ e^{{-it H_{{j<b}}}} · e^{{+it H_{{a<=j<b}}}} · e^{{-it H_{{j>=a}}}}")
    
    # Show a few example overlap positions
    overlaps = [(max(0, n//2 - ell), min(n, n//2)) for _ in range(1)]
    for (a, b) in [(0, ell), (n//4, n//4 + ell), (n//2, n//2 + ell)]:
        if b <= n:
            print(f"    overlap [a={a}, b={b}): backward block on sites {a}..{b-1}")
    
    print(f"\nStep 4 — Simulate each small block with QSP")
    eps_block = eps / (3 * m)
    block_cost = qsp_tgate_count(ell, t, eps_block)
    total_cost = m * block_cost
    
    print(f"  Error budget per block: eps_block = eps/(3m) = {eps_block:.2e}")
    print(f"  QSP order needed: q = ceil(log(32/eps_block)/log(2)) = "
          f"{int(np.ceil(np.log(32.0/eps_block)/np.log(2)))+1}")
    print(f"  T-gates per block: {block_cost:,}")
    print(f"  Total T-gates = m * block_cost = {m} * {block_cost:,} = {total_cost:,}")
    
    print(f"\nStep 5 — Compare to baselines")
    trotter = trotter_tgate_count(n, T, eps)
    qsp_full = qsp_tgate_count(n, T, eps)
    print(f"  Trotter:       {trotter:>12,} T-gates")
    print(f"  QSP (no LR):   {qsp_full:>12,} T-gates")
    print(f"  LR + QSP:      {total_cost:>12,} T-gates   ← {'BETTER' if total_cost < min(trotter, qsp_full) else 'worse'}")
    
    savings_vs_qsp = (qsp_full - total_cost) / qsp_full * 100
    print(f"\n  Speedup vs QSP: {qsp_full/total_cost:.1f}×  ({savings_vs_qsp:.0f}% fewer T-gates)")
    print(f"  Speedup vs Trotter: {trotter/total_cost:.1f}×")
    
    return total_cost

# ─────────────────────────────────────────────
# Run everything
# ─────────────────────────────────────────────
if __name__ == "__main__":
    heisenberg_lr_walkthrough(n=50, ell=7, eps=1e-3)
    plot_figure3()
