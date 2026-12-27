import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# No predictable strategy has a gross edge in a null world

The study multiplies each day's whole cross-section of returns by an independent fair coin flip.
Averaged over all flip paths, every strategy whose weights use only earlier flips earns exactly zero,
whatever the returns, the number of assets or the rule. There is no statistical approximation in this.

Dividing by the current net asset value is covered too: NAV is known before the day's flip, so
NAV-normalized weights are again predictable. Costs, Sharpe ratios and the best of many strategies are
not covered: the study measures those by simulation.
-/

namespace NullWorld

open Finset

variable {T : ℕ} {ι : Type*} [Fintype ι]

/-- One coin flip per day. -/
abbrev Path (T : ℕ) := Fin T → Bool

/-- The flip as a multiplier, `1` or `-1`. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

/-- The weights for day `t` depend only on flips strictly before day `t`. -/
def Predictable (w : Path T → Fin T → ι → ℝ) : Prop :=
  ∀ t ε ε', (∀ s < t, ε s = ε' s) → w ε t = w ε' t

/-- Gross profit of weights `w` when day `t` pays asset `i` the return `± r t i`. -/
def profit (r : Fin T → ι → ℝ) (w : Path T → Fin T → ι → ℝ) (ε : Path T) : ℝ :=
  ∑ t, ∑ i, w ε t i * (sgn (ε t) * r t i)

/-- Summed over all `2 ^ T` paths, a predictable strategy earns exactly nothing. -/
theorem sum_profit_eq_zero (r : Fin T → ι → ℝ) (w : Path T → Fin T → ι → ℝ)
    (hw : Predictable w) : ∑ ε : Path T, profit r w ε = 0 := by
  unfold profit
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun t _ => ?_
  -- Pair each path with the one that differs only on day `t`.
  refine Finset.sum_involution (fun ε _ => Function.update ε t (!ε t)) ?_ ?_ ?_ ?_
  · intro ε _
    have h : w (Function.update ε t (!ε t)) t = w ε t :=
      hw t _ _ fun s hs => Function.update_of_ne hs.ne _ _
    rw [h, ← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero fun i _ => ?_
    cases hε : ε t <;> simp [sgn]
  · intro ε _ _ h
    have := congrFun h t
    simp at this
  · intro ε _
    exact Finset.mem_univ _
  · intro ε _
    simp

/-- The same statement as an average: expected gross profit is zero. -/
theorem expected_profit_eq_zero (r : Fin T → ι → ℝ) (w : Path T → Fin T → ι → ℝ)
    (hw : Predictable w) : (∑ ε : Path T, profit r w ε) / 2 ^ T = 0 := by
  rw [sum_profit_eq_zero r w hw, zero_div]

/-- Predictability is needed: a strategy that sees today's flip earns `1` on every path. -/
theorem peeking_wins : ∀ ε : Path 1, profit (ι := Unit) (fun _ _ => 1) (fun ε t _ => sgn (ε t)) ε = 1 := by
  intro ε
  cases h : ε 0 <;> simp [profit, sgn, h]

/-- Clipping a day's profit at a stop `a` and a larger target `b` is not trading. On a fair coin flip of
size `x` it earns `b - a` over the two paths, so a backtest that does this reports an edge from nothing. -/
theorem clipping_wins {a b x : ℝ} (ha : 0 < a) (hab : a < b) (hbx : b ≤ x) :
    ∑ ε : Path 1, max (-a) (min b (sgn (ε 0) * x)) = b - a := by
  rw [← (Equiv.funUnique (Fin 1) Bool).symm.sum_comp]
  have h1 : min b x = b := min_eq_left hbx
  have h2 : min b (-x) = -x := min_eq_right (by linarith)
  have h3 : max (-a) b = b := max_eq_right (by linarith)
  have h4 : max (-a) (-x) = -a := max_eq_left (by linarith)
  simp [sgn, h1, h2, h3, h4]
  ring

end NullWorld

#print axioms NullWorld.sum_profit_eq_zero
#print axioms NullWorld.peeking_wins
#print axioms NullWorld.clipping_wins
