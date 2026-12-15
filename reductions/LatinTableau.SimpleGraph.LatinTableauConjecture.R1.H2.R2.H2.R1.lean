import OMAReductions.R_LatinTableau_SimpleGraph_LatinTableauConjecture_R1_H2_R2
import Mathlib

/-
Reduction LatinTableau.SimpleGraph.LatinTableauConjecture.R1.H2.R2.H2.R1:
The parent H2 concerns Young diagrams with at least four distinct positive row lengths.
The criterion below is the one in Theorem A1 of Samuil Petkov, Hexagon 2612.01620v1.
It holds if the diagram dominates its transpose and its longest row is at most twice
the shortest nonempty row, or if both conditions hold after transposition.
The companion proof covers H1. The complementary H2 is left open.

- H1: Young diagrams with at least four distinct positive row lengths satisfying the
  dominant half-bounded aspect condition in either orientation (rows or columns).
- H2: Remaining Young diagrams with at least four distinct positive row lengths.
-/

namespace OMA.R_LatinTableau_SimpleGraph_LatinTableauConjecture_R1_H2_R2_H2_R1

open SimpleGraph BigOperators

/-- Young diagrams with at least four distinct positive row lengths satisfying the
dominant half-bounded aspect condition in either row or column orientation. -/
def H1 : Prop :=
  ∀ (μ : YoungDiagram),
    (∃ i₁ i₂ i₃ i₄ : ℕ, 0 < μ.rowLen i₄ ∧ μ.rowLen i₄ < μ.rowLen i₃ ∧
      μ.rowLen i₃ < μ.rowLen i₂ ∧ μ.rowLen i₂ < μ.rowLen i₁) →
    (((∀ a : ℕ, ∑ j ∈ Finset.range a, μ.colLen j ≤ ∑ i ∈ Finset.range a, μ.rowLen i) ∧
      (∀ i : ℕ, i < μ.colLen 0 → μ.rowLen 0 ≤ 2 * μ.rowLen i)) ∨
     ((∀ a : ℕ, ∑ i ∈ Finset.range a, μ.rowLen i ≤ ∑ j ∈ Finset.range a, μ.colLen j) ∧
      (∀ j : ℕ, j < μ.rowLen 0 → μ.colLen 0 ≤ 2 * μ.colLen j))) →
    μ.toSimpleGraph.CDSColorable

/-- Remaining Young diagrams with at least four distinct positive row lengths failing the
dominant half-bounded aspect condition in both orientations. -/
def H2 : Prop :=
  ∀ (μ : YoungDiagram),
    (∃ i₁ i₂ i₃ i₄ : ℕ, 0 < μ.rowLen i₄ ∧ μ.rowLen i₄ < μ.rowLen i₃ ∧
      μ.rowLen i₃ < μ.rowLen i₂ ∧ μ.rowLen i₂ < μ.rowLen i₁) →
    ¬ (((∀ a : ℕ, ∑ j ∈ Finset.range a, μ.colLen j ≤ ∑ i ∈ Finset.range a, μ.rowLen i) ∧
        (∀ i : ℕ, i < μ.colLen 0 → μ.rowLen 0 ≤ 2 * μ.rowLen i)) ∨
       ((∀ a : ℕ, ∑ i ∈ Finset.range a, μ.rowLen i ≤ ∑ j ∈ Finset.range a, μ.colLen j) ∧
        (∀ j : ℕ, j < μ.rowLen 0 → μ.colLen 0 ≤ 2 * μ.colLen j))) →
    μ.toSimpleGraph.CDSColorable

theorem main : H1 → H2 → OMA.R_LatinTableau_SimpleGraph_LatinTableauConjecture_R1_H2_R2.H2 := by
  intro h1 h2 μ h4
  by_cases h :
      ((∀ a : ℕ, ∑ j ∈ Finset.range a, μ.colLen j ≤ ∑ i ∈ Finset.range a, μ.rowLen i) ∧
        (∀ i : ℕ, i < μ.colLen 0 → μ.rowLen 0 ≤ 2 * μ.rowLen i)) ∨
      ((∀ a : ℕ, ∑ i ∈ Finset.range a, μ.rowLen i ≤ ∑ j ∈ Finset.range a, μ.colLen j) ∧
        (∀ j : ℕ, j < μ.rowLen 0 → μ.colLen 0 ≤ 2 * μ.colLen j))
  · exact h1 μ h4 h
  · exact h2 μ h4 h

end OMA.R_LatinTableau_SimpleGraph_LatinTableauConjecture_R1_H2_R2_H2_R1
