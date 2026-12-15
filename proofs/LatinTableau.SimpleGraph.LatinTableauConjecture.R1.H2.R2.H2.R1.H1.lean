import OMAReductions.R_LatinTableau_SimpleGraph_LatinTableauConjecture_R1_H2_R2_H2_R1
import Mathlib

/-
# Finite Bipartite Combinatorial Lemmas

The following lemmas support the proof of the half-bounded case in
Samuil Petkov, Hexagon 2612.01620v1, Theorem A1.

1. **Antitone Prefix/Suffix Extremality:** `sum_le_prefix_sum_of_antitone` and
   `suffix_sum_le_of_antitone`.
2. **Finite Bipartite Max-Flow Min-Cut:** `bipartite_max_flow_min_cut` (valid for arbitrary
   integer supply/demand/capacity networks without requiring `∑ a = ∑ b`), plus the Step-1 greedy
   binary-matrix degree completion lemma `complete_binary_matrix_degrees`.
3. **Kőnig's Line-Coloring Theorem (1916):** `konig_regular`, `konig_multigraph`, and
   `konig_edge_coloring` (proved via Hall's Marriage Theorem and Mendelsohn–Dulmage regularization).
4. **de Werra's Equitable Edge-Coloring Theorem (1971):** `de_werra_equitable_edge_coloring`
   and `de_werra_exact_matchings` (proved via inductive odd alternating Kempe-component swapping
   and quadratic potential minimization).
5. **Galvin's List-Edge-Coloring Theorem (1995):** `exists_kernel_of_bipartite_prefs`,
   `list_edge_coloring_of_dom_outdeg`, and `galvin_list_edge_coloring` (proved via Galvin's
   inductive kernel lemma and Bondy–Boppana–Siegel list-coloring induction).
-/

open Finset BigOperators

namespace HalfBoundedWPC

-- ============================================================================
-- SECTION 1: ANTITONE PREFIX / SUFFIX SUM EXTREMALITY
-- ============================================================================

/-- For an antitone function `f : Fin N → ℕ`, any subset `S` of size `s` has sum at most the
prefix sum over `{i : Fin N | i.val < s}`. -/
theorem sum_le_prefix_sum_of_antitone {N : ℕ} (f : Fin N → ℕ)
    (hanti : ∀ i j : Fin N, i.val ≤ j.val → f j ≤ f i)
    (S : Finset (Fin N)) :
    ∑ i ∈ S, f i ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin N => i.val < S.card), f i := by
  classical
  set s := S.card
  set Pref : Finset (Fin N) := Finset.univ.filter (fun i : Fin N => i.val < s)
  have hs_le : s ≤ N := by
    have := Finset.card_le_univ S
    simpa [s] using this
  have hPref_card : Pref.card = s := by
    have hinj : Pref.card = (Pref.image Fin.val).card :=
      (Finset.card_image_of_injective Pref Fin.val_injective).symm
    have himg : Pref.image Fin.val = Finset.range s := by
      ext x
      simp only [Pref, Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_range]
      constructor
      · rintro ⟨i, hi, rfl⟩; exact hi
      · intro hx; exact ⟨⟨x, lt_of_lt_of_le hx hs_le⟩, hx, rfl⟩
    rw [hinj, himg, Finset.card_range]
  by_cases hsN : s = N
  · have hS_univ : S = Finset.univ := Finset.eq_univ_of_card S (by simpa [s] using hsN)
    have hP_univ : Pref = Finset.univ := Finset.eq_univ_of_card Pref (by simpa [hPref_card] using hsN)
    rw [hS_univ, hP_univ]
  · have hs_lt : s < N := lt_of_le_of_ne hs_le hsN
    let pivot : ℕ := f ⟨s, hs_lt⟩
    have hcard_eq : (S \ Pref).card = (Pref \ S).card := by
      have h1 : (S \ Pref).card + (S ∩ Pref).card = S.card := Finset.card_sdiff_add_card_inter S Pref
      have h2 : (Pref \ S).card + (Pref ∩ S).card = Pref.card := Finset.card_sdiff_add_card_inter Pref S
      rw [Finset.inter_comm] at h2
      omega
    have h1 : ∑ i ∈ S \ Pref, f i ≤ (S \ Pref).card * pivot := by
      calc ∑ i ∈ S \ Pref, f i
          ≤ ∑ _i ∈ S \ Pref, pivot := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hnot : ¬ i.val < s := by
              intro hlt
              exact (Finset.mem_sdiff.mp hi).2 (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hlt⟩)
            exact hanti ⟨s, hs_lt⟩ i (Nat.le_of_not_lt hnot)
        _ = (S \ Pref).card * pivot := by simp
    have h2 : (Pref \ S).card * pivot ≤ ∑ i ∈ Pref \ S, f i := by
      calc (Pref \ S).card * pivot
          = ∑ _i ∈ Pref \ S, pivot := by simp
        _ ≤ ∑ i ∈ Pref \ S, f i := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hlt : i.val < s := (Finset.mem_filter.mp (Finset.mem_sdiff.mp hi).1).2
            exact hanti i ⟨s, hs_lt⟩ (le_of_lt hlt)
    have hmul : (S \ Pref).card * pivot = (Pref \ S).card * pivot := by rw [hcard_eq]
    have hS_split : ∑ i ∈ S, f i = (∑ i ∈ S \ Pref, f i) + ∑ i ∈ S ∩ Pref, f i := by
      have h := Finset.sum_sdiff (Finset.inter_subset_left (s₁ := S) (s₂ := Pref)) (f := f)
      rw [Finset.sdiff_inter_self_left] at h
      exact h.symm
    have hP_split : ∑ i ∈ Pref, f i = (∑ i ∈ Pref \ S, f i) + ∑ i ∈ Pref ∩ S, f i := by
      have h := Finset.sum_sdiff (Finset.inter_subset_left (s₁ := Pref) (s₂ := S)) (f := f)
      rw [Finset.sdiff_inter_self_left] at h
      exact h.symm
    rw [Finset.inter_comm] at hP_split
    omega

/-- For an antitone function `f : Fin N → ℕ`, any subset `A` with complement size `a = Aᶜ.card`
has sum at least the suffix sum over `{i : Fin N | a ≤ i.val}`. -/
theorem suffix_sum_le_of_antitone {N : ℕ} (f : Fin N → ℕ)
    (hanti : ∀ i j : Fin N, i.val ≤ j.val → f j ≤ f i)
    (A : Finset (Fin N)) :
    ∑ i ∈ Finset.univ.filter (fun i : Fin N => Aᶜ.card ≤ i.val), f i ≤ ∑ i ∈ A, f i := by
  classical
  set a := Aᶜ.card
  set Suf : Finset (Fin N) := Finset.univ.filter (fun i : Fin N => a ≤ i.val)
  have ha_le : a ≤ N := by
    have := Finset.card_le_univ Aᶜ
    simpa [a] using this
  have hA_card : A.card + a = N := by
    have := Finset.card_add_card_compl A
    simp only [Fintype.card_fin] at this
    exact this
  have hSuf_card : Suf.card = A.card := by
    have hcompl : (Finset.univ.filter (fun i : Fin N => i.val < a)).card = a := by
      set Pref := Finset.univ.filter (fun i : Fin N => i.val < a)
      have hinj : Pref.card = (Pref.image Fin.val).card :=
        (Finset.card_image_of_injective Pref Fin.val_injective).symm
      have himg : Pref.image Fin.val = Finset.range a := by
        ext x
        simp only [Pref, Finset.mem_image, Finset.mem_filter, Finset.mem_univ, true_and,
          Finset.mem_range]
        constructor
        · rintro ⟨i, hi, rfl⟩; exact hi
        · intro hx; exact ⟨⟨x, lt_of_lt_of_le hx ha_le⟩, hx, rfl⟩
      rw [hinj, himg, Finset.card_range]
    have hpart : (Finset.univ.filter (fun i : Fin N => i.val < a)).card + Suf.card = N := by
      have h := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin N)))
        (p := fun i : Fin N => i.val < a)
      have heq : Finset.univ.filter (fun i : Fin N => ¬ i.val < a) = Suf := by
        ext i; simp [Suf]
      rw [heq] at h
      simpa using h
    omega
  by_cases haN : a = N
  · have hSuf_empty : Suf = ∅ := Finset.card_eq_zero.mp (by omega)
    rw [hSuf_empty, Finset.sum_empty]
    exact Nat.zero_le _
  · have ha_lt : a < N := lt_of_le_of_ne ha_le haN
    let pivot : ℕ := f ⟨a, ha_lt⟩
    have hcard_eq : (Suf \ A).card = (A \ Suf).card := by
      have h1 : (Suf \ A).card + (Suf ∩ A).card = Suf.card := Finset.card_sdiff_add_card_inter Suf A
      have h2 : (A \ Suf).card + (A ∩ Suf).card = A.card := Finset.card_sdiff_add_card_inter A Suf
      rw [Finset.inter_comm] at h2
      omega
    have h1 : ∑ i ∈ Suf \ A, f i ≤ (Suf \ A).card * pivot := by
      calc ∑ i ∈ Suf \ A, f i
          ≤ ∑ _i ∈ Suf \ A, pivot := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hge : a ≤ i.val := (Finset.mem_filter.mp (Finset.mem_sdiff.mp hi).1).2
            exact hanti ⟨a, ha_lt⟩ i hge
        _ = (Suf \ A).card * pivot := by simp
    have h2 : (A \ Suf).card * pivot ≤ ∑ i ∈ A \ Suf, f i := by
      calc (A \ Suf).card * pivot
          = ∑ _i ∈ A \ Suf, pivot := by simp
        _ ≤ ∑ i ∈ A \ Suf, f i := by
            refine Finset.sum_le_sum fun i hi => ?_
            have hnot : ¬ a ≤ i.val := by
              intro hge
              exact (Finset.mem_sdiff.mp hi).2 (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hge⟩)
            exact hanti i ⟨a, ha_lt⟩ (le_of_lt (Nat.lt_of_not_ge hnot))
    have hmul : (Suf \ A).card * pivot = (A \ Suf).card * pivot := by rw [hcard_eq]
    have hSuf_split : ∑ i ∈ Suf, f i = (∑ i ∈ Suf \ A, f i) + ∑ i ∈ Suf ∩ A, f i := by
      have h := Finset.sum_sdiff (Finset.inter_subset_left (s₁ := Suf) (s₂ := A)) (f := f)
      rw [Finset.sdiff_inter_self_left] at h
      exact h.symm
    have hA_split : ∑ i ∈ A, f i = (∑ i ∈ A \ Suf, f i) + ∑ i ∈ A ∩ Suf, f i := by
      have h := Finset.sum_sdiff (Finset.inter_subset_left (s₁ := A) (s₂ := Suf)) (f := f)
      rw [Finset.sdiff_inter_self_left] at h
      exact h.symm
    rw [Finset.inter_comm] at hA_split
    omega

-- ============================================================================
-- SECTION 2: FINITE BIPARTITE MAX-FLOW MIN-CUT & BINARY MATRIX COMPLETION
-- ============================================================================

section BipartiteMaxFlow

variable {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]

/-- Valid integral flow on a bipartite network with source capacities `a`, sink capacities `b`,
and edge capacities `c`. -/
def ValidFlow (a : α → ℕ) (b : β → ℕ) (c : α → β → ℕ) (f : α → β → ℕ) : Prop :=
  (∀ u v, f u v ≤ c u v) ∧ (∀ u, ∑ v, f u v ≤ a u) ∧ (∀ v, ∑ u, f u v ≤ b v)

/-- Total value of a bipartite flow `f`. -/
def flowVal (f : α → β → ℕ) : ℕ := ∑ u, ∑ v, f u v

/-- A residual augmenting path from an unsaturated source to an unsaturated sink,
represented as its list of forward edges `[(u₀, v₀), ..., (uₖ, vₖ)]`, with implicit
backward edges `(u_{i+1}, v_i)` for `i < k`. -/
private def AugPath (a : α → ℕ) (b : β → ℕ) (c : α → β → ℕ) (f : α → β → ℕ)
    (p : List (α × β)) : Prop :=
  ∃ _hne : 0 < p.length,
    (∑ v, f p[0].1 v < a p[0].1) ∧
    (∑ u, f u p[p.length - 1].2 < b p[p.length - 1].2) ∧
    (∀ i (hi : i < p.length), f p[i].1 p[i].2 < c p[i].1 p[i].2) ∧
    (∀ i (hi : i + 1 < p.length), 0 < f p[i + 1].1 p[i].2)

omit [DecidableEq α] [DecidableEq β] in
private lemma augPath_shortcut_left {a : α → ℕ} {b : β → ℕ} {c : α → β → ℕ} {f : α → β → ℕ}
    {p : List (α × β)} (hp : AugPath a b c f p)
    {i j : ℕ} (hij : i < j) (hj : j < p.length) (heq : p[i].1 = p[j].1) :
    ∃ p' : List (α × β), p'.length < p.length ∧ AugPath a b c f p' := by
  rcases hp with ⟨hne, hstart, hend, hfwd, hbwd⟩
  let p' := p.take i ++ p.drop j
  have htake_len : (p.take i).length = i := List.length_take_of_le (le_of_lt (lt_trans hij hj))
  have hdrop_len : (p.drop j).length = p.length - j := List.length_drop
  have hlen : p'.length = i + (p.length - j) := by
    simp only [p', List.length_append, htake_len, hdrop_len]
  have hlt : p'.length < p.length := by omega
  have hpos : 0 < p'.length := by omega
  have hget : ∀ (k : ℕ) (hk : k < p'.length),
      p'[k] = if hki : k < i then p[k]'(by omega) else p[k - i + j]'(by omega) := by
    intro k hk
    dsimp [p']
    split_ifs with hki
    · rw [List.getElem_append_left (by omega), List.getElem_take]
    · rw [List.getElem_append_right (by omega), List.getElem_drop]
      congr 1; omega
  refine ⟨p', hlt, hpos, ?_, ?_, ?_, ?_⟩
  · rw [hget 0 hpos]
    split_ifs with h0
    · exact hstart
    · have hi0 : i = 0 := by omega
      have h0j : 0 - i + j = j := by omega
      simp_rw [h0j]
      rw [← heq]
      have hi_eq : p[i].1 = p[0].1 := by congr 1; simp [hi0]
      rw [hi_eq]; exact hstart
  · rw [hget (p'.length - 1) (by omega)]
    have hnot : ¬ (p'.length - 1 < i) := by omega
    rw [dif_neg hnot]
    have hlast : p'.length - 1 - i + j = p.length - 1 := by omega
    simp_rw [hlast]
    exact hend
  · intro k hk
    rw [hget k hk]
    split_ifs with hki
    · exact hfwd k (by omega)
    · exact hfwd (k - i + j) (by omega)
  · intro k hk
    rw [hget (k + 1) hk, hget k (by omega)]
    split_ifs with h1 h2
    · exact hbwd k (by omega)
    · omega
    · have hk_eq : k + 1 = i := by omega
      have hsub : k + 1 - i + j = j := by omega
      simp_rw [hsub]
      rw [← heq]
      convert hbwd k (by omega) using 2; simp [hk_eq]
    · have h1' : k + 1 - i + j = (k - i + j) + 1 := by omega
      simp_rw [h1']
      exact hbwd (k - i + j) (by omega)

omit [DecidableEq α] [DecidableEq β] in
private lemma augPath_shortcut_right {a : α → ℕ} {b : β → ℕ} {c : α → β → ℕ} {f : α → β → ℕ}
    {p : List (α × β)} (hp : AugPath a b c f p)
    {i j : ℕ} (hij : i < j) (hj : j < p.length) (heq : p[i].2 = p[j].2) :
    ∃ p' : List (α × β), p'.length < p.length ∧ AugPath a b c f p' := by
  rcases hp with ⟨hne, hstart, hend, hfwd, hbwd⟩
  let p' := p.take (i + 1) ++ p.drop (j + 1)
  have htake_len : (p.take (i + 1)).length = i + 1 := List.length_take_of_le (by omega)
  have hdrop_len : (p.drop (j + 1)).length = p.length - (j + 1) := List.length_drop
  have hlen : p'.length = (i + 1) + (p.length - (j + 1)) := by
    simp only [p', List.length_append, htake_len, hdrop_len]
  have hlt : p'.length < p.length := by omega
  have hpos : 0 < p'.length := by omega
  have hget : ∀ (k : ℕ) (hk : k < p'.length),
      p'[k] = if hki : k < i + 1 then p[k]'(by omega) else p[k - (i + 1) + (j + 1)]'(by omega) := by
    intro k hk
    dsimp [p']
    split_ifs with hki
    · rw [List.getElem_append_left (by omega), List.getElem_take]
    · rw [List.getElem_append_right (by omega), List.getElem_drop]
      congr 1; omega
  refine ⟨p', hlt, hpos, ?_, ?_, ?_, ?_⟩
  · rw [hget 0 hpos, dif_pos (by omega)]
    exact hstart
  · rw [hget (p'.length - 1) (by omega)]
    split_ifs with hlast
    · have hj_last : j = p.length - 1 := by omega
      have hidx : p'.length - 1 = i := by omega
      simp_rw [hidx]
      rw [heq]
      convert hend using 2 <;> simp [hj_last]
    · have hidx : p'.length - 1 - (i + 1) + (j + 1) = p.length - 1 := by omega
      simp_rw [hidx]
      exact hend
  · intro k hk
    rw [hget k hk]
    split_ifs with hki
    · exact hfwd k (by omega)
    · exact hfwd (k - (i + 1) + (j + 1)) (by omega)
  · intro k hk
    rw [hget (k + 1) hk, hget k (by omega)]
    split_ifs with h1 h2
    · exact hbwd k (by omega)
    · omega
    · have hk_eq : k = i := by omega
      have hsub : k + 1 - (i + 1) + (j + 1) = j + 1 := by omega
      simp_rw [hsub, hk_eq]
      rw [heq]
      exact hbwd j (by omega)
    · have h1' : k + 1 - (i + 1) + (j + 1) = (k - (i + 1) + (j + 1)) + 1 := by omega
      simp_rw [h1']
      exact hbwd (k - (i + 1) + (j + 1)) (by omega)

private lemma no_augPath_of_max {a : α → ℕ} {b : β → ℕ} {c : α → β → ℕ} {f : α → β → ℕ}
    (hvalid : ValidFlow a b c f)
    (hmax : ∀ f', ValidFlow a b c f' → flowVal f' ≤ flowVal f) :
    ¬ ∃ p : List (α × β), AugPath a b c f p := by
  classical
  rintro ⟨p₀, hp₀⟩
  have hexLen : ∃ n : ℕ, ∃ p : List (α × β), p.length = n ∧ AugPath a b c f p :=
    ⟨p₀.length, p₀, rfl, hp₀⟩
  obtain ⟨p, hplen, hp⟩ := Nat.find_spec hexLen
  have hmin : ∀ p', AugPath a b c f p' → p.length ≤ p'.length := by
    intro p' hp'
    rw [hplen]
    exact Nat.find_min' hexLen ⟨p', rfl, hp'⟩
  have hnodupL : ∀ i j (hi : i < p.length) (hj : j < p.length), p[i].1 = p[j].1 → i = j := by
    intro i j hi hj heq
    rcases lt_trichotomy i j with hlt | rfl | hgt
    · obtain ⟨p', hlt', hp'⟩ := augPath_shortcut_left hp hlt hj heq
      have := hmin p' hp'; omega
    · rfl
    · obtain ⟨p', hlt', hp'⟩ := augPath_shortcut_left hp hgt hi heq.symm
      have := hmin p' hp'; omega
  have hnodupR : ∀ i j (hi : i < p.length) (hj : j < p.length), p[i].2 = p[j].2 → i = j := by
    intro i j hi hj heq
    rcases lt_trichotomy i j with hlt | rfl | hgt
    · obtain ⟨p', hlt', hp'⟩ := augPath_shortcut_right hp hlt hj heq
      have := hmin p' hp'; omega
    · rfl
    · obtain ⟨p', hlt', hp'⟩ := augPath_shortcut_right hp hgt hi heq.symm
      have := hmin p' hp'; omega
  rcases hp with ⟨hne, hstart, hend, hfwd, hbwd⟩
  let isFwd (u : α) (v : β) : Prop := ∃ i, ∃ (_ : i < p.length), p[i].1 = u ∧ p[i].2 = v
  let isBwd (u : α) (v : β) : Prop := ∃ i, ∃ (_ : i + 1 < p.length), p[i + 1].1 = u ∧ p[i].2 = v
  let f' : α → β → ℕ := fun u v =>
    if isFwd u v then f u v + 1 else if isBwd u v then f u v - 1 else f u v
  have hf'_cap : ∀ u v, f' u v ≤ c u v := by
    intro u v
    dsimp [f']
    split_ifs with hf hb
    · rcases hf with ⟨i, hi, rfl, rfl⟩; exact hfwd i hi
    · exact le_trans (Nat.sub_le _ _) (hvalid.1 u v)
    · exact hvalid.1 u v
  have hf'_row_eq : ∀ u, ∑ v, f' u v =
      if u = p[0].1 then (∑ v, f u v) + 1 else ∑ v, f u v := by
    intro u
    by_cases hmem : ∃ i, ∃ (_ : i < p.length), p[i].1 = u
    · rcases hmem with ⟨i, hi, rfl⟩
      by_cases hi0 : i = 0
      · subst hi0
        rw [if_pos rfl]
        have honly : ∀ v, f' p[0].1 v = if v = p[0].2 then f p[0].1 v + 1 else f p[0].1 v := by
          intro v
          dsimp [f']
          by_cases hv : v = p[0].2
          · subst hv; rw [if_pos ⟨0, hne, rfl, rfl⟩, if_pos rfl]
          · rw [if_neg, if_neg, if_neg hv]
            · rintro ⟨j, hj, hu_eq, _⟩
              have := hnodupL (j + 1) 0 hj hne hu_eq
              omega
            · rintro ⟨j, hj, hu_eq, hv_eq⟩
              have hj0 := hnodupL j 0 hj hne hu_eq
              subst hj0; exact hv hv_eq.symm
        simp_rw [honly]
        have hsplit : ∑ v : β, (if v = p[0].2 then f p[0].1 v + 1 else f p[0].1 v) =
            (∑ v : β, f p[0].1 v) + (∑ v : β, if v = p[0].2 then 1 else 0) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun v _ => by split_ifs <;> omega
        rw [hsplit]; simp
      · have hne0 : p[i].1 ≠ p[0].1 := fun h => hi0 (hnodupL i 0 hi hne h)
        rw [if_neg hne0]
        let v_add := p[i].2
        let v_sub := p[i - 1].2
        have hv_ne : v_add ≠ v_sub := fun h => by
          have := hnodupR i (i - 1) hi (by omega) h; omega
        have hpos_sub : 0 < f p[i].1 v_sub := by
          have h := hbwd (i - 1) (by omega)
          have h1 : i - 1 + 1 = i := by omega
          simpa [v_sub, h1] using h
        have hvals : ∀ v, f' p[i].1 v =
            if v = v_add then f p[i].1 v + 1 else if v = v_sub then f p[i].1 v - 1 else f p[i].1 v := by
          intro v
          dsimp [f']
          by_cases hv1 : v = v_add
          · subst hv1; rw [if_pos ⟨i, hi, rfl, rfl⟩, if_pos rfl]
          · by_cases hv2 : v = v_sub
            · subst hv2
              have hnf : ¬ isFwd p[i].1 v_sub := by
                rintro ⟨j, hj, hu_eq, hv_eq⟩
                have hji := hnodupL j i hj hi hu_eq
                subst hji; exact hv1 hv_eq.symm
              have hb : isBwd p[i].1 v_sub := by
                refine ⟨i - 1, by omega, ?_, rfl⟩
                have h1 : i - 1 + 1 = i := by omega
                simp [h1]
              rw [if_neg hnf, if_pos hb, if_neg hv1, if_pos rfl]
            · have hnf : ¬ isFwd p[i].1 v := by
                rintro ⟨j, hj, hu_eq, hv_eq⟩
                have hji := hnodupL j i hj hi hu_eq
                subst hji; exact hv1 hv_eq.symm
              have hnb : ¬ isBwd p[i].1 v := by
                rintro ⟨j, hj, hu_eq, hv_eq⟩
                have hji := hnodupL (j + 1) i hj hi hu_eq
                have hjeq : j = i - 1 := by omega
                subst hjeq; exact hv2 hv_eq.symm
              rw [if_neg hnf, if_neg hnb, if_neg hv1, if_neg hv2]
        simp_rw [hvals]
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ v_add)]
        rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hv_ne.symm, Finset.mem_univ v_sub⟩)]
        rw [if_pos rfl, if_neg hv_ne.symm, if_pos rfl]
        have hrest : ∑ x ∈ (Finset.univ.erase v_add).erase v_sub,
            (if x = v_add then f p[i].1 x + 1 else if x = v_sub then f p[i].1 x - 1 else f p[i].1 x) =
            ∑ x ∈ (Finset.univ.erase v_add).erase v_sub, f p[i].1 x := by
          refine Finset.sum_congr rfl fun x hx => ?_
          rw [Finset.mem_erase, Finset.mem_erase] at hx
          rw [if_neg hx.2.1, if_neg hx.1]
        rw [hrest]
        have horig : ∑ v : β, f p[i].1 v =
            f p[i].1 v_add + (f p[i].1 v_sub + ∑ x ∈ (Finset.univ.erase v_add).erase v_sub, f p[i].1 x) := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ v_add)]
          congr 1
          rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hv_ne.symm, Finset.mem_univ v_sub⟩)]
        rw [horig]; omega
    · have hne0 : u ≠ p[0].1 := fun h => hmem ⟨0, hne, h.symm⟩
      rw [if_neg hne0]
      refine Finset.sum_congr rfl fun v _ => ?_
      dsimp [f']
      rw [if_neg, if_neg]
      · rintro ⟨j, hj, hu_eq, _⟩; exact hmem ⟨j + 1, hj, hu_eq⟩
      · rintro ⟨j, hj, hu_eq, _⟩; exact hmem ⟨j, hj, hu_eq⟩
  have hf'_col_eq : ∀ v, ∑ u, f' u v =
      if v = p[p.length - 1].2 then (∑ u, f u v) + 1 else ∑ u, f u v := by
    intro v
    by_cases hmem : ∃ i, ∃ (_ : i < p.length), p[i].2 = v
    · rcases hmem with ⟨i, hi, rfl⟩
      by_cases hilast : i = p.length - 1
      · subst hilast
        rw [if_pos rfl]
        have honly : ∀ u, f' u p[p.length - 1].2 =
            if u = p[p.length - 1].1 then f u p[p.length - 1].2 + 1 else f u p[p.length - 1].2 := by
          intro u
          dsimp [f']
          by_cases hu : u = p[p.length - 1].1
          · subst hu; rw [if_pos ⟨p.length - 1, hi, rfl, rfl⟩, if_pos rfl]
          · rw [if_neg, if_neg, if_neg hu]
            · rintro ⟨j, hj, _, hv_eq⟩
              have := hnodupR j (p.length - 1) (by omega) hi hv_eq
              omega
            · rintro ⟨j, hj, hu_eq, hv_eq⟩
              have hjlast := hnodupR j (p.length - 1) hj hi hv_eq
              subst hjlast; exact hu hu_eq.symm
        simp_rw [honly]
        have hsplit : ∑ u : α, (if u = p[p.length - 1].1 then f u p[p.length - 1].2 + 1 else f u p[p.length - 1].2) =
            (∑ u : α, f u p[p.length - 1].2) + (∑ u : α, if u = p[p.length - 1].1 then 1 else 0) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun u _ => by split_ifs <;> omega
        rw [hsplit]; simp
      · have hnelast : p[i].2 ≠ p[p.length - 1].2 :=
          fun h => hilast (hnodupR i (p.length - 1) hi (by omega) h)
        rw [if_neg hnelast]
        have hi_lt : i + 1 < p.length := by omega
        let u_add := p[i].1
        let u_sub := p[i + 1].1
        have hu_ne : u_add ≠ u_sub := fun h => by
          have := hnodupL i (i + 1) hi hi_lt h; omega
        have hpos_sub : 0 < f u_sub p[i].2 := hbwd i hi_lt
        have hvals : ∀ u, f' u p[i].2 =
            if u = u_add then f u p[i].2 + 1 else if u = u_sub then f u p[i].2 - 1 else f u p[i].2 := by
          intro u
          dsimp [f']
          by_cases hu1 : u = u_add
          · subst hu1; rw [if_pos ⟨i, hi, rfl, rfl⟩, if_pos rfl]
          · by_cases hu2 : u = u_sub
            · subst hu2
              have hnf : ¬ isFwd u_sub p[i].2 := by
                rintro ⟨j, hj, hu_eq, hv_eq⟩
                have hji := hnodupR j i hj hi hv_eq
                subst hji; exact hu1 hu_eq.symm
              have hb : isBwd u_sub p[i].2 := ⟨i, hi_lt, rfl, rfl⟩
              rw [if_neg hnf, if_pos hb, if_neg hu1, if_pos rfl]
            · have hnf : ¬ isFwd u p[i].2 := by
                rintro ⟨j, hj, hu_eq, hv_eq⟩
                have hji := hnodupR j i hj hi hv_eq
                subst hji; exact hu1 hu_eq.symm
              have hnb : ¬ isBwd u p[i].2 := by
                rintro ⟨j, hj, hu_eq, hv_eq⟩
                have hji := hnodupR j i (by omega) hi hv_eq
                subst hji; exact hu2 hu_eq.symm
              rw [if_neg hnf, if_neg hnb, if_neg hu1, if_neg hu2]
        simp_rw [hvals]
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ u_add)]
        rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hu_ne.symm, Finset.mem_univ u_sub⟩)]
        rw [if_pos rfl, if_neg hu_ne.symm, if_pos rfl]
        have hrest : ∑ x ∈ (Finset.univ.erase u_add).erase u_sub,
            (if x = u_add then f x p[i].2 + 1 else if x = u_sub then f x p[i].2 - 1 else f x p[i].2) =
            ∑ x ∈ (Finset.univ.erase u_add).erase u_sub, f x p[i].2 := by
          refine Finset.sum_congr rfl fun x hx => ?_
          rw [Finset.mem_erase, Finset.mem_erase] at hx
          rw [if_neg hx.2.1, if_neg hx.1]
        rw [hrest]
        have horig : ∑ u : α, f u p[i].2 =
            f u_add p[i].2 + (f u_sub p[i].2 + ∑ x ∈ (Finset.univ.erase u_add).erase u_sub, f x p[i].2) := by
          rw [← Finset.add_sum_erase _ _ (Finset.mem_univ u_add)]
          congr 1
          rw [← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hu_ne.symm, Finset.mem_univ u_sub⟩)]
        rw [horig]; omega
    · have hnelast : v ≠ p[p.length - 1].2 := fun h => hmem ⟨p.length - 1, by omega, h.symm⟩
      rw [if_neg hnelast]
      refine Finset.sum_congr rfl fun u _ => ?_
      dsimp [f']
      rw [if_neg, if_neg]
      · rintro ⟨j, hj, _, hv_eq⟩; exact hmem ⟨j, by omega, hv_eq⟩
      · rintro ⟨j, hj, _, hv_eq⟩; exact hmem ⟨j, hj, hv_eq⟩
  have hf'_valid : ValidFlow a b c f' := by
    refine ⟨hf'_cap, ?_, ?_⟩
    · intro u; rw [hf'_row_eq u]; split_ifs with h
      · subst h; omega
      · exact hvalid.2.1 u
    · intro v; rw [hf'_col_eq v]; split_ifs with h
      · subst h; omega
      · exact hvalid.2.2 v
  have hf'_val : flowVal f' = flowVal f + 1 := by
    unfold flowVal
    simp_rw [hf'_row_eq]
    have hsplit : ∑ u : α, (if u = p[0].1 then (∑ v, f u v) + 1 else ∑ v, f u v) =
        (∑ u : α, ∑ v, f u v) + ∑ u : α, if u = p[0].1 then 1 else 0 := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun u _ => by split_ifs <;> omega
    rw [hsplit]; simp
  have hle := hmax f' hf'_valid
  omega

/-- Residual reachability from unsaturated sources. -/
private inductive ResReach (a : α → ℕ) (c : α → β → ℕ) (f : α → β → ℕ) : α ⊕ β → Prop
  | start (u : α) : ∑ v, f u v < a u → ResReach a c f (Sum.inl u)
  | fwd (u : α) (v : β) : ResReach a c f (Sum.inl u) → f u v < c u v → ResReach a c f (Sum.inr v)
  | bwd (u : α) (v : β) : ResReach a c f (Sum.inr v) → 0 < f u v → ResReach a c f (Sum.inl u)

omit [Fintype α] [DecidableEq α] [DecidableEq β] in
private lemma resReach_to_prefix {a : α → ℕ} {c : α → β → ℕ} {f : α → β → ℕ}
    {x : α ⊕ β} (hr : ResReach a c f x) :
    match x with
    | Sum.inl u =>
        (∑ v, f u v < a u) ∨
        ∃ p : List (α × β), ∃ _hne : 0 < p.length,
          (∑ v, f p[0].1 v < a p[0].1) ∧
          (∀ i (hi : i < p.length), f p[i].1 p[i].2 < c p[i].1 p[i].2) ∧
          (∀ i (hi : i + 1 < p.length), 0 < f p[i + 1].1 p[i].2) ∧
          0 < f u p[p.length - 1].2
    | Sum.inr v =>
        ∃ p : List (α × β), ∃ _hne : 0 < p.length,
          (∑ w, f p[0].1 w < a p[0].1) ∧
          (∀ i (hi : i < p.length), f p[i].1 p[i].2 < c p[i].1 p[i].2) ∧
          (∀ i (hi : i + 1 < p.length), 0 < f p[i + 1].1 p[i].2) ∧
          p[p.length - 1].2 = v := by
  induction hr with
  | start u hu => exact Or.inl hu
  | fwd u v _ hfc ih =>
    rcases ih with hu | ⟨p, hne, hst, hfw, hbw, hback⟩
    · refine ⟨[(u, v)], by simp, hu, ?_, ?_, by simp⟩
      · intro i hi; have hi0 : i = 0 := by simp at hi; omega
        subst hi0; exact hfc
      · intro i hi; simp at hi
    · refine ⟨p ++ [(u, v)], by simp, ?_, ?_, ?_, ?_⟩
      · rw [List.getElem_append_left hne]; exact hst
      · intro i hi
        rw [List.length_append, List.length_singleton] at hi
        by_cases hlt : i < p.length
        · rw [List.getElem_append_left hlt]; exact hfw i hlt
        · have heq : i = p.length := by omega
          subst heq
          rw [List.getElem_append_right le_rfl]; simp [hfc]
      · intro i hi
        rw [List.length_append, List.length_singleton] at hi
        by_cases hlt : i + 1 < p.length
        · rw [List.getElem_append_left hlt, List.getElem_append_left (by omega)]
          exact hbw i hlt
        · have heq : i + 1 = p.length := by omega
          have hi' : i = p.length - 1 := by omega
          have hlt1 : i < p.length := by omega
          have hge1 : p.length ≤ i + 1 := by omega
          rw [List.getElem_append_left hlt1, List.getElem_append_right hge1]
          have h0 : i + 1 - p.length = 0 := by omega
          have hget0 : [(u, v)][i + 1 - p.length]'(by simp [h0]) = (u, v) := by simp [h0]
          rw [hget0]
          simpa [hi'] using hback
      · have hlen : (p ++ [(u, v)]).length - 1 = p.length := by simp
        simp_rw [hlen]
        rw [List.getElem_append_right le_rfl]; simp
  | bwd u v _ hpos ih =>
    rcases ih with ⟨p, hne, hst, hfw, hbw, hv⟩
    exact Or.inr ⟨p, hne, hst, hfw, hbw, by rw [hv]; exact hpos⟩

/-- **Finite Bipartite Max-Flow Min-Cut Theorem (General Form over `ℕ`):**
For any finite bipartite network with integer source capacities `a`, sink capacities `b`, and
edge capacities `c`, there exists a valid integral flow `f` and a cut `(A, B)` whose value
matches `flowVal f` with exact equality:
`flowVal f = (∑ u ∈ Aᶜ, a u) + (∑ v ∈ Bᶜ, b v) + (∑ u ∈ A, ∑ v ∈ B, c u v)`. -/
theorem bipartite_max_flow_min_cut (a : α → ℕ) (b : β → ℕ) (c : α → β → ℕ) :
    ∃ (f : α → β → ℕ) (A : Finset α) (B : Finset β),
      ValidFlow a b c f ∧
      flowVal f = (∑ u ∈ Aᶜ, a u) + (∑ v ∈ Bᶜ, b v) + ∑ u ∈ A, ∑ v ∈ B, c u v := by
  classical
  let P : ℕ → Prop := fun k => ∃ f, ValidFlow a b c f ∧ flowVal f = k
  let N := ∑ u, a u
  have hP0 : P 0 := ⟨fun _ _ => 0, ⟨fun _ _ => Nat.zero_le _, fun _ => by simp, fun _ => by simp⟩,
    by simp [flowVal]⟩
  have hbound : ∀ f, ValidFlow a b c f → flowVal f ≤ N := fun f hf =>
    Finset.sum_le_sum fun u _ => hf.2.1 u
  let kmax := Nat.findGreatest P N
  have hkmax : P kmax := Nat.findGreatest_spec (Nat.zero_le N) hP0
  rcases hkmax with ⟨f, hvalid, hfval⟩
  have hmax : ∀ f', ValidFlow a b c f' → flowVal f' ≤ flowVal f := by
    intro f' hf'
    rw [hfval]
    exact Nat.le_findGreatest (hbound f' hf') ⟨f', hf', rfl⟩
  have hnoaug := no_augPath_of_max hvalid hmax
  let A : Finset α := Finset.univ.filter fun u => ResReach a c f (Sum.inl u)
  let B : Finset β := Finset.univ.filter fun v => ¬ ResReach a c f (Sum.inr v)
  have houtA : ∀ u, u ∈ Aᶜ → ∑ v, f u v = a u := by
    intro u hu
    have hnr : ¬ ResReach a c f (Sum.inl u) := by
      simp only [A, Finset.mem_compl, Finset.mem_filter, Finset.mem_univ, true_and] at hu; exact hu
    have hge : a u ≤ ∑ v, f u v := by
      by_contra hlt'; push Not at hlt'; exact hnr (ResReach.start u hlt')
    exact le_antisymm (hvalid.2.1 u) hge
  have hinBc : ∀ v, v ∈ Bᶜ → ∑ u, f u v = b v := by
    intro v hv
    have hr : ResReach a c f (Sum.inr v) := by
      simp only [B, Finset.mem_compl, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hv
      exact hv
    have hge : b v ≤ ∑ u, f u v := by
      by_contra hlt'; push Not at hlt'
      obtain ⟨p, hne', hst, hfw, hbw, hv_end⟩ := resReach_to_prefix hr
      exact hnoaug ⟨p, hne', hst, by rw [hv_end]; exact hlt', hfw, hbw⟩
    exact le_antisymm (hvalid.2.2 v) hge
  have hAB_cap : ∀ u ∈ A, ∀ v ∈ B, f u v = c u v := by
    intro u hu v hv
    have hru : ResReach a c f (Sum.inl u) := (Finset.mem_filter.mp hu).2
    have hnrv : ¬ ResReach a c f (Sum.inr v) := (Finset.mem_filter.mp hv).2
    have hge : c u v ≤ f u v := by
      by_contra hlt'; push Not at hlt'; exact hnrv (ResReach.fwd u v hru hlt')
    exact le_antisymm (hvalid.1 u v) hge
  have hAcBc_zero : ∀ u ∈ Aᶜ, ∀ v ∈ Bᶜ, f u v = 0 := by
    intro u hu v hv
    have hnru : ¬ ResReach a c f (Sum.inl u) := by
      simp only [A, Finset.mem_compl, Finset.mem_filter, Finset.mem_univ, true_and] at hu; exact hu
    have hrv : ResReach a c f (Sum.inr v) := by
      simp only [B, Finset.mem_compl, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hv
      exact hv
    by_contra hne0
    exact hnru (ResReach.bwd u v hrv (Nat.pos_of_ne_zero hne0))
  refine ⟨f, A, B, hvalid, ?_⟩
  have h1 : flowVal f = (∑ u ∈ A, ∑ v, f u v) + ∑ u ∈ Aᶜ, ∑ v, f u v := by
    unfold flowVal; exact (Finset.sum_add_sum_compl A _).symm
  have hAc : ∑ u ∈ Aᶜ, ∑ v, f u v = ∑ u ∈ Aᶜ, a u :=
    Finset.sum_congr rfl fun u hu => houtA u hu
  have hA : ∑ u ∈ A, ∑ v, f u v = (∑ u ∈ A, ∑ v ∈ B, c u v) + ∑ v ∈ Bᶜ, b v := by
    have hsplit : ∑ u ∈ A, ∑ v, f u v =
        (∑ u ∈ A, ∑ v ∈ B, f u v) + ∑ u ∈ A, ∑ v ∈ Bᶜ, f u v := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun u _ => (Finset.sum_add_sum_compl B (f u)).symm
    rw [hsplit]
    congr 1
    · exact Finset.sum_congr rfl fun u hu => Finset.sum_congr rfl fun v hv => hAB_cap u hu v hv
    · rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun v hv => ?_
      rw [← hinBc v hv]
      have hzero_c : ∑ u ∈ Aᶜ, f u v = 0 :=
        Finset.sum_eq_zero fun u hu => hAcBc_zero u hu v hv
      have := (Finset.sum_add_sum_compl A (fun u => f u v)).symm
      omega
  omega

/-- Step-1 greedy binary matrix completion: given a binary flow `A₀` on `Fin p × Fin p` with
row sums `≤ d_row t ≤ p` and column sums `≤ d_col u ≤ p`, flipping zeros greedily produces a
edge set `A ⊆ Fin p × Fin p` with row degrees `≥ d_row t`, column degrees `≥ d_col u`, and
`A.card + flowVal A₀ ≤ (∑ t, d_row t) + (∑ u, d_col u)`. -/
theorem complete_binary_matrix_degrees {p : ℕ}
    (d_row d_col : Fin p → ℕ)
    (hrow_le : ∀ t, d_row t ≤ p) (hcol_le : ∀ u, d_col u ≤ p)
    (A₀ : Fin p → Fin p → ℕ)
    (hvalid : ValidFlow d_row d_col (fun _ _ => 1) A₀) :
    ∃ A : Finset (Fin p × Fin p),
      (∀ t, d_row t ≤ (A.filter (fun e => e.1 = t)).card) ∧
      (∀ u, d_col u ≤ (A.filter (fun e => e.2 = u)).card) ∧
      A.card + flowVal A₀ ≤ (∑ t, d_row t) + ∑ u, d_col u := by
  classical
  -- Base edge set from `A₀`
  let E₀ : Finset (Fin p × Fin p) := Finset.univ.filter fun e => A₀ e.1 e.2 = 1
  have hrow0 : ∀ t, (E₀.filter (fun e => e.1 = t)).card = ∑ u, A₀ t u := by
    intro t
    have h1 : (E₀.filter (fun e => e.1 = t)).card =
        (Finset.univ.filter fun u : Fin p => A₀ t u = 1).card := by
      refine Finset.card_bij (fun e _ => e.2) ?_ ?_ ?_
      · intro e he
        simp only [E₀, Finset.mem_filter, Finset.mem_univ, true_and] at he ⊢
        rw [← he.2]; exact he.1
      · intro e₁ he₁ e₂ he₂ h2
        simp only [E₀, Finset.mem_filter, Finset.mem_univ, true_and] at he₁ he₂
        exact Prod.ext (he₁.2.trans he₂.2.symm) h2
      · intro u hu
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hu
        exact ⟨(t, u), by simp [E₀, hu], rfl⟩
    rw [h1, Finset.card_filter]
    refine Finset.sum_congr rfl fun u _ => ?_
    have hle : A₀ t u ≤ 1 := hvalid.1 t u
    split_ifs with h <;> omega
  have hcol0 : ∀ u, (E₀.filter (fun e => e.2 = u)).card = ∑ t, A₀ t u := by
    intro u
    have h1 : (E₀.filter (fun e => e.2 = u)).card =
        (Finset.univ.filter fun t : Fin p => A₀ t u = 1).card := by
      refine Finset.card_bij (fun e _ => e.1) ?_ ?_ ?_
      · intro e he
        simp only [E₀, Finset.mem_filter, Finset.mem_univ, true_and] at he ⊢
        rw [← he.2]; exact he.1
      · intro e₁ he₁ e₂ he₂ h1'
        simp only [E₀, Finset.mem_filter, Finset.mem_univ, true_and] at he₁ he₂
        exact Prod.ext h1' (he₁.2.trans he₂.2.symm)
      · intro t ht
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ht
        exact ⟨(t, u), by simp [E₀, ht], rfl⟩
    rw [h1, Finset.card_filter]
    refine Finset.sum_congr rfl fun t _ => ?_
    have hle : A₀ t u ≤ 1 := hvalid.1 t u
    split_ifs with h <;> omega
  -- Phase 1: flip `d_row t - ∑ u, A₀ t u` zeros in each row `t`
  have hpickR : ∀ t : Fin p, ∃ Z : Finset (Fin p),
      Z ⊆ Finset.univ.filter (fun u => A₀ t u ≠ 1) ∧ Z.card = d_row t - ∑ u, A₀ t u := by
    intro t
    apply Finset.exists_subset_card_eq
    have hcard_zeros : (Finset.univ.filter fun u : Fin p => A₀ t u ≠ 1).card = p - ∑ u, A₀ t u := by
      have hpart := Finset.card_filter_add_card_filter_not
        (s := (Finset.univ : Finset (Fin p))) (p := fun u : Fin p => A₀ t u = 1)
      have h1 : (Finset.univ.filter fun u : Fin p => A₀ t u = 1).card = ∑ u, A₀ t u := by
        rw [Finset.card_filter]
        refine Finset.sum_congr rfl fun u _ => ?_
        have hle : A₀ t u ≤ 1 := hvalid.1 t u
        split_ifs <;> omega
      simp only [Finset.card_univ, Fintype.card_fin] at hpart
      have h2 : (Finset.univ.filter fun u : Fin p => A₀ t u ≠ 1) =
          (Finset.univ.filter fun u : Fin p => ¬ A₀ t u = 1) := rfl
      rw [h2]; omega
    have := hrow_le t; have := hvalid.2.1 t; omega
  choose ZR hZR_sub hZR_card using hpickR
  let E₁ : Finset (Fin p × Fin p) := E₀ ∪ Finset.univ.biUnion fun t => (ZR t).image fun u => (t, u)
  have hE₀_sub_E₁ : E₀ ⊆ E₁ := Finset.subset_union_left
  have hE₁_row : ∀ t, (E₁.filter (fun e => e.1 = t)).card = d_row t := by
    intro t
    have hfilt : E₁.filter (fun e => e.1 = t) =
        E₀.filter (fun e => e.1 = t) ∪ (ZR t).image (fun u => (t, u)) := by
      ext ⟨t', u'⟩
      simp only [E₁, Finset.mem_filter, Finset.mem_union, Finset.mem_biUnion, Finset.mem_univ,
        true_and, Finset.mem_image, Prod.mk.injEq]
      constructor
      · rintro ⟨h0 | ⟨t₀, u₀, hu₀, rfl, rfl⟩, rfl⟩
        · exact Or.inl ⟨h0, rfl⟩
        · exact Or.inr ⟨u₀, hu₀, rfl, rfl⟩
      · rintro (⟨h0, rfl⟩ | ⟨u₀, hu₀, rfl, rfl⟩)
        · exact ⟨Or.inl h0, rfl⟩
        · exact ⟨Or.inr ⟨t, u₀, hu₀, rfl, rfl⟩, rfl⟩
    rw [hfilt, Finset.card_union_of_disjoint]
    · have hinj : Function.Injective (fun u : Fin p => (t, u)) := fun _ _ h => (Prod.mk.inj h).2
      rw [hrow0 t, Finset.card_image_of_injective _ hinj, hZR_card t]
      exact Nat.add_sub_of_le (hvalid.2.1 t)
    · rw [Finset.disjoint_left]
      intro e he₀ hez
      rcases Finset.mem_image.mp hez with ⟨u, hu, rfl⟩
      have hne : A₀ t u ≠ 1 := (Finset.mem_filter.mp (hZR_sub t hu)).2
      have heq : A₀ t u = 1 := (Finset.mem_filter.mp (Finset.mem_filter.mp he₀).1).2
      exact hne heq
  have hE₁_card : E₁.card = ∑ t, d_row t := by
    have hpart : E₁ = Finset.univ.biUnion fun t : Fin p => E₁.filter (fun e => e.1 = t) := by
      ext e; simp
    rw [hpart, Finset.card_biUnion]
    · exact Finset.sum_congr rfl fun t _ => hE₁_row t
    · intro t₁ _ t₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro e h1 h2
      simp only [Finset.mem_filter] at h1 h2
      exact hne (h1.2.symm.trans h2.2)
  -- Phase 2: flip `d_col u - col_u(E₁)` zeros in each column `u`
  have hpickC : ∀ u : Fin p, ∃ W : Finset (Fin p),
      W ⊆ Finset.univ.filter (fun t => (t, u) ∉ E₁) ∧
      W.card = d_col u - (E₁.filter (fun e => e.2 = u)).card := by
    intro u
    apply Finset.exists_subset_card_eq
    have hcard_zeros : (Finset.univ.filter fun t : Fin p => (t, u) ∉ E₁).card =
        p - (E₁.filter (fun e => e.2 = u)).card := by
      have hpart := Finset.card_filter_add_card_filter_not
        (s := (Finset.univ : Finset (Fin p))) (p := fun t : Fin p => (t, u) ∈ E₁)
      have h1 : (Finset.univ.filter fun t : Fin p => (t, u) ∈ E₁).card =
          (E₁.filter (fun e => e.2 = u)).card := by
        refine Finset.card_bij (fun t _ => (t, u)) ?_ ?_ ?_
        · intro t ht; exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp ht).2, rfl⟩
        · intro t₁ _ t₂ _ h; exact (Prod.mk.inj h).1
        · intro e he; simp only [Finset.mem_filter] at he
          exact ⟨e.1, by simp [← he.2, he.1], Prod.ext rfl he.2.symm⟩
      simp only [Finset.card_univ, Fintype.card_fin] at hpart
      omega
    have := hcol_le u; omega
  choose WC hWC_sub hWC_card using hpickC
  let W_edges : Finset (Fin p × Fin p) := Finset.univ.biUnion fun u => (WC u).image fun t => (t, u)
  let A : Finset (Fin p × Fin p) := E₁ ∪ W_edges
  refine ⟨A, ?_, ?_, ?_⟩
  · intro t
    calc d_row t = (E₁.filter (fun e => e.1 = t)).card := (hE₁_row t).symm
      _ ≤ (A.filter (fun e => e.1 = t)).card :=
          Finset.card_le_card (Finset.filter_subset_filter _ Finset.subset_union_left)
  · intro u
    have hfilt : A.filter (fun e => e.2 = u) =
        E₁.filter (fun e => e.2 = u) ∪ (WC u).image (fun t => (t, u)) := by
      ext ⟨t', u'⟩
      simp only [A, W_edges, Finset.mem_filter, Finset.mem_union, Finset.mem_biUnion,
        Finset.mem_univ, true_and, Finset.mem_image, Prod.mk.injEq]
      constructor
      · rintro ⟨h1 | ⟨u₀, t₀, ht₀, rfl, rfl⟩, rfl⟩
        · exact Or.inl ⟨h1, rfl⟩
        · exact Or.inr ⟨t₀, ht₀, rfl, rfl⟩
      · rintro (⟨h1, rfl⟩ | ⟨t₀, ht₀, rfl, rfl⟩)
        · exact ⟨Or.inl h1, rfl⟩
        · exact ⟨Or.inr ⟨u, t₀, ht₀, rfl, rfl⟩, rfl⟩
    rw [hfilt, Finset.card_union_of_disjoint]
    · have hinj : Function.Injective (fun t : Fin p => (t, u)) := fun _ _ h => (Prod.mk.inj h).1
      rw [Finset.card_image_of_injective _ hinj, hWC_card u]
      omega
    · rw [Finset.disjoint_left]
      intro e he1 hew
      rcases Finset.mem_image.mp hew with ⟨t, ht, rfl⟩
      exact (Finset.mem_filter.mp (hWC_sub u ht)).2 (Finset.mem_filter.mp he1).1
  · have hW_le : W_edges.card ≤ ∑ u : Fin p, (d_col u - ∑ t, A₀ t u) := by
      calc W_edges.card
          ≤ ∑ u : Fin p, ((WC u).image fun t => (t, u)).card := Finset.card_biUnion_le
        _ = ∑ u : Fin p, (WC u).card := by
            refine Finset.sum_congr rfl fun u _ =>
              Finset.card_image_of_injective _ (fun _ _ h => (Prod.mk.inj h).1)
        _ = ∑ u : Fin p, (d_col u - (E₁.filter (fun e => e.2 = u)).card) :=
            Finset.sum_congr rfl fun u _ => hWC_card u
        _ ≤ ∑ u : Fin p, (d_col u - ∑ t, A₀ t u) := by
            refine Finset.sum_le_sum fun u _ => ?_
            have hge : ∑ t, A₀ t u ≤ (E₁.filter (fun e => e.2 = u)).card := by
              rw [← hcol0 u]
              exact Finset.card_le_card (Finset.filter_subset_filter _ hE₀_sub_E₁)
            omega
    have hsum_col : (∑ u : Fin p, (d_col u - ∑ t, A₀ t u)) + flowVal A₀ = ∑ u : Fin p, d_col u := by
      have hf : flowVal A₀ = ∑ u : Fin p, ∑ t : Fin p, A₀ t u := by
        unfold flowVal; exact Finset.sum_comm
      rw [hf, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun u _ => Nat.sub_add_cancel (hvalid.2.2 u)
    have hA_le : A.card ≤ E₁.card + W_edges.card := Finset.card_union_le E₁ W_edges
    omega

end BipartiteMaxFlow

-- ============================================================================
-- SECTION 3: KŐNIG'S LINE-COLORING THEOREM (1916)
-- ============================================================================

section Konig

/-- A `Δ`-regular bipartite multigraph `R : γ → δ → ℕ` decomposes into `Δ` perfect matchings. -/
theorem konig_regular {γ δ : Type*} [Fintype γ] [Fintype δ] [DecidableEq γ] [DecidableEq δ] :
    ∀ (Δ : ℕ) (R : γ → δ → ℕ),
      (∀ x, ∑ y, R x y = Δ) →
      (∀ y, ∑ x, R x y = Δ) →
      ∃ P : Fin Δ → γ → δ → ℕ,
        (∀ x y, ∑ c, P c x y = R x y) ∧
        (∀ c x, ∑ y, P c x y = 1) ∧
        (∀ c y, ∑ x, P c x y = 1) := by
  intro Δ
  induction Δ with
  | zero =>
    intro R hrow _
    refine ⟨fun c => Fin.elim0 c, ?_, fun c => Fin.elim0 c, fun c => Fin.elim0 c⟩
    intro x y
    simp only [Finset.univ_eq_empty, Finset.sum_empty]
    exact (Finset.sum_eq_zero_iff.mp (hrow x) y (Finset.mem_univ y)).symm
  | succ Δ ih =>
    intro R hrow hcol
    let t : γ → Finset δ := fun x => Finset.univ.filter fun y => 0 < R x y
    have hHall : ∀ s : Finset γ, s.card ≤ (s.biUnion t).card := by
      intro s
      have h1 : (Δ + 1) * s.card ≤ (Δ + 1) * (s.biUnion t).card := by
        calc (Δ + 1) * s.card
            = ∑ x ∈ s, (Δ + 1) := by rw [Finset.sum_const, smul_eq_mul, mul_comm]
          _ = ∑ x ∈ s, ∑ y, R x y := Finset.sum_congr rfl fun x _ => (hrow x).symm
          _ = ∑ x ∈ s, ∑ y ∈ s.biUnion t, R x y := by
              refine Finset.sum_congr rfl fun x hx => ?_
              symm
              refine Finset.sum_subset (Finset.subset_univ _) fun y _ hy => ?_
              by_contra hne
              exact hy (Finset.mem_biUnion.mpr ⟨x, hx, Finset.mem_filter.mpr
                ⟨Finset.mem_univ y, Nat.pos_of_ne_zero hne⟩⟩)
          _ = ∑ y ∈ s.biUnion t, ∑ x ∈ s, R x y := Finset.sum_comm
          _ ≤ ∑ y ∈ s.biUnion t, ∑ x, R x y :=
              Finset.sum_le_sum fun y _ => Finset.sum_le_univ_sum_of_nonneg (fun _ => Nat.zero_le _)
          _ = ∑ y ∈ s.biUnion t, (Δ + 1) := Finset.sum_congr rfl fun y _ => hcol y
          _ = (Δ + 1) * (s.biUnion t).card := by rw [Finset.sum_const, smul_eq_mul, mul_comm]
      exact Nat.le_of_mul_le_mul_left h1 (Nat.succ_pos Δ)
    obtain ⟨f, hfinj, hfmem⟩ :=
      (Finset.all_card_le_biUnion_card_iff_existsInjective' t).mp hHall
    have hfpos : ∀ x, 0 < R x (f x) := fun x => (Finset.mem_filter.mp (hfmem x)).2
    have hcard_eq : Fintype.card γ = Fintype.card δ := by
      have htot : (Δ + 1) * Fintype.card γ = (Δ + 1) * Fintype.card δ := by
        calc (Δ + 1) * Fintype.card γ
            = ∑ x : γ, (Δ + 1) := by rw [Finset.sum_const, Finset.card_univ, smul_eq_mul, mul_comm]
          _ = ∑ x : γ, ∑ y : δ, R x y := Finset.sum_congr rfl fun x _ => (hrow x).symm
          _ = ∑ y : δ, ∑ x : γ, R x y := Finset.sum_comm
          _ = ∑ y : δ, (Δ + 1) := Finset.sum_congr rfl fun y _ => hcol y
          _ = (Δ + 1) * Fintype.card δ := by rw [Finset.sum_const, Finset.card_univ, smul_eq_mul, mul_comm]
      exact Nat.eq_of_mul_eq_mul_left (Nat.succ_pos Δ) htot
    have hfbij : Function.Bijective f :=
      (Fintype.bijective_iff_injective_and_card f).mpr ⟨hfinj, hcard_eq⟩
    let e : γ ≃ δ := Equiv.ofBijective f hfbij
    let M₀ : γ → δ → ℕ := fun x y => if y = f x then 1 else 0
    let R' : γ → δ → ℕ := fun x y => R x y - M₀ x y
    have hM₀_le : ∀ x y, M₀ x y ≤ R x y := by
      intro x y; dsimp [M₀]; split_ifs with h
      · subst h; exact hfpos x
      · exact Nat.zero_le _
    have hM₀_row : ∀ x, ∑ y, M₀ x y = 1 := fun x => by simp [M₀]
    have hM₀_col : ∀ y, ∑ x, M₀ x y = 1 := by
      intro y
      have : ∀ x, M₀ x y = if x = e.symm y then 1 else 0 := by
        intro x; dsimp [M₀]
        have hiff : y = f x ↔ x = e.symm y := by
          constructor
          · intro h; apply e.injective; simpa [e] using h.symm
          · intro h; subst h; symm; exact e.apply_symm_apply y
        simp [hiff]
      simp_rw [this]; simp
    have hR'_row : ∀ x, ∑ y, R' x y = Δ := by
      intro x
      have hadd : ∑ y, R' x y + ∑ y, M₀ x y = ∑ y, R x y := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun y _ => Nat.sub_add_cancel (hM₀_le x y)
      rw [hM₀_row x, hrow x] at hadd; omega
    have hR'_col : ∀ y, ∑ x, R' x y = Δ := by
      intro y
      have hadd : ∑ x, R' x y + ∑ x, M₀ x y = ∑ x, R x y := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun x _ => Nat.sub_add_cancel (hM₀_le x y)
      rw [hM₀_col y, hcol y] at hadd; omega
    obtain ⟨P', hP'_sum, hP'_row, hP'_col⟩ := ih R' hR'_row hR'_col
    refine ⟨Fin.cons M₀ P', ?_, ?_, ?_⟩
    · intro x y
      rw [Fin.sum_univ_succ, Fin.cons_zero]
      simp only [Fin.cons_succ]
      rw [hP'_sum x y]
      exact Nat.add_sub_cancel' (hM₀_le x y)
    · intro c x
      refine Fin.cases (hM₀_row x) (fun i => hP'_row i x) c
    · intro c y
      refine Fin.cases (hM₀_col y) (fun i => hP'_col i y) c

/-- Kőnig's Line-Coloring Theorem for arbitrary bipartite multigraphs of maximum degree `≤ Δ`
(via the Mendelsohn–Dulmage double-copy `Δ`-regularization). -/
theorem konig_multigraph {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (Δ : ℕ) (M : α → β → ℕ)
    (hrow : ∀ u, ∑ v, M u v ≤ Δ)
    (hcol : ∀ v, ∑ u, M u v ≤ Δ) :
    ∃ P : Fin Δ → α → β → ℕ,
      (∀ u v, ∑ c, P c u v = M u v) ∧
      (∀ c u, ∑ v, P c u v ≤ 1) ∧
      (∀ c v, ∑ u, P c u v ≤ 1) := by
  let R : (α ⊕ β) → (β ⊕ α) → ℕ := fun x y =>
    match x, y with
    | Sum.inl u, Sum.inl v => M u v
    | Sum.inl u, Sum.inr u' => if u = u' then Δ - ∑ v, M u v else 0
    | Sum.inr v, Sum.inl v' => if v = v' then Δ - ∑ u, M u v else 0
    | Sum.inr v, Sum.inr u => M u v
  have hR_row : ∀ x, ∑ y, R x y = Δ := by
    rintro (u | v)
    · rw [Fintype.sum_sum_type]
      simp only [R, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      exact Nat.add_sub_of_le (hrow u)
    · rw [Fintype.sum_sum_type]
      simp only [R, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
      exact Nat.sub_add_cancel (hcol v)
  have hR_col : ∀ y, ∑ x, R x y = Δ := by
    rintro (v | u)
    · rw [Fintype.sum_sum_type]
      simp only [R, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      exact Nat.add_sub_of_le (hcol v)
    · rw [Fintype.sum_sum_type]
      simp only [R, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      exact Nat.sub_add_cancel (hrow u)
  obtain ⟨Q, hQ_sum, hQ_row, hQ_col⟩ := konig_regular Δ R hR_row hR_col
  refine ⟨fun c u v => Q c (Sum.inl u) (Sum.inl v), ?_, ?_, ?_⟩
  · intro u v; exact hQ_sum (Sum.inl u) (Sum.inl v)
  · intro c u
    have h := hQ_row c (Sum.inl u)
    rw [Fintype.sum_sum_type] at h
    exact le_trans (Nat.le_add_right _ _) h.le
  · intro c v
    have h := hQ_col c (Sum.inl v)
    rw [Fintype.sum_sum_type] at h
    exact le_trans (Nat.le_add_right _ _) h.le

/-- Proper `k`-edge-coloring predicate for a simple bipartite graph `E ⊆ α × β`. -/
def IsProperEdgeColoring {α β : Type*} (E : Finset (α × β)) (k : ℕ) (c : α × β → ℕ) : Prop :=
  (∀ e ∈ E, c e < k) ∧
  (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.1 = e₂.1 → c e₁ = c e₂ → e₁ = e₂) ∧
  (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.2 = e₂.2 → c e₁ = c e₂ → e₁ = e₂)

/-- **Kőnig's Line-Coloring Theorem for Simple Bipartite Graphs:**
Every simple bipartite graph `E ⊆ α × β` of maximum degree `≤ Δ` admits a proper edge-coloring
using colors in `{0, ..., Δ - 1}`. -/
theorem konig_edge_coloring {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (E : Finset (α × β)) (Δ : ℕ)
    (hrow : ∀ u, (E.filter fun e => e.1 = u).card ≤ Δ)
    (hcol : ∀ v, (E.filter fun e => e.2 = v).card ≤ Δ) :
    ∃ c : α × β → ℕ, IsProperEdgeColoring E Δ c := by
  classical
  let M : α → β → ℕ := fun u v => if (u, v) ∈ E then 1 else 0
  have hM_row : ∀ u, ∑ v, M u v ≤ Δ := by
    intro u
    have h : ∑ v, M u v = (E.filter fun e => e.1 = u).card := by
      have h1 : ∑ v, M u v = (Finset.univ.filter fun v : β => (u, v) ∈ E).card := by
        rw [Finset.card_filter]
      rw [h1]
      refine Finset.card_bij (fun v _ => (u, v)) ?_ ?_ ?_
      · intro v hv; exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hv).2, rfl⟩
      · intro v₁ _ v₂ _ h; exact (Prod.mk.inj h).2
      · intro e he; simp only [Finset.mem_filter] at he
        exact ⟨e.2, by simp [← he.2, he.1], Prod.ext he.2.symm rfl⟩
    rw [h]; exact hrow u
  have hM_col : ∀ v, ∑ u, M u v ≤ Δ := by
    intro v
    have h : ∑ u, M u v = (E.filter fun e => e.2 = v).card := by
      have h1 : ∑ u, M u v = (Finset.univ.filter fun u : α => (u, v) ∈ E).card := by
        rw [Finset.card_filter]
      rw [h1]
      refine Finset.card_bij (fun u _ => (u, v)) ?_ ?_ ?_
      · intro u hu; exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hu).2, rfl⟩
      · intro u₁ _ u₂ _ h; exact (Prod.mk.inj h).1
      · intro e he; simp only [Finset.mem_filter] at he
        exact ⟨e.1, by simp [← he.2, he.1], Prod.ext rfl he.2.symm⟩
    rw [h]; exact hcol v
  obtain ⟨P, hP_sum, hP_row, hP_col⟩ := konig_multigraph Δ M hM_row hM_col
  have hex : ∀ e : α × β, e ∈ E → ∃ i : Fin Δ, P i e.1 e.2 = 1 := by
    intro ⟨u, v⟩ huv
    have hsum : ∑ i : Fin Δ, P i u v = 1 := by simpa [M, huv] using hP_sum u v
    by_contra hnone
    push Not at hnone
    have hzero : ∀ i : Fin Δ, P i u v = 0 := by
      intro i
      have hle : P i u v ≤ 1 := by
        rw [← hsum]
        exact Finset.single_le_sum (f := fun j => P j u v) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
      have hne : P i u v ≠ 1 := hnone i
      omega
    have h0 : ∑ i : Fin Δ, P i u v = 0 := Finset.sum_eq_zero fun i _ => hzero i
    omega
  let c : α × β → ℕ := fun e => if h : e ∈ E then (Classical.choose (hex e h)).val else 0
  have hc_lt : ∀ e ∈ E, c e < Δ := by
    intro e he
    simp only [c, dif_pos he]
    exact (Classical.choose (hex e he)).isLt
  have hc_one : ∀ e (he : e ∈ E), P ⟨c e, hc_lt e he⟩ e.1 e.2 = 1 := by
    intro e he
    have hspec := Classical.choose_spec (hex e he)
    have hfin : (⟨c e, hc_lt e he⟩ : Fin Δ) = Classical.choose (hex e he) := by
      apply Fin.ext; simp [c, dif_pos he]
    rw [hfin]; exact hspec
  refine ⟨c, hc_lt, ?_, ?_⟩
  · intro e₁ he₁ e₂ he₂ h1 hceq
    by_contra hne
    have h2ne : e₁.2 ≠ e₂.2 := fun h2 => hne (Prod.ext h1 h2)
    let ci : Fin Δ := ⟨c e₁, hc_lt e₁ he₁⟩
    have hp1 : P ci e₁.1 e₁.2 = 1 := hc_one e₁ he₁
    have hp2 : P ci e₁.1 e₂.2 = 1 := by
      rw [h1]
      have hfin : ci = ⟨c e₂, hc_lt e₂ he₂⟩ := Fin.ext hceq
      rw [hfin]; exact hc_one e₂ he₂
    have hle := hP_row ci e₁.1
    have hpair : P ci e₁.1 e₁.2 + P ci e₁.1 e₂.2 ≤ ∑ v, P ci e₁.1 v := by
      rw [← Finset.sum_pair h2ne]
      exact Finset.sum_le_sum_of_subset (Finset.subset_univ _)
    omega
  · intro e₁ he₁ e₂ he₂ h2 hceq
    by_contra hne
    have h1ne : e₁.1 ≠ e₂.1 := fun h1 => hne (Prod.ext h1 h2)
    let ci : Fin Δ := ⟨c e₁, hc_lt e₁ he₁⟩
    have hp1 : P ci e₁.1 e₁.2 = 1 := hc_one e₁ he₁
    have hp2 : P ci e₂.1 e₁.2 = 1 := by
      rw [h2]
      have hfin : ci = ⟨c e₂, hc_lt e₂ he₂⟩ := Fin.ext hceq
      rw [hfin]; exact hc_one e₂ he₂
    have hle := hP_col ci e₁.2
    have hpair : P ci e₁.1 e₁.2 + P ci e₂.1 e₁.2 ≤ ∑ u, P ci u e₁.2 := by
      have h1 : P ci e₁.1 e₁.2 + P ci e₂.1 e₁.2 = ∑ u ∈ ({e₁.1, e₂.1} : Finset α), P ci u e₁.2 :=
        (Finset.sum_pair (f := fun u => P ci u e₁.2) h1ne).symm
      rw [h1]
      exact Finset.sum_le_sum_of_subset (Finset.subset_univ _)
    omega

end Konig

-- ============================================================================
-- SECTION 4: DE WERRA'S EQUITABLE EDGE-COLORING THEOREM (1971)
-- ============================================================================

section DeWerra

/-- A bipartite matching: distinct edges share neither left nor right endpoint. -/
def IsBipartiteMatching {α β : Type*} (M : Finset (α × β)) : Prop :=
  (∀ e₁ ∈ M, ∀ e₂ ∈ M, e₁.1 = e₂.1 → e₁ = e₂) ∧
  (∀ e₁ ∈ M, ∀ e₂ ∈ M, e₁.2 = e₂.2 → e₁ = e₂)

/-- Inductive odd alternating Kempe-component swap lemma:
Given two disjoint matchings `M_a, M_b` with `M_b.card < M_a.card`, there exist subsets
`A' ⊆ M_a`, `B' ⊆ M_b` with `A'.card = B'.card + 1` that are completely isolated from
`(M_a \ A')` and `(M_b \ B')` (no shared left or right endpoints). -/
theorem exists_odd_alternating_swap {α β : Type*} [DecidableEq α] [DecidableEq β] :
    ∀ n : ℕ, ∀ (M_a M_b : Finset (α × β)),
      M_a.card = n →
      IsBipartiteMatching M_a →
      IsBipartiteMatching M_b →
      Disjoint M_a M_b →
      M_b.card < M_a.card →
      ∃ (A' B' : Finset (α × β)),
        A' ⊆ M_a ∧ B' ⊆ M_b ∧
        A'.card = B'.card + 1 ∧
        (∀ ea ∈ A', ∀ eb ∈ M_b \ B', ea.1 ≠ eb.1 ∧ ea.2 ≠ eb.2) ∧
        (∀ eb ∈ B', ∀ ea ∈ M_a \ A', eb.1 ≠ ea.1 ∧ eb.2 ≠ ea.2) := by
  intro n
  induction n with
  | zero =>
    intro M_a M_b hcard _ _ _ hlt
    omega
  | succ n ih =>
    intro M_a M_b hcard hMa hMb hdisj hlt
    -- Pigeonhole on left endpoints: `|L_b| = |M_b| < |M_a| = |L_a|`
    have hLa_card : (M_a.image Prod.fst).card = M_a.card :=
      Finset.card_image_of_injOn fun e₁ he₁ e₂ he₂ h => hMa.1 e₁ he₁ e₂ he₂ h
    have hLb_card : (M_b.image Prod.fst).card = M_b.card :=
      Finset.card_image_of_injOn fun e₁ he₁ e₂ he₂ h => hMb.1 e₁ he₁ e₂ he₂ h
    have hlt_L : (M_b.image Prod.fst).card < (M_a.image Prod.fst).card := by omega
    obtain ⟨u₀, hu₀a, hu₀b⟩ := Finset.exists_mem_notMem_of_card_lt_card hlt_L
    rcases Finset.mem_image.mp hu₀a with ⟨⟨u₀', v₀⟩, he₀_mem, rfl⟩
    have hu₀_not_Mb : ∀ eb ∈ M_b, eb.1 ≠ u₀' := by
      intro eb heb h1
      exact hu₀b (Finset.mem_image.mpr ⟨eb, heb, h1⟩)
    by_cases hv₀ : ∃ eb ∈ M_b, eb.2 = v₀
    · rcases hv₀ with ⟨⟨u₁, v₁⟩, heb_mem, hv₀_eq⟩
      dsimp only at hv₀_eq
      rw [hv₀_eq] at heb_mem
      let M_a' := M_a.erase (u₀', v₀)
      let M_b' := M_b.erase (u₁, v₀)
      have hMa'_card : M_a'.card = n := by
        rw [Finset.card_erase_of_mem he₀_mem]; omega
      have hMb'_card : M_b'.card + 1 = M_b.card := by
        have h1 : M_b'.card = M_b.card - 1 := Finset.card_erase_of_mem heb_mem
        have hpos : 0 < M_b.card := Finset.card_pos.mpr ⟨(u₁, v₀), heb_mem⟩
        omega
      have hMa' : IsBipartiteMatching M_a' :=
        ⟨fun e₁ h1 e₂ h2 => hMa.1 e₁ (Finset.mem_of_mem_erase h1) e₂ (Finset.mem_of_mem_erase h2),
         fun e₁ h1 e₂ h2 => hMa.2 e₁ (Finset.mem_of_mem_erase h1) e₂ (Finset.mem_of_mem_erase h2)⟩
      have hMb' : IsBipartiteMatching M_b' :=
        ⟨fun e₁ h1 e₂ h2 => hMb.1 e₁ (Finset.mem_of_mem_erase h1) e₂ (Finset.mem_of_mem_erase h2),
         fun e₁ h1 e₂ h2 => hMb.2 e₁ (Finset.mem_of_mem_erase h1) e₂ (Finset.mem_of_mem_erase h2)⟩
      have hdisj' : Disjoint M_a' M_b' :=
        Disjoint.mono (Finset.erase_subset _ _) (Finset.erase_subset _ _) hdisj
      obtain ⟨A', B', hA'sub, hB'sub, hcard', hisoA, hisoB⟩ :=
        ih M_a' M_b' hMa'_card hMa' hMb' hdisj' (by omega)
      have hA'sub_full : A' ⊆ M_a := hA'sub.trans (Finset.erase_subset _ _)
      have hB'sub_full : B' ⊆ M_b := hB'sub.trans (Finset.erase_subset _ _)
      have he₀_notA' : (u₀', v₀) ∉ A' := fun h => (Finset.mem_erase.mp (hA'sub h)).1 rfl
      have heb_notB' : (u₁, v₀) ∉ B' := fun h => (Finset.mem_erase.mp (hB'sub h)).1 rfl
      by_cases hu₁ : ∃ ea ∈ A', ea.1 = u₁
      · -- Extend `(A', B')` with `(u₀', v₀)` and `(u₁, v₀)`!
        refine ⟨insert (u₀', v₀) A', insert (u₁, v₀) B', ?_, ?_, ?_, ?_, ?_⟩
        · exact Finset.insert_subset he₀_mem hA'sub_full
        · exact Finset.insert_subset heb_mem hB'sub_full
        · rw [Finset.card_insert_of_notMem he₀_notA', Finset.card_insert_of_notMem heb_notB']
          omega
        · intro ea hea eb heb
          have heb' : eb ∈ M_b' \ B' := by
            rw [Finset.mem_sdiff] at heb ⊢
            refine ⟨Finset.mem_erase.mpr ⟨?_, heb.1⟩, fun h => heb.2 (Finset.mem_insert_of_mem h)⟩
            intro heq; exact heb.2 (heq ▸ Finset.mem_insert_self _ _)
          rcases Finset.mem_insert.mp hea with rfl | hea'
          · refine ⟨(hu₀_not_Mb eb (Finset.mem_sdiff.mp heb).1).symm, ?_⟩
            intro hv
            have hne : eb ≠ (u₁, v₀) := (Finset.mem_erase.mp (Finset.mem_sdiff.mp heb').1).1
            exact hne (hMb.2 eb (Finset.mem_sdiff.mp heb).1 (u₁, v₀) heb_mem hv.symm)
          · exact hisoA ea hea' eb heb'
        · intro eb heb ea hea
          have hea' : ea ∈ M_a' \ A' := by
            rw [Finset.mem_sdiff] at hea ⊢
            refine ⟨Finset.mem_erase.mpr ⟨?_, hea.1⟩, fun h => hea.2 (Finset.mem_insert_of_mem h)⟩
            intro heq; exact hea.2 (heq ▸ Finset.mem_insert_self _ _)
          rcases Finset.mem_insert.mp heb with rfl | heb'
          · refine ⟨?_, ?_⟩
            · intro h1
              rcases hu₁ with ⟨ea₀, hea₀, hea₀1⟩
              have heq : ea = ea₀ :=
                hMa.1 ea (Finset.mem_sdiff.mp hea).1 ea₀ (hA'sub_full hea₀) (h1.symm.trans hea₀1.symm)
              exact (Finset.mem_sdiff.mp hea').2 (heq ▸ hea₀)
            · intro h2
              have hne : ea ≠ (u₀', v₀) := (Finset.mem_erase.mp (Finset.mem_sdiff.mp hea').1).1
              exact hne (hMa.2 ea (Finset.mem_sdiff.mp hea).1 (u₀', v₀) he₀_mem h2.symm)
          · exact hisoB eb heb' ea hea'
      · -- Keep `(A', B')` directly!
        push Not at hu₁
        refine ⟨A', B', hA'sub_full, hB'sub_full, hcard', ?_, ?_⟩
        · intro ea hea eb heb
          by_cases hbe : eb = (u₁, v₀)
          · subst hbe
            refine ⟨hu₁ ea hea, ?_⟩
            intro h2
            have hne : ea ≠ (u₀', v₀) := (Finset.mem_erase.mp (hA'sub hea)).1
            exact hne (hMa.2 ea (hA'sub_full hea) (u₀', v₀) he₀_mem h2)
          · exact hisoA ea hea eb (Finset.mem_sdiff.mpr
              ⟨Finset.mem_erase.mpr ⟨hbe, (Finset.mem_sdiff.mp heb).1⟩, (Finset.mem_sdiff.mp heb).2⟩)
        · intro eb heb ea hea
          by_cases hae : ea = (u₀', v₀)
          · subst hae
            refine ⟨hu₀_not_Mb eb (hB'sub_full heb), ?_⟩
            intro h2
            have hne : eb ≠ (u₁, v₀) := (Finset.mem_erase.mp (hB'sub heb)).1
            exact hne (hMb.2 eb (hB'sub_full heb) (u₁, v₀) heb_mem h2)
          · exact hisoB eb heb ea (Finset.mem_sdiff.mpr
              ⟨Finset.mem_erase.mpr ⟨hae, (Finset.mem_sdiff.mp hea).1⟩, (Finset.mem_sdiff.mp hea).2⟩)
    · -- Case 1: `v₀` is not touched by `M_b` at all!
      push Not at hv₀
      refine ⟨{(u₀', v₀)}, ∅, Finset.singleton_subset_iff.mpr he₀_mem, Finset.empty_subset _, by simp, ?_, ?_⟩
      · intro ea hea eb heb
        rw [Finset.mem_singleton] at hea; subst hea
        have heb_mem := (Finset.mem_sdiff.mp heb).1
        exact ⟨(hu₀_not_Mb eb heb_mem).symm, (hv₀ eb heb_mem).symm⟩
      · intro eb heb; exact absurd heb (Finset.notMem_empty _)

/-- Quadratic color-class balance potential `∑_{i < k} |C_i|^2`. -/
private def colorPotential {α β : Type*} [DecidableEq α] [DecidableEq β]
    (E : Finset (α × β)) (k : ℕ) (c : α × β → ℕ) : ℕ :=
  ∑ i ∈ Finset.range k, ((E.filter fun e => c e = i).card) ^ 2

/-- **de Werra's Equitable Edge-Coloring Theorem (1971):**
Every simple bipartite graph `E ⊆ α × β` of maximum degree `≤ k` (`k > 0`) admits a proper
`k`-edge-coloring in which any two color classes differ in size by at most `1`, and therefore
every color class has size at least `E.card / k`. -/
theorem de_werra_equitable_edge_coloring
    {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (E : Finset (α × β)) (k : ℕ) (hk : 0 < k)
    (hrow : ∀ u, (E.filter fun e => e.1 = u).card ≤ k)
    (hcol : ∀ v, (E.filter fun e => e.2 = v).card ≤ k) :
    ∃ c : α × β → ℕ,
      IsProperEdgeColoring E k c ∧
      (∀ a < k, ∀ b < k,
        (E.filter fun e => c e = a).card ≤ (E.filter fun e => c e = b).card + 1) ∧
      (∀ a < k, E.card / k ≤ (E.filter fun e => c e = a).card) := by
  classical
  let P : ℕ → Prop := fun n => ∃ c, IsProperEdgeColoring E k c ∧ colorPotential E k c = n
  have hex : ∃ n, P n := by
    obtain ⟨c₀, hc₀⟩ := konig_edge_coloring E k hrow hcol
    exact ⟨colorPotential E k c₀, c₀, hc₀, rfl⟩
  obtain ⟨c, hc_prop, hc_pot⟩ := Nat.find_spec hex
  have hmin : ∀ c', IsProperEdgeColoring E k c' → colorPotential E k c ≤ colorPotential E k c' := by
    intro c' hc'
    rw [hc_pot]
    exact Nat.find_min' hex ⟨c', hc', rfl⟩
  have heq_diff : ∀ a < k, ∀ b < k,
      (E.filter fun e => c e = a).card ≤ (E.filter fun e => c e = b).card + 1 := by
    intro a ha b hb
    by_contra hgt
    push Not at hgt
    have hab : a ≠ b := by
      intro heq; subst heq; omega
    set M_a := E.filter fun e => c e = a
    set M_b := E.filter fun e => c e = b
    have hMa : IsBipartiteMatching M_a :=
      ⟨fun e₁ h1 e₂ h2 hrow1 =>
        hc_prop.2.1 e₁ (Finset.mem_filter.mp h1).1 e₂ (Finset.mem_filter.mp h2).1 hrow1
          ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm),
       fun e₁ h1 e₂ h2 hcol1 =>
        hc_prop.2.2 e₁ (Finset.mem_filter.mp h1).1 e₂ (Finset.mem_filter.mp h2).1 hcol1
          ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)⟩
    have hMb : IsBipartiteMatching M_b :=
      ⟨fun e₁ h1 e₂ h2 hrow1 =>
        hc_prop.2.1 e₁ (Finset.mem_filter.mp h1).1 e₂ (Finset.mem_filter.mp h2).1 hrow1
          ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm),
       fun e₁ h1 e₂ h2 hcol1 =>
        hc_prop.2.2 e₁ (Finset.mem_filter.mp h1).1 e₂ (Finset.mem_filter.mp h2).1 hcol1
          ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)⟩
    have hdisj : Disjoint M_a M_b := by
      rw [Finset.disjoint_left]
      intro e h1 h2
      exact hab ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
    obtain ⟨A', B', hA'sub, hB'sub, hcard', hisoA, hisoB⟩ :=
      exists_odd_alternating_swap M_a.card M_a M_b rfl hMa hMb hdisj (by omega)
    have hA'_disj_B' : Disjoint A' B' := Disjoint.mono hA'sub hB'sub hdisj
    let c' : α × β → ℕ := fun e => if e ∈ A' then b else if e ∈ B' then a else c e
    -- Color classes of `c'`
    have hclass_a : E.filter (fun e => c' e = a) = (M_a \ A') ∪ B' := by
      ext e
      simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_sdiff, M_a, c']
      by_cases hA : e ∈ A'
      · have hnotB : e ∉ B' := Finset.disjoint_left.mp hA'_disj_B' hA
        simp [hA, hnotB, hab.symm]
      · by_cases hB : e ∈ B'
        · have heE : e ∈ E := (Finset.mem_filter.mp (hB'sub hB)).1
          simp [hA, hB, heE]
        · simp [hA, hB]
    have hclass_b : E.filter (fun e => c' e = b) = (M_b \ B') ∪ A' := by
      ext e
      simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_sdiff, M_b, c']
      by_cases hA : e ∈ A'
      · have heE : e ∈ E := (Finset.mem_filter.mp (hA'sub hA)).1
        simp [hA, heE]
      · by_cases hB : e ∈ B'
        · simp [hA, hB, hab]
        · simp [hA, hB]
    have hclass_other : ∀ i, i ≠ a → i ≠ b →
        E.filter (fun e => c' e = i) = E.filter (fun e => c e = i) := by
      intro i hia hib
      ext e
      simp only [Finset.mem_filter, c']
      by_cases hA : e ∈ A'
      · simp [hA, hib.symm, (Finset.mem_filter.mp (hA'sub hA)).2, hia.symm]
      · by_cases hB : e ∈ B'
        · simp [hA, hB, hia.symm, (Finset.mem_filter.mp (hB'sub hB)).2, hib.symm]
        · simp [hA, hB]
    have hc'_prop : IsProperEdgeColoring E k c' := by
      refine ⟨?_, ?_, ?_⟩
      · intro e he
        dsimp [c']; split_ifs
        · exact hb
        · exact ha
        · exact hc_prop.1 e he
      · intro e₁ he₁ e₂ he₂ h1 heq
        by_cases hca : c' e₁ = a
        · have h1m : e₁ ∈ (M_a \ A') ∪ B' := by rw [← hclass_a]; exact Finset.mem_filter.mpr ⟨he₁, hca⟩
          have h2m : e₂ ∈ (M_a \ A') ∪ B' := by rw [← hclass_a]; exact Finset.mem_filter.mpr ⟨he₂, heq.symm.trans hca⟩
          rcases Finset.mem_union.mp h1m with h1' | h1' <;> rcases Finset.mem_union.mp h2m with h2' | h2'
          · exact hMa.1 e₁ (Finset.mem_sdiff.mp h1').1 e₂ (Finset.mem_sdiff.mp h2').1 h1
          · exact absurd h1.symm (hisoB e₂ h2' e₁ h1').1
          · exact absurd h1 (hisoB e₁ h1' e₂ h2').1
          · exact hMb.1 e₁ (hB'sub h1') e₂ (hB'sub h2') h1
        · by_cases hcb : c' e₁ = b
          · have h1m : e₁ ∈ (M_b \ B') ∪ A' := by rw [← hclass_b]; exact Finset.mem_filter.mpr ⟨he₁, hcb⟩
            have h2m : e₂ ∈ (M_b \ B') ∪ A' := by rw [← hclass_b]; exact Finset.mem_filter.mpr ⟨he₂, heq.symm.trans hcb⟩
            rcases Finset.mem_union.mp h1m with h1' | h1' <;> rcases Finset.mem_union.mp h2m with h2' | h2'
            · exact hMb.1 e₁ (Finset.mem_sdiff.mp h1').1 e₂ (Finset.mem_sdiff.mp h2').1 h1
            · exact absurd h1.symm (hisoA e₂ h2' e₁ h1').1
            · exact absurd h1 (hisoA e₁ h1' e₂ h2').1
            · exact hMa.1 e₁ (hA'sub h1') e₂ (hA'sub h2') h1
          · have h1' : e₁ ∈ E.filter (fun e => c e = c' e₁) := by
              rw [← hclass_other (c' e₁) hca hcb]; exact Finset.mem_filter.mpr ⟨he₁, rfl⟩
            have h2' : e₂ ∈ E.filter (fun e => c e = c' e₁) := by
              rw [← hclass_other (c' e₁) hca hcb]; exact Finset.mem_filter.mpr ⟨he₂, heq.symm⟩
            exact hc_prop.2.1 e₁ he₁ e₂ he₂ h1
              ((Finset.mem_filter.mp h1').2.trans (Finset.mem_filter.mp h2').2.symm)
      · intro e₁ he₁ e₂ he₂ h2 heq
        by_cases hca : c' e₁ = a
        · have h1m : e₁ ∈ (M_a \ A') ∪ B' := by rw [← hclass_a]; exact Finset.mem_filter.mpr ⟨he₁, hca⟩
          have h2m : e₂ ∈ (M_a \ A') ∪ B' := by rw [← hclass_a]; exact Finset.mem_filter.mpr ⟨he₂, heq.symm.trans hca⟩
          rcases Finset.mem_union.mp h1m with h1' | h1' <;> rcases Finset.mem_union.mp h2m with h2' | h2'
          · exact hMa.2 e₁ (Finset.mem_sdiff.mp h1').1 e₂ (Finset.mem_sdiff.mp h2').1 h2
          · exact absurd h2.symm (hisoB e₂ h2' e₁ h1').2
          · exact absurd h2 (hisoB e₁ h1' e₂ h2').2
          · exact hMb.2 e₁ (hB'sub h1') e₂ (hB'sub h2') h2
        · by_cases hcb : c' e₁ = b
          · have h1m : e₁ ∈ (M_b \ B') ∪ A' := by rw [← hclass_b]; exact Finset.mem_filter.mpr ⟨he₁, hcb⟩
            have h2m : e₂ ∈ (M_b \ B') ∪ A' := by rw [← hclass_b]; exact Finset.mem_filter.mpr ⟨he₂, heq.symm.trans hcb⟩
            rcases Finset.mem_union.mp h1m with h1' | h1' <;> rcases Finset.mem_union.mp h2m with h2' | h2'
            · exact hMb.2 e₁ (Finset.mem_sdiff.mp h1').1 e₂ (Finset.mem_sdiff.mp h2').1 h2
            · exact absurd h2.symm (hisoA e₂ h2' e₁ h1').2
            · exact absurd h2 (hisoA e₁ h1' e₂ h2').2
            · exact hMa.2 e₁ (hA'sub h1') e₂ (hA'sub h2') h2
          · have h1' : e₁ ∈ E.filter (fun e => c e = c' e₁) := by
              rw [← hclass_other (c' e₁) hca hcb]; exact Finset.mem_filter.mpr ⟨he₁, rfl⟩
            have h2' : e₂ ∈ E.filter (fun e => c e = c' e₁) := by
              rw [← hclass_other (c' e₁) hca hcb]; exact Finset.mem_filter.mpr ⟨he₂, heq.symm⟩
            exact hc_prop.2.2 e₁ he₁ e₂ he₂ h2
              ((Finset.mem_filter.mp h1').2.trans (Finset.mem_filter.mp h2').2.symm)
    -- Strict decrease in quadratic potential
    have hcard_a' : (E.filter fun e => c' e = a).card = M_a.card - 1 := by
      rw [hclass_a, Finset.card_union_of_disjoint (Disjoint.mono Finset.sdiff_subset hB'sub hdisj),
        Finset.card_sdiff_of_subset hA'sub]
      have hle := Finset.card_le_card hA'sub
      omega
    have hcard_b' : (E.filter fun e => c' e = b).card = M_b.card + 1 := by
      rw [hclass_b, Finset.card_union_of_disjoint (Disjoint.mono Finset.sdiff_subset hA'sub hdisj.symm),
        Finset.card_sdiff_of_subset hB'sub]
      have hle := Finset.card_le_card hB'sub
      omega
    have hpot_lt : colorPotential E k c' < colorPotential E k c := by
      unfold colorPotential
      have ha_mem : a ∈ Finset.range k := Finset.mem_range.mpr ha
      have hb_mem : b ∈ (Finset.range k).erase a := Finset.mem_erase.mpr ⟨hab.symm, Finset.mem_range.mpr hb⟩
      rw [← Finset.add_sum_erase _ _ ha_mem, ← Finset.add_sum_erase _ _ hb_mem]
      rw [← Finset.add_sum_erase (Finset.range k) (fun i => ((E.filter fun e => c e = i).card) ^ 2) ha_mem]
      rw [← Finset.add_sum_erase ((Finset.range k).erase a) (fun i => ((E.filter fun e => c e = i).card) ^ 2) hb_mem]
      have hrest : ∑ i ∈ ((Finset.range k).erase a).erase b, ((E.filter fun e => c' e = i).card) ^ 2 =
          ∑ i ∈ ((Finset.range k).erase a).erase b, ((E.filter fun e => c e = i).card) ^ 2 := by
        refine Finset.sum_congr rfl fun i hi => ?_
        rw [Finset.mem_erase, Finset.mem_erase] at hi
        rw [hclass_other i hi.2.1 hi.1]
      rw [hrest, hcard_a', hcard_b']
      change (M_a.card - 1) ^ 2 + ((M_b.card + 1) ^ 2 + _) < M_a.card ^ 2 + (M_b.card ^ 2 + _)
      have hdrop : (M_a.card - 1) ^ 2 + (M_b.card + 1) ^ 2 < M_a.card ^ 2 + M_b.card ^ 2 := by
        zify [show 1 ≤ M_a.card by omega]
        nlinarith
      omega
    have := hmin c' hc'_prop
    omega
  refine ⟨c, hc_prop, heq_diff, ?_⟩
  -- Deduce `E.card / k ≤ |C_a|` for all `a < k`
  intro a ha
  have hsum_all : ∑ i ∈ Finset.range k, (E.filter fun e => c e = i).card = E.card := by
    rw [← Finset.card_biUnion]
    · congr 1; ext e
      simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter]
      exact ⟨fun ⟨_, _, he, _⟩ => he, fun he => ⟨c e, hc_prop.1 e he, he, rfl⟩⟩
    · intro i₁ _ i₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro e h1 h2
      exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
  have hlt_bound : E.card < k * ((E.filter fun e => c e = a).card + 1) := by
    set ca := (E.filter fun e => c e = a).card
    have hsplit : ca + ∑ i ∈ (Finset.range k).erase a, (E.filter fun e => c e = i).card = E.card := by
      have h := Finset.add_sum_erase (Finset.range k)
        (fun i => (E.filter fun e => c e = i).card) (Finset.mem_range.mpr ha)
      rw [hsum_all] at h
      exact h
    have hrest : ∑ i ∈ (Finset.range k).erase a, (E.filter fun e => c e = i).card ≤
        (k - 1) * (ca + 1) := by
      calc ∑ i ∈ (Finset.range k).erase a, (E.filter fun e => c e = i).card
          ≤ ∑ _i ∈ (Finset.range k).erase a, (ca + 1) := by
            refine Finset.sum_le_sum fun i hi => ?_
            exact heq_diff i (Finset.mem_range.mp (Finset.mem_erase.mp hi).2) a ha
        _ = ((Finset.range k).erase a).card * (ca + 1) := by simp
        _ = (k - 1) * (ca + 1) := by
            rw [Finset.card_erase_of_mem (Finset.mem_range.mpr ha), Finset.card_range]
    have hmul : k * (ca + 1) = (ca + 1) + (k - 1) * (ca + 1) := by
      cases k with
      | zero => omega
      | succ k' => simp [Nat.add_mul, Nat.add_comm]
    omega
  have hdiv : k * (E.card / k) ≤ E.card := Nat.mul_div_le E.card k
  have hlt2 : k * (E.card / k) < k * ((E.filter fun e => c e = a).card + 1) := lt_of_le_of_lt hdiv hlt_bound
  have hlt3 : E.card / k < (E.filter fun e => c e = a).card + 1 := Nat.lt_of_mul_lt_mul_left hlt2
  omega

/-- Corollary of de Werra's Theorem: if `E.card = k * d` (`k > 0`) and max degree `≤ k`, then
`E` decomposes into `k` pairwise edge-disjoint matchings of exact size `d`. -/
theorem de_werra_exact_matchings
    {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (E : Finset (α × β)) (k d : ℕ) (hk : 0 < k)
    (hcard : E.card = k * d)
    (hrow : ∀ u, (E.filter fun e => e.1 = u).card ≤ k)
    (hcol : ∀ v, (E.filter fun e => e.2 = v).card ≤ k) :
    ∃ c : α × β → ℕ,
      IsProperEdgeColoring E k c ∧
      (∀ a < k, (E.filter fun e => c e = a).card = d) := by
  obtain ⟨c, hc_prop, _, hge⟩ := de_werra_equitable_edge_coloring E k hk hrow hcol
  have hge_d : ∀ a < k, d ≤ (E.filter fun e => c e = a).card := by
    intro a ha
    have h1 := hge a ha
    rwa [hcard, Nat.mul_div_cancel_left d hk] at h1
  have hsum_all : ∑ i ∈ Finset.range k, (E.filter fun e => c e = i).card = ∑ _i ∈ Finset.range k, d := by
    have h1 : ∑ i ∈ Finset.range k, (E.filter fun e => c e = i).card = E.card := by
      rw [← Finset.card_biUnion]
      · congr 1; ext e
        simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter]
        exact ⟨fun ⟨_, _, he, _⟩ => he, fun he => ⟨c e, hc_prop.1 e he, he, rfl⟩⟩
      · intro i₁ _ i₂ _ hne
        dsimp only [Function.onFun]
        rw [Finset.disjoint_left]
        intro e h1 h2
        exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
    rw [h1, hcard, Finset.sum_const, Finset.card_range, smul_eq_mul]
  refine ⟨c, hc_prop, fun a ha => ?_⟩
  by_contra hne
  have hgt : d < (E.filter fun e => c e = a).card := lt_of_le_of_ne (hge_d a ha) (Ne.symm hne)
  have hstrict : ∑ _i ∈ Finset.range k, d < ∑ i ∈ Finset.range k, (E.filter fun e => c e = i).card :=
    Finset.sum_lt_sum (fun i hi => hge_d i (Finset.mem_range.mp hi)) ⟨a, Finset.mem_range.mpr ha, hgt⟩
  omega

end DeWerra

-- ============================================================================
-- SECTION 5: GALVIN'S LIST-EDGE-COLORING THEOREM (1995)
-- ============================================================================

section Galvin

/-- Canonical Galvin line-graph orientation induced by a proper edge-coloring `κ`:
left vertices prefer higher `κ`, right vertices prefer lower `κ`. -/
def GalvinDom {α β : Type*} (κ : α × β → ℕ) (e₁ e₂ : α × β) : Prop :=
  (e₁.1 = e₂.1 ∧ κ e₁ < κ e₂) ∨ (e₁.2 = e₂.2 ∧ κ e₂ < κ e₁)

instance {α β : Type*} [DecidableEq α] [DecidableEq β] (κ : α × β → ℕ) (e₁ e₂ : α × β) :
    Decidable (GalvinDom κ e₁ e₂) := by
  unfold GalvinDom; infer_instance

/-- **Galvin's Kernel Lemma (1995, Lemma 2.1):**
For any finite bipartite edge set `H` and row/column-injective ranking `κ`, the oriented line
graph `(H, GalvinDom κ)` has a kernel `K ⊆ H` (a matching dominating every edge in `H \ K`). -/
theorem exists_kernel_of_bipartite_prefs {α β : Type*} [DecidableEq α] [DecidableEq β]
    (κ : α × β → ℕ) :
    ∀ n : ℕ, ∀ H : Finset (α × β), H.card = n →
      (∀ e₁ ∈ H, ∀ e₂ ∈ H, e₁.1 = e₂.1 → κ e₁ = κ e₂ → e₁ = e₂) →
      (∀ e₁ ∈ H, ∀ e₂ ∈ H, e₁.2 = e₂.2 → κ e₁ = κ e₂ → e₁ = e₂) →
      ∃ K : Finset (α × β),
        K ⊆ H ∧
        IsBipartiteMatching K ∧
        (∀ e ∈ H \ K, ∃ e' ∈ K, GalvinDom κ e e') := by
  classical
  intro n
  induction n with
  | zero =>
    intro H hcard _ _
    have hH : H = ∅ := Finset.card_eq_zero.mp hcard
    subst hH
    exact ⟨∅, Finset.Subset.refl _, ⟨fun _ h => absurd h (Finset.notMem_empty _),
      fun _ h => absurd h (Finset.notMem_empty _)⟩, fun _ h => absurd h (Finset.notMem_empty _)⟩
  | succ n ih =>
    intro H hcard hrow hcol
    -- For each active left vertex `u ∈ H.image Prod.fst`, choose its max-`κ` edge `best u ∈ H`
    have hbest_ex : ∀ u : α, u ∈ H.image Prod.fst →
        ∃ e ∈ H, e.1 = u ∧ ∀ e' ∈ H, e'.1 = u → κ e' ≤ κ e := by
      intro u hu
      have hne : (H.filter fun e => e.1 = u).Nonempty := by
        rcases Finset.mem_image.mp hu with ⟨e, he, rfl⟩
        exact ⟨e, Finset.mem_filter.mpr ⟨he, rfl⟩⟩
      obtain ⟨e, he, hmax⟩ := Finset.exists_max_image (H.filter fun e => e.1 = u) κ hne
      rcases Finset.mem_filter.mp he with ⟨heH, he1⟩
      exact ⟨e, heH, he1, fun e' he'H he'1 => hmax e' (Finset.mem_filter.mpr ⟨he'H, he'1⟩)⟩
    let best : (u : α) → u ∈ H.image Prod.fst → α × β := fun u hu => Classical.choose (hbest_ex u hu)
    have hbest_mem : ∀ u hu, best u hu ∈ H := fun u hu => (Classical.choose_spec (hbest_ex u hu)).1
    have hbest_fst : ∀ u hu, (best u hu).1 = u := fun u hu => (Classical.choose_spec (hbest_ex u hu)).2.1
    have hbest_max : ∀ u hu, ∀ e' ∈ H, e'.1 = u → κ e' ≤ κ (best u hu) :=
      fun u hu => (Classical.choose_spec (hbest_ex u hu)).2.2
    let S : Finset (α × β) := (H.image Prod.fst).attach.image fun x => best x.1 x.2
    have hS_sub : S ⊆ H := by
      intro e he
      rcases Finset.mem_image.mp he with ⟨⟨u, hu⟩, _, rfl⟩
      exact hbest_mem u hu
    have hS_row : ∀ e₁ ∈ S, ∀ e₂ ∈ S, e₁.1 = e₂.1 → e₁ = e₂ := by
      intro e₁ h1 e₂ h2 hfst
      rcases Finset.mem_image.mp h1 with ⟨⟨u₁, hu₁⟩, _, rfl⟩
      rcases Finset.mem_image.mp h2 with ⟨⟨u₂, hu₂⟩, _, rfl⟩
      rw [hbest_fst u₁ hu₁, hbest_fst u₂ hu₂] at hfst
      subst hfst; rfl
    by_cases hS_col : ∀ e₁ ∈ S, ∀ e₂ ∈ S, e₁.2 = e₂.2 → e₁ = e₂
    · -- Case 1: `S` is a matching, hence already a kernel!
      refine ⟨S, hS_sub, ⟨hS_row, hS_col⟩, ?_⟩
      intro e he
      rcases Finset.mem_sdiff.mp he with ⟨heH, heNotS⟩
      have hu : e.1 ∈ H.image Prod.fst := Finset.mem_image.mpr ⟨e, heH, rfl⟩
      let e' := best e.1 hu
      have he'S : e' ∈ S := Finset.mem_image.mpr ⟨⟨e.1, hu⟩, Finset.mem_attach _ _, rfl⟩
      have hne : e ≠ e' := fun h => heNotS (h ▸ he'S)
      have hfst : e.1 = e'.1 := (hbest_fst e.1 hu).symm
      have hle : κ e ≤ κ e' := hbest_max e.1 hu e heH rfl
      have hkne : κ e ≠ κ e' := fun h => hne (hrow e heH e' (hS_sub he'S) hfst h)
      exact ⟨e', he'S, Or.inl ⟨hfst, lt_of_le_of_ne hle hkne⟩⟩
    · -- Case 2: Two distinct edges `e₁, e₂ ∈ S` share a right endpoint; drop the worse one!
      push Not at hS_col
      rcases hS_col with ⟨a₁, ha₁, a₂, ha₂, hcol_eq, hne_a⟩
      have hkne : κ a₁ ≠ κ a₂ := fun h => hne_a (hcol a₁ (hS_sub ha₁) a₂ (hS_sub ha₂) hcol_eq h)
      -- Orient so `κ e₁ < κ e₂`
      have hex_ord : ∃ e₁ ∈ S, ∃ e₂ ∈ S, e₁.2 = e₂.2 ∧ e₁ ≠ e₂ ∧ κ e₁ < κ e₂ := by
        rcases lt_or_gt_of_ne hkne with hlt | hgt
        · exact ⟨a₁, ha₁, a₂, ha₂, hcol_eq, hne_a, hlt⟩
        · exact ⟨a₂, ha₂, a₁, ha₁, hcol_eq.symm, hne_a.symm, hgt⟩
      rcases hex_ord with ⟨e₁, he₁S, e₂, he₂S, hcol12, hne12, hklt⟩
      have he₁_max : ∀ e' ∈ H, e'.1 = e₁.1 → κ e' ≤ κ e₁ := by
        rcases Finset.mem_image.mp he₁S with ⟨⟨u₁, hu₁⟩, _, rfl⟩
        rw [hbest_fst u₁ hu₁]
        exact hbest_max u₁ hu₁
      let H' := H.erase e₂
      have hH'_card : H'.card = n := by
        rw [Finset.card_erase_of_mem (hS_sub he₂S)]; omega
      obtain ⟨K, hKsub, hKmatch, hKdom⟩ := ih H' hH'_card
        (fun x hx y hy => hrow x (Finset.mem_of_mem_erase hx) y (Finset.mem_of_mem_erase hy))
        (fun x hx y hy => hcol x (Finset.mem_of_mem_erase hx) y (Finset.mem_of_mem_erase hy))
      refine ⟨K, hKsub.trans (Finset.erase_subset _ _), hKmatch, ?_⟩
      intro e he
      rcases Finset.mem_sdiff.mp he with ⟨heH, heNotK⟩
      by_cases hee₂ : e = e₂
      · subst hee₂
        by_cases he₁K : e₁ ∈ K
        · exact ⟨e₁, he₁K, Or.inr ⟨hcol12.symm, hklt⟩⟩
        · have he₁H' : e₁ ∈ H' \ K :=
            Finset.mem_sdiff.mpr ⟨Finset.mem_erase.mpr ⟨hne12, hS_sub he₁S⟩, he₁K⟩
          obtain ⟨e', he'K, hdom'⟩ := hKdom e₁ he₁H'
          rcases hdom' with ⟨hfst, hkgt⟩ | ⟨hsnd, hklt'⟩
          · have hle := he₁_max e' (Finset.mem_of_mem_erase (hKsub he'K)) hfst.symm
            omega
          · exact ⟨e', he'K, Or.inr ⟨hcol12.symm.trans hsnd, lt_trans hklt' hklt⟩⟩
      · exact hKdom e (Finset.mem_sdiff.mpr ⟨Finset.mem_erase.mpr ⟨hee₂, heH⟩, heNotK⟩)

/-- **Bondy–Boppana–Siegel Kernel List-Coloring Induction:**
If every edge `e ∈ E` has list size strictly exceeding its out-degree under `GalvinDom κ`,
then `E` admits a proper list-edge-coloring from `L`. -/
theorem list_edge_coloring_of_dom_outdeg {α β : Type*} [DecidableEq α] [DecidableEq β]
    (κ : α × β → ℕ) :
    ∀ n : ℕ, ∀ (E : Finset (α × β)) (L : α × β → Finset ℕ),
      E.card = n →
      (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.1 = e₂.1 → κ e₁ = κ e₂ → e₁ = e₂) →
      (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.2 = e₂.2 → κ e₁ = κ e₂ → e₁ = e₂) →
      (∀ e ∈ E, (E.filter fun e' => GalvinDom κ e e').card < (L e).card) →
      ∃ c : α × β → ℕ,
        (∀ e ∈ E, c e ∈ L e) ∧
        (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.1 = e₂.1 → c e₁ = c e₂ → e₁ = e₂) ∧
        (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.2 = e₂.2 → c e₁ = c e₂ → e₁ = e₂) := by
  classical
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    intro E L hcard hrow hcol hout
    by_cases hE : E = ∅
    · subst hE
      exact ⟨fun _ => 0, fun _ h => absurd h (Finset.notMem_empty _),
        fun _ h => absurd h (Finset.notMem_empty _), fun _ h => absurd h (Finset.notMem_empty _)⟩
    · obtain ⟨e₀, he₀⟩ := Finset.nonempty_iff_ne_empty.mpr hE
      have hL₀_pos : 0 < (L e₀).card := Nat.lt_of_le_of_lt (Nat.zero_le _) (hout e₀ he₀)
      obtain ⟨col, hcol_mem⟩ := Finset.card_pos.mp hL₀_pos
      let H := E.filter fun e => col ∈ L e
      have he₀H : e₀ ∈ H := Finset.mem_filter.mpr ⟨he₀, hcol_mem⟩
      obtain ⟨K, hKsub, hKmatch, hKdom⟩ := exists_kernel_of_bipartite_prefs κ H.card H rfl
        (fun x hx y hy => hrow x (Finset.mem_filter.mp hx).1 y (Finset.mem_filter.mp hy).1)
        (fun x hx y hy => hcol x (Finset.mem_filter.mp hx).1 y (Finset.mem_filter.mp hy).1)
      have hK_nonempty : K.Nonempty := by
        by_contra hKemp
        rw [Finset.not_nonempty_iff_eq_empty] at hKemp
        subst hKemp
        obtain ⟨e', he'K, _⟩ := hKdom e₀ (Finset.mem_sdiff.mpr ⟨he₀H, Finset.notMem_empty _⟩)
        exact Finset.notMem_empty _ he'K
      have hK_sub_E : K ⊆ E := hKsub.trans (Finset.filter_subset _ E)
      let E' := E \ K
      let L' : α × β → Finset ℕ := fun e => (L e).erase col
      have hE'_lt : E'.card < n := by
        rw [Finset.card_sdiff_of_subset hK_sub_E]
        have hpos : 0 < K.card := Finset.card_pos.mpr hK_nonempty
        have hle : K.card ≤ E.card := Finset.card_le_card hK_sub_E
        omega
      have hout' : ∀ e ∈ E', (E'.filter fun e' => GalvinDom κ e e').card < (L' e).card := by
        intro e he
        rcases Finset.mem_sdiff.mp he with ⟨heE, heNotK⟩
        by_cases hmem : col ∈ L e
        · have heH : e ∈ H \ K := Finset.mem_sdiff.mpr ⟨Finset.mem_filter.mpr ⟨heE, hmem⟩, heNotK⟩
          obtain ⟨e', he'K, hdom⟩ := hKdom e heH
          have hssub : E'.filter (fun x => GalvinDom κ e x) ⊂ E.filter (fun x => GalvinDom κ e x) := by
            rw [Finset.ssubset_iff_of_subset (Finset.filter_subset_filter _ Finset.sdiff_subset)]
            refine ⟨e', Finset.mem_filter.mpr ⟨hK_sub_E he'K, hdom⟩, ?_⟩
            intro h
            exact (Finset.mem_sdiff.mp (Finset.mem_filter.mp h).1).2 he'K
          have hlt1 := Finset.card_lt_card hssub
          have hlt2 := hout e heE
          have hcardL' : (L' e).card + 1 = (L e).card := by
            have h1 : (L' e).card = (L e).card - 1 := Finset.card_erase_of_mem hmem
            have hpos := Finset.card_pos.mpr ⟨col, hmem⟩
            omega
          omega
        · have hL'eq : L' e = L e := Finset.erase_eq_of_notMem hmem
          rw [hL'eq]
          exact lt_of_le_of_lt
            (Finset.card_le_card (Finset.filter_subset_filter _ Finset.sdiff_subset))
            (hout e heE)
      obtain ⟨c', hc'_mem, hc'_row, hc'_col⟩ := ih E'.card hE'_lt E' L' rfl
        (fun x hx y hy => hrow x (Finset.mem_sdiff.mp hx).1 y (Finset.mem_sdiff.mp hy).1)
        (fun x hx y hy => hcol x (Finset.mem_sdiff.mp hx).1 y (Finset.mem_sdiff.mp hy).1)
        hout'
      let c : α × β → ℕ := fun e => if e ∈ K then col else c' e
      have hc'_ne_col : ∀ e ∈ E', c' e ≠ col := fun e he =>
        (Finset.mem_erase.mp (hc'_mem e he)).1
      refine ⟨c, ?_, ?_, ?_⟩
      · intro e he
        dsimp [c]; split_ifs with hK
        · exact (Finset.mem_filter.mp (hKsub hK)).2
        · exact Finset.mem_of_mem_erase (hc'_mem e (Finset.mem_sdiff.mpr ⟨he, hK⟩))
      · intro e₁ he₁ e₂ he₂ h1 heq
        dsimp [c] at heq
        by_cases hK1 : e₁ ∈ K <;> by_cases hK2 : e₂ ∈ K <;> simp only [hK1, hK2, ↓reduceIte] at heq
        · exact hKmatch.1 e₁ hK1 e₂ hK2 h1
        · exact absurd heq.symm (hc'_ne_col e₂ (Finset.mem_sdiff.mpr ⟨he₂, hK2⟩))
        · exact absurd heq (hc'_ne_col e₁ (Finset.mem_sdiff.mpr ⟨he₁, hK1⟩))
        · exact hc'_row e₁ (Finset.mem_sdiff.mpr ⟨he₁, hK1⟩) e₂ (Finset.mem_sdiff.mpr ⟨he₂, hK2⟩) h1 heq
      · intro e₁ he₁ e₂ he₂ h2 heq
        dsimp [c] at heq
        by_cases hK1 : e₁ ∈ K <;> by_cases hK2 : e₂ ∈ K <;> simp only [hK1, hK2, ↓reduceIte] at heq
        · exact hKmatch.2 e₁ hK1 e₂ hK2 h2
        · exact absurd heq.symm (hc'_ne_col e₂ (Finset.mem_sdiff.mpr ⟨he₂, hK2⟩))
        · exact absurd heq (hc'_ne_col e₁ (Finset.mem_sdiff.mpr ⟨he₁, hK1⟩))
        · exact hc'_col e₁ (Finset.mem_sdiff.mpr ⟨he₁, hK1⟩) e₂ (Finset.mem_sdiff.mpr ⟨he₂, hK2⟩) h2 heq

/-- **Galvin's List-Edge-Coloring Theorem for Bipartite Graphs (1995):**
Every simple bipartite graph `E ⊆ α × β` of maximum degree `≤ p` with edge color lists `L e`
of size `≥ p` admits a proper edge-coloring `c` with `c e ∈ L e` for every `e ∈ E`. -/
theorem galvin_list_edge_coloring
    {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (E : Finset (α × β)) (p : ℕ) (L : α × β → Finset ℕ)
    (hrow : ∀ u, (E.filter fun e => e.1 = u).card ≤ p)
    (hcol : ∀ v, (E.filter fun e => e.2 = v).card ≤ p)
    (hL : ∀ e ∈ E, p ≤ (L e).card) :
    ∃ c : α × β → ℕ,
      (∀ e ∈ E, c e ∈ L e) ∧
      (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.1 = e₂.1 → c e₁ = c e₂ → e₁ = e₂) ∧
      (∀ e₁ ∈ E, ∀ e₂ ∈ E, e₁.2 = e₂.2 → c e₁ = c e₂ → e₁ = e₂) := by
  classical
  obtain ⟨κ, hκ_lt, hκ_row, hκ_col⟩ := konig_edge_coloring E p hrow hcol
  apply list_edge_coloring_of_dom_outdeg κ E.card E L rfl hκ_row hκ_col
  intro e he
  have hκe_lt : κ e < p := hκ_lt e he
  let S₁ := E.filter fun e' => e'.1 = e.1 ∧ κ e < κ e'
  let S₂ := E.filter fun e' => e'.2 = e.2 ∧ κ e' < κ e
  have hsub : E.filter (fun e' => GalvinDom κ e e') ⊆ S₁ ∪ S₂ := by
    intro e' he'
    rcases Finset.mem_filter.mp he' with ⟨he'E, (⟨h1, hlt⟩ | ⟨h2, hlt⟩)⟩
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨he'E, h1.symm, hlt⟩)
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨he'E, h2.symm, hlt⟩)
  have hS₁_le : S₁.card ≤ p - 1 - κ e := by
    have hinj : Set.InjOn κ S₁ := by
      intro x hx y hy hxy
      rcases Finset.mem_filter.mp hx with ⟨hxE, hx1, _⟩
      rcases Finset.mem_filter.mp hy with ⟨hyE, hy1, _⟩
      exact hκ_row x hxE y hyE (hx1.trans hy1.symm) hxy
    rw [← Finset.card_image_of_injOn hinj]
    have himg : S₁.image κ ⊆ (Finset.range p).filter (fun c => κ e < c) := by
      intro c hc
      rcases Finset.mem_image.mp hc with ⟨x, hx, rfl⟩
      rcases Finset.mem_filter.mp hx with ⟨hxE, _, hgt⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (hκ_lt x hxE), hgt⟩
    have hcard_rhs : ((Finset.range p).filter (fun c => κ e < c)).card = p - 1 - κ e := by
      have hbij : ((Finset.range p).filter (fun c => κ e < c)).card = (Finset.range (p - 1 - κ e)).card := by
        refine Finset.card_bij (fun c _ => c - (κ e + 1)) ?_ ?_ ?_
        · intro c hc
          rcases Finset.mem_filter.mp hc with ⟨hcr, hgt⟩
          rw [Finset.mem_range] at hcr ⊢
          omega
        · intro c₁ h1 c₂ h2 heq
          have hgt1 := (Finset.mem_filter.mp h1).2
          have hgt2 := (Finset.mem_filter.mp h2).2
          omega
        · intro x hx
          rw [Finset.mem_range] at hx
          refine ⟨x + (κ e + 1), Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), by omega⟩, by omega⟩
      rw [hbij, Finset.card_range]
    exact le_trans (Finset.card_le_card himg) hcard_rhs.le
  have hS₂_le : S₂.card ≤ κ e := by
    have hinj : Set.InjOn κ S₂ := by
      intro x hx y hy hxy
      rcases Finset.mem_filter.mp hx with ⟨hxE, hx2, _⟩
      rcases Finset.mem_filter.mp hy with ⟨hyE, hy2, _⟩
      exact hκ_col x hxE y hyE (hx2.trans hy2.symm) hxy
    rw [← Finset.card_image_of_injOn hinj]
    have himg : S₂.image κ ⊆ Finset.range (κ e) := by
      intro c hc
      rcases Finset.mem_image.mp hc with ⟨x, hx, rfl⟩
      exact Finset.mem_range.mpr (Finset.mem_filter.mp hx).2.2
    exact le_trans (Finset.card_le_card himg) (Finset.card_range (κ e)).le
  have htot : (E.filter fun e' => GalvinDom κ e e').card ≤ S₁.card + S₂.card :=
    le_trans (Finset.card_le_card hsub) (Finset.card_union_le S₁ S₂)
  have hLe := hL e he
  omega

end Galvin

end HalfBoundedWPC

/-
# The half-bounded case of Latin tableau colorability

For a diagram dominating its transpose with longest row at most twice the shortest
nonempty row, `half_bounded_isLatin` constructs a Latin filling. This gives
`half_bounded_CDSColorable`. If the transpose satisfies the conditions, use
`half_bounded_transpose_CDSColorable`. The proof works for any number of distinct
positive row lengths. The parent reduction needs only the case of at least four.

The cell and graph definitions below are adapted from
FormalConjecturesForMathlib/Combinatorics/YoungDiagram.lean and
FormalConjecturesForMathlib/Combinatorics/SimpleGraph/Coloring/Vertex.lean
at revision 9097e2f90e66d2f6244209cb1c07f7120d17ec53.
Copyright 2025, 2026 The Formal Conjectures Authors.
Licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
The namespace and notation are adapted. The final equivalence converts the local
`Finset.range` sum to the upstream sum using `Nat.Iio_eq_range`.
-/

open Finset BigOperators

namespace HalfBoundedWPC

-- ============================================================================
-- SECTION 1: ADAPTED `FormalConjecturesForMathlib` DEFINITIONS & BASIC LEMMAS
-- ============================================================================

section VerbatimDefinitions

abbrev YoungDiagram.Cell (μ : YoungDiagram) : Type := μ.cells

instance (μ : YoungDiagram) : Fintype (YoungDiagram.Cell μ) :=
  inferInstanceAs (Fintype μ.cells)

instance (μ : YoungDiagram) : DecidableEq (YoungDiagram.Cell μ) :=
  inferInstanceAs (DecidableEq μ.cells)

/-- The simple graph of a Young diagram: two distinct cells are adjacent iff they
lie in the same row or in the same column. Adapted from `FormalConjecturesForMathlib`. -/
def YoungDiagram.toSimpleGraph (μ : YoungDiagram) : SimpleGraph (YoungDiagram.Cell μ) :=
  .fromRel fun a b => a.val.fst = b.val.fst ∨ a.val.snd = b.val.snd

/-- The maximum size of the union of `k` independent sets.
Adapted from `FormalConjecturesForMathlib`. -/
noncomputable def SimpleGraph.indepNumK {V : Type*} (G : SimpleGraph V) (k : ℕ) : ℕ :=
  sSup {n | ∃ f : Fin k → Set V, (∀ i, G.IsIndepSet (f i)) ∧ (⋃ i, f i).ncard = n}

/-- A finite graph is CDS-colorable if it has a proper coloring by `ℕ` whose first `k`
color classes achieve `indepNumK G k` for every `k : ℕ`.
Adapted from `FormalConjecturesForMathlib`. -/
def SimpleGraph.CDSColorable {α : Type*} [Fintype α] (G : SimpleGraph α) : Prop :=
  ∃ (C : G.Coloring Nat), ∀ k : Nat,
    ∑ i ∈ Finset.range k, (C.colorClass i).ncard = SimpleGraph.indepNumK G k

end VerbatimDefinitions

private lemma rowLen_le_of_le (μ : YoungDiagram) {i₁ i₂ : ℕ} (h : i₁ ≤ i₂) :
    μ.rowLen i₂ ≤ μ.rowLen i₁ :=
  μ.rowLen_anti i₁ i₂ h

private lemma colLen_le_of_le (μ : YoungDiagram) {j₁ j₂ : ℕ} (h : j₁ ≤ j₂) :
    μ.colLen j₂ ≤ μ.colLen j₁ :=
  μ.colLen_anti j₁ j₂ h

private lemma rowLen_ofRowLens_eq_getD {w : List ℕ} (hw : w.SortedGE) (i : ℕ) :
    (YoungDiagram.ofRowLens w hw).rowLen i = w.getD i 0 := by
  by_cases hi : i < w.length
  · rw [YoungDiagram.rowLen_ofRowLens ⟨i, hi⟩]
    simp [List.getD_eq_getElem?_getD, hi]
  · have h0 : (YoungDiagram.ofRowLens w hw).rowLen i = 0 := by
      by_contra hne
      have hmem : (i, 0) ∈ YoungDiagram.ofRowLens w hw :=
        YoungDiagram.mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hne)
      exact hi (YoungDiagram.mem_ofRowLens.mp hmem).1
    rw [h0]
    simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hi)]

/-- Partition dominance `μ ▷eq ν`: prefix sums of row lengths of `μ` dominate those of `ν`. -/
def Dominates (μ ν : YoungDiagram) : Prop :=
  ∀ a : ℕ, ∑ i ∈ Finset.range a, ν.rowLen i ≤ ∑ i ∈ Finset.range a, μ.rowLen i

/-- Canonical Chow–Fan–Goemans–Vondrák definition: `μ` is **wide** if every row-subpartition
(sublist of `μ.rowLens`) dominates its conjugate. -/
def IsWide (μ : YoungDiagram) : Prop :=
  ∀ (w : List ℕ) (hw : w.Sublist μ.rowLens),
    have hsort : w.SortedGE :=
      List.sortedGE_iff_pairwise.mpr ((List.sortedGE_iff_pairwise.mp μ.rowLens_sorted).sublist hw)
    Dominates (YoungDiagram.ofRowLens w hsort) (YoungDiagram.ofRowLens w hsort).transpose

/-- `μ` is **suffix-wide** if for every threshold `M : ℕ`, the suffix of rows of length `≤ M`
dominates its conjugate. -/
def IsSuffixWide (μ : YoungDiagram) : Prop :=
  ∀ M : ℕ,
    have hsort : (μ.rowLens.filter (· ≤ M)).SortedGE :=
      List.sortedGE_iff_pairwise.mpr
        ((List.sortedGE_iff_pairwise.mp μ.rowLens_sorted).sublist List.filter_sublist)
    Dominates (YoungDiagram.ofRowLens _ hsort) (YoungDiagram.ofRowLens _ hsort).transpose

theorem IsWide.isSuffixWide {μ : YoungDiagram} (h : IsWide μ) : IsSuffixWide μ :=
  fun M => h (μ.rowLens.filter (· ≤ M)) List.filter_sublist

theorem IsSuffixWide.dominates_transpose {μ : YoungDiagram} (h : IsSuffixWide μ) :
    Dominates μ μ.transpose := by
  have hfilt : μ.rowLens.filter (· ≤ μ.rowLen 0) = μ.rowLens := by
    rw [List.filter_eq_self]
    intro x hx
    rw [decide_eq_true_eq]
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    rw [μ.get_rowLens (h := hi)]
    exact rowLen_le_of_le μ (Nat.zero_le i)
  have hdom := h (μ.rowLen 0)
  have heq : YoungDiagram.ofRowLens (μ.rowLens.filter (· ≤ μ.rowLen 0))
      (List.sortedGE_iff_pairwise.mpr
        ((List.sortedGE_iff_pairwise.mp μ.rowLens_sorted).sublist List.filter_sublist)) = μ := by
    have h1 : YoungDiagram.ofRowLens (μ.rowLens.filter (· ≤ μ.rowLen 0))
        (List.sortedGE_iff_pairwise.mpr
          ((List.sortedGE_iff_pairwise.mp μ.rowLens_sorted).sublist List.filter_sublist)) =
        YoungDiagram.ofRowLens μ.rowLens μ.rowLens_sorted := by
      congr 1
    rw [h1]
    exact YoungDiagram.ofRowLens_to_rowLens_eq_self
  simpa [heq] using hdom

/-- A Young diagram `μ` is **half-bounded** (`λ₁ ≤ 2 λ_ℓ`) if every nonempty row `i < μ.colLen 0`
satisfies `μ.rowLen 0 ≤ 2 * μ.rowLen i`. -/
def IsHalfBounded (μ : YoungDiagram) : Prop :=
  ∀ i < μ.colLen 0, μ.rowLen 0 ≤ 2 * μ.rowLen i

theorem isHalfBounded_iff_last (μ : YoungDiagram) (hpos : 0 < μ.colLen 0) :
    IsHalfBounded μ ↔ μ.rowLen 0 ≤ 2 * μ.rowLen (μ.colLen 0 - 1) := by
  constructor
  · intro h; exact h (μ.colLen 0 - 1) (by omega)
  · intro h i hi
    have hanti : μ.rowLen (μ.colLen 0 - 1) ≤ μ.rowLen i := rowLen_le_of_le μ (by omega)
    omega

/-- Number of distinct positive row lengths of `μ`. -/
def distinctRowLengths (μ : YoungDiagram) : ℕ :=
  μ.rowLens.toFinset.card

/-- Number of distinct positive column lengths of `μ`. -/
def distinctColLengths (μ : YoungDiagram) : ℕ :=
  distinctRowLengths μ.transpose

/-- A Young diagram `μ` is **Latin** if its cells can be filled with `0`-indexed colors so that
each row `i` uses distinct values in `{0, ..., rowLen i - 1}` and columns have distinct entries. -/
def IsLatin (μ : YoungDiagram) : Prop :=
  ∃ f : YoungDiagram.Cell μ → ℕ,
    (∀ c : YoungDiagram.Cell μ, f c < μ.rowLen c.val.1) ∧
    (∀ c₁ c₂ : YoungDiagram.Cell μ, c₁.val.1 = c₂.val.1 → f c₁ = f c₂ → c₁ = c₂) ∧
    (∀ c₁ c₂ : YoungDiagram.Cell μ, c₁.val.2 = c₂.val.2 → f c₁ = f c₂ → c₁ = c₂)

/- ### Basic `YoungDiagram` Double-Counting Identities -/

lemma cell_fst_lt_colLen (μ : YoungDiagram) (c : YoungDiagram.Cell μ) :
    c.val.1 < μ.colLen 0 := by
  rw [← YoungDiagram.mem_iff_lt_colLen]
  exact μ.up_left_mem le_rfl (Nat.zero_le c.val.2) c.property

lemma cell_snd_lt_rowLen (μ : YoungDiagram) (c : YoungDiagram.Cell μ) :
    c.val.2 < μ.rowLen 0 := by
  rw [← YoungDiagram.mem_iff_lt_rowLen]
  exact μ.up_left_mem (Nat.zero_le c.val.1) le_rfl c.property

lemma rowLen_eq_zero_of_ge_colLen (μ : YoungDiagram) {i : ℕ} (hi : μ.colLen 0 ≤ i) :
    μ.rowLen i = 0 := by
  by_contra hne
  have hmem : (i, 0) ∈ μ := YoungDiagram.mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hne)
  have hlt : i < μ.colLen 0 := YoungDiagram.mem_iff_lt_colLen.mp hmem
  omega

/-- Conjugate prefix sum identity: `∑_{j < a} μ.colLen j = ∑_{i < μ.colLen 0} min (μ.rowLen i) a`. -/
lemma sum_colLen_eq_sum_min_rowLen (μ : YoungDiagram) (a : ℕ) :
    ∑ j ∈ Finset.range a, μ.colLen j =
      ∑ i ∈ Finset.range (μ.colLen 0), min (μ.rowLen i) a := by
  let S : Finset (ℕ × ℕ) := μ.cells.filter fun p => p.2 < a
  have hcol : S.card = ∑ j ∈ Finset.range a, μ.colLen j := by
    have hpart : S = (Finset.range a).biUnion fun j => μ.cells.filter fun p => p.2 = j := by
      ext p
      simp only [S, Finset.mem_filter, Finset.mem_biUnion, Finset.mem_range]
      exact ⟨fun ⟨hp, hlt⟩ => ⟨p.2, hlt, hp, rfl⟩, fun ⟨_, hlt, hp, heq⟩ => ⟨hp, heq ▸ hlt⟩⟩
    rw [hpart, Finset.card_biUnion]
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [μ.colLen_eq_card]
      rfl
    · intro j₁ _ j₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro p h1 h2
      exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
  have hrow : S.card = ∑ i ∈ Finset.range (μ.colLen 0), min (μ.rowLen i) a := by
    have hpart : S = (Finset.range (μ.colLen 0)).biUnion fun i => S.filter fun p => p.1 = i := by
      ext p
      simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter]
      constructor
      · intro hp
        have hmem : p ∈ μ := (YoungDiagram.mem_cells p).mp (Finset.mem_filter.mp hp).1
        exact ⟨p.1, cell_fst_lt_colLen μ ⟨p, hmem⟩, hp, rfl⟩
      · rintro ⟨_, _, hp, _⟩; exact hp
    rw [hpart, Finset.card_biUnion]
    · refine Finset.sum_congr rfl fun i _ => ?_
      have hbij : (S.filter fun p => p.1 = i).card = (Finset.range (min (μ.rowLen i) a)).card := by
        refine Finset.card_bij (fun p _ => p.2) ?_ ?_ ?_
        · intro p hp
          rcases Finset.mem_filter.mp hp with ⟨hpS, hpi⟩
          rcases Finset.mem_filter.mp hpS with ⟨hpμ, hpa⟩
          have hmem : (p.1, p.2) ∈ μ := (YoungDiagram.mem_cells p).mp hpμ
          have hlt_r : p.2 < μ.rowLen i := hpi ▸ YoungDiagram.mem_iff_lt_rowLen.mp hmem
          exact Finset.mem_range.mpr (lt_min hlt_r hpa)
        · intro p₁ h1 p₂ h2 heq
          have hr1 := (Finset.mem_filter.mp h1).2
          have hr2 := (Finset.mem_filter.mp h2).2
          exact Prod.ext (hr1.trans hr2.symm) heq
        · intro j hj
          rw [Finset.mem_range, lt_min_iff] at hj
          refine ⟨(i, j), ?_, rfl⟩
          exact Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr
            ⟨(YoungDiagram.mem_cells (i, j)).mpr (YoungDiagram.mem_iff_lt_rowLen.mpr hj.1), hj.2⟩, rfl⟩
      rw [hbij, Finset.card_range]
    · intro i₁ _ i₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro p h1 h2
      exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
  rw [← hcol, hrow]

lemma sum_rowLen_eq_sum_min_colLen (μ : YoungDiagram) (a : ℕ) :
    ∑ i ∈ Finset.range a, μ.rowLen i =
      ∑ j ∈ Finset.range (μ.rowLen 0), min (μ.colLen j) a := by
  have h := sum_colLen_eq_sum_min_rowLen μ.transpose a
  simpa [YoungDiagram.colLen_transpose, YoungDiagram.rowLen_transpose] using h

/- ### Transpose Symmetry, `IsLatin → CDSColorable`, and `IsLatin → IsWide` -/

/-- Graph isomorphism `μ.toSimpleGraph ≃g μ.transpose.toSimpleGraph` via `(i, j) ↦ (j, i)`. -/
def transposeGraphIso (μ : YoungDiagram) :
    YoungDiagram.toSimpleGraph μ ≃g YoungDiagram.toSimpleGraph μ.transpose where
  toFun c := ⟨c.val.swap, by simp [YoungDiagram.mem_transpose]⟩
  invFun c := ⟨c.val.swap, by
    have h := c.property
    simp only [YoungDiagram.mem_cells, YoungDiagram.mem_transpose] at h
    exact h⟩
  left_inv c := Subtype.ext (Prod.swap_swap c.val)
  right_inv c := Subtype.ext (Prod.swap_swap c.val)
  map_rel_iff' := by
    intro a b
    change (¬ (⟨a.val.swap, by simp [YoungDiagram.mem_transpose]⟩ : YoungDiagram.Cell μ.transpose) =
      ⟨b.val.swap, by simp [YoungDiagram.mem_transpose]⟩ ∧
      ((a.val.swap.1 = b.val.swap.1 ∨ a.val.swap.2 = b.val.swap.2) ∨
       (b.val.swap.1 = a.val.swap.1 ∨ b.val.swap.2 = a.val.swap.2))) ↔
      (¬ a = b ∧ ((a.val.1 = b.val.1 ∨ a.val.2 = b.val.2) ∨ (b.val.1 = a.val.1 ∨ b.val.2 = a.val.2)))
    have hswap : (⟨a.val.swap, by simp [YoungDiagram.mem_transpose]⟩ : YoungDiagram.Cell μ.transpose) =
        ⟨b.val.swap, by simp [YoungDiagram.mem_transpose]⟩ ↔ a = b := by
      constructor
      · intro h; exact Subtype.ext (Prod.swap_injective (congrArg Subtype.val h))
      · intro h; subst h; rfl
    rw [hswap]
    simp only [Prod.fst_swap, Prod.snd_swap]
    tauto

theorem indepNumK_congr {V W : Type*} {G : SimpleGraph V} {H : SimpleGraph W}
    (e : G ≃g H) (k : ℕ) :
    SimpleGraph.indepNumK G k = SimpleGraph.indepNumK H k := by
  unfold SimpleGraph.indepNumK
  congr 1
  ext n
  constructor
  · rintro ⟨f, hf, hcard⟩
    refine ⟨fun i => e '' (f i), ?_, ?_⟩
    · intro i x hx y hy hxy
      rcases hx with ⟨x', hx', rfl⟩
      rcases hy with ⟨y', hy', rfl⟩
      intro hadj
      exact hf i hx' hy' (fun h => hxy (congrArg e h)) (e.map_rel_iff.mp hadj)
    · rw [← Set.image_iUnion, Set.ncard_image_of_injective _ e.injective, hcard]
  · rintro ⟨f, hf, hcard⟩
    refine ⟨fun i => e.symm '' (f i), ?_, ?_⟩
    · intro i x hx y hy hxy
      rcases hx with ⟨x', hx', rfl⟩
      rcases hy with ⟨y', hy', rfl⟩
      intro hadj
      exact hf i hx' hy' (fun h => hxy (congrArg e.symm h)) (e.symm.map_rel_iff.mp hadj)
    · rw [← Set.image_iUnion, Set.ncard_image_of_injective _ e.symm.injective, hcard]

theorem CDSColorable_congr {V W : Type*} [Fintype V] [Fintype W]
    {G : SimpleGraph V} {H : SimpleGraph W} (e : G ≃g H) :
    SimpleGraph.CDSColorable G ↔ SimpleGraph.CDSColorable H := by
  constructor
  · rintro ⟨C, hC⟩
    let C' : H.Coloring Nat := SimpleGraph.Coloring.mk (fun w => C (e.symm w))
      (fun hadj => C.valid (e.symm.map_rel_iff.mpr hadj))
    refine ⟨C', fun k => ?_⟩
    rw [← indepNumK_congr e k, ← hC k]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hset : C'.colorClass i = e '' (C.colorClass i) := by
      ext w
      change C (e.symm w) = i ↔ w ∈ e '' {v | C v = i}
      constructor
      · intro hw; exact ⟨e.symm w, hw, e.apply_symm_apply w⟩
      · rintro ⟨v, hv, rfl⟩; simpa using hv
    rw [hset, Set.ncard_image_of_injective _ e.injective]
  · rintro ⟨C, hC⟩
    let C' : G.Coloring Nat := SimpleGraph.Coloring.mk (fun v => C (e v))
      (fun hadj => C.valid (e.map_rel_iff.mpr hadj))
    refine ⟨C', fun k => ?_⟩
    rw [indepNumK_congr e k, ← hC k]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hset : C'.colorClass i = e.symm '' (C.colorClass i) := by
      ext v
      change C (e v) = i ↔ v ∈ e.symm '' {w | C w = i}
      constructor
      · intro hv; exact ⟨e v, hv, e.symm_apply_apply v⟩
      · rintro ⟨w, hw, rfl⟩; simpa using hw
    rw [hset, Set.ncard_image_of_injective _ e.symm.injective]

/-- Every Latin Young diagram `μ` has a CDS-colorable rook graph `μ.toSimpleGraph`. -/
theorem IsLatin.to_CDSColorable {μ : YoungDiagram} (hL : IsLatin μ) :
    SimpleGraph.CDSColorable (YoungDiagram.toSimpleGraph μ) := by
  classical
  rcases hL with ⟨f, hlt, hrow_inj, hcol_inj⟩
  let G := YoungDiagram.toSimpleGraph μ
  let C : G.Coloring ℕ := SimpleGraph.Coloring.mk f (by
    intro a b hadj heq
    simp only [G, YoungDiagram.toSimpleGraph, SimpleGraph.fromRel_adj] at hadj
    rcases hadj with ⟨hne, (hr | hc) | (hr | hc)⟩
    · exact hne (hrow_inj a b hr heq)
    · exact hne (hcol_inj a b hc heq)
    · exact hne (hrow_inj a b hr.symm heq)
    · exact hne (hcol_inj a b hc.symm heq))
  refine ⟨C, fun k => ?_⟩
  have hrow_bij : ∀ r < μ.colLen 0,
      (Finset.univ.filter fun c : YoungDiagram.Cell μ => c.val.1 = r ∧ f c < k).card =
        min k (μ.rowLen r) := by
    intro r _
    let rowCells : Finset (YoungDiagram.Cell μ) := Finset.univ.filter fun c => c.val.1 = r
    have hrowCard : rowCells.card = μ.rowLen r := by
      rw [μ.rowLen_eq_card]
      refine Finset.card_bij (fun c _ => c.val) ?_ ?_ ?_
      · intro c hc
        simp only [rowCells, Finset.mem_filter, Finset.mem_univ, true_and] at hc
        rw [YoungDiagram.mem_row_iff]; exact ⟨c.property, hc⟩
      · intro c₁ _ c₂ _ h; exact Subtype.ext h
      · intro x hx
        rw [YoungDiagram.mem_row_iff] at hx
        exact ⟨⟨x, hx.1⟩, by simp [rowCells, hx.2], rfl⟩
    have himg : rowCells.image f = Finset.range (μ.rowLen r) := by
      apply Finset.eq_of_subset_of_card_le
      · intro y hy
        rcases Finset.mem_image.mp hy with ⟨c, hc, rfl⟩
        simp only [rowCells, Finset.mem_filter, Finset.mem_univ, true_and] at hc
        rw [Finset.mem_range, ← hc]; exact hlt c
      · rw [Finset.card_range, Finset.card_image_of_injOn]
        · exact hrowCard.ge
        · intro c₁ hc₁ c₂ hc₂ heq
          simp only [Finset.mem_coe, rowCells, Finset.mem_filter, Finset.mem_univ, true_and] at hc₁ hc₂
          exact hrow_inj c₁ c₂ (hc₁.trans hc₂.symm) heq
    have hfilt_eq :
        (Finset.univ.filter fun c : YoungDiagram.Cell μ => c.val.1 = r ∧ f c < k) =
          rowCells.filter (fun c => f c < k) := by
      ext c; simp [rowCells]
    rw [hfilt_eq]
    have hinj : Set.InjOn f (rowCells.filter (fun c => f c < k)) := by
      intro c₁ hc₁ c₂ hc₂ heq
      simp only [Finset.mem_coe, Finset.mem_filter, rowCells, Finset.mem_univ, true_and] at hc₁ hc₂
      exact hrow_inj c₁ c₂ (hc₁.1.trans hc₂.1.symm) heq
    rw [← Finset.card_image_of_injOn hinj]
    have himg2 : (rowCells.filter (fun c => f c < k)).image f = Finset.range (min k (μ.rowLen r)) := by
      ext y
      simp only [Finset.mem_image, Finset.mem_filter, Finset.mem_range, lt_min_iff]
      constructor
      · rintro ⟨c, ⟨hc, hfk⟩, rfl⟩
        refine ⟨hfk, ?_⟩
        have hy : f c ∈ rowCells.image f := Finset.mem_image_of_mem f hc
        rw [himg, Finset.mem_range] at hy; exact hy
      · rintro ⟨hyk, hyr⟩
        have hy : y ∈ rowCells.image f := by rw [himg, Finset.mem_range]; exact hyr
        rcases Finset.mem_image.mp hy with ⟨c, hc, rfl⟩
        exact ⟨c, ⟨hc, hyk⟩, rfl⟩
    rw [himg2, Finset.card_range]
  have hsum_color :
      ∑ i ∈ Finset.range k, (C.colorClass i).ncard =
        ∑ r ∈ Finset.range (μ.colLen 0), min k (μ.rowLen r) := by
    have h1 : ∀ i, (C.colorClass i).ncard = (Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i).card := by
      intro i
      have : C.colorClass i = ↑(Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i) := by
        ext c; change f c = i ↔ c ∈ (Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i); simp
      rw [this, Set.ncard_coe_finset]
    simp_rw [h1]
    rw [← Finset.card_biUnion]
    · have hunion : (Finset.range k).biUnion (fun i => Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i) =
          Finset.univ.filter fun c : YoungDiagram.Cell μ => f c < k := by
        ext c; simp
      rw [hunion]
      have hpart : (Finset.univ.filter fun c : YoungDiagram.Cell μ => f c < k) =
          (Finset.range (μ.colLen 0)).biUnion
            (fun r => Finset.univ.filter fun c : YoungDiagram.Cell μ => c.val.1 = r ∧ f c < k) := by
        ext c
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_biUnion, Finset.mem_range]
        exact ⟨fun h => ⟨c.val.1, cell_fst_lt_colLen μ c, rfl, h⟩, fun ⟨_, _, _, h⟩ => h⟩
      rw [hpart, Finset.card_biUnion]
      · exact Finset.sum_congr rfl fun r hr => hrow_bij r (Finset.mem_range.mp hr)
      · intro r₁ _ r₂ _ hne
        dsimp only [Function.onFun]
        rw [Finset.disjoint_left]
        intro c hc₁ hc₂
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc₁ hc₂
        exact hne (hc₁.1.symm.trans hc₂.1)
    · intro i₁ _ i₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro c hc₁ hc₂
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc₁ hc₂
      exact hne (hc₁.symm.trans hc₂)
  have hsup : SimpleGraph.indepNumK G k = ∑ r ∈ Finset.range (μ.colLen 0), min k (μ.rowLen r) := by
    unfold SimpleGraph.indepNumK
    apply le_antisymm
    · apply csSup_le
      · refine ⟨0, fun _ => ∅, fun _ => by simp [SimpleGraph.IsIndepSet], by simp⟩
      · rintro n ⟨S, hS, rfl⟩
        let U : Finset (YoungDiagram.Cell μ) := (⋃ i, S i).toFinset
        have hncard : (⋃ i, S i).ncard = U.card := by rw [Set.ncard_eq_toFinset_card']
        rw [hncard]
        have hpart : U = (Finset.range (μ.colLen 0)).biUnion (fun r => U.filter fun c => c.val.1 = r) := by
          ext c
          simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter]
          exact ⟨fun hc => ⟨c.val.1, cell_fst_lt_colLen μ c, hc, rfl⟩, fun ⟨_, _, hc, _⟩ => hc⟩
        rw [hpart, Finset.card_biUnion]
        · refine Finset.sum_le_sum fun r _ => ?_
          rw [le_min_iff]
          constructor
          · have hsub : U.filter (fun c => c.val.1 = r) ⊆
                Finset.univ.biUnion (fun i : Fin k => (S i).toFinset.filter fun c => c.val.1 = r) := by
              intro c hc
              simp only [Finset.mem_filter, U, Set.mem_toFinset, Set.mem_iUnion] at hc
              rcases hc.1 with ⟨i, hi⟩
              exact Finset.mem_biUnion.mpr ⟨i, Finset.mem_univ i,
                Finset.mem_filter.mpr ⟨Set.mem_toFinset.mpr hi, hc.2⟩⟩
            calc (U.filter (fun c => c.val.1 = r)).card
                ≤ (Finset.univ.biUnion (fun i : Fin k => (S i).toFinset.filter fun c => c.val.1 = r)).card :=
                  Finset.card_le_card hsub
              _ ≤ ∑ i : Fin k, ((S i).toFinset.filter fun c => c.val.1 = r).card := Finset.card_biUnion_le
              _ ≤ ∑ _i : Fin k, 1 := by
                  refine Finset.sum_le_sum fun i _ => ?_
                  rw [Finset.card_le_one]
                  intro c₁ hc₁ c₂ hc₂
                  simp only [Finset.mem_filter, Set.mem_toFinset] at hc₁ hc₂
                  by_contra hne
                  have hadj : G.Adj c₁ c₂ := by
                    simp only [G, YoungDiagram.toSimpleGraph, SimpleGraph.fromRel_adj]
                    exact ⟨hne, Or.inl (Or.inl (hc₁.2.trans hc₂.2.symm))⟩
                  exact hS i hc₁.1 hc₂.1 hne hadj
              _ = k := by simp
          · rw [μ.rowLen_eq_card]
            refine Finset.card_le_card_of_injOn (fun c => c.val) ?_ ?_
            · intro c hc
              simp only [Finset.mem_coe, Finset.mem_filter] at hc
              rw [Finset.mem_coe, YoungDiagram.mem_row_iff]
              exact ⟨c.property, hc.2⟩
            · intro c₁ _ c₂ _ h; exact Subtype.ext h
        · intro r₁ _ r₂ _ hne
          dsimp only [Function.onFun]
          rw [Finset.disjoint_left]
          intro c hc₁ hc₂
          simp only [Finset.mem_filter] at hc₁ hc₂
          exact hne (hc₁.2.symm.trans hc₂.2)
    · rw [← hsum_color]
      apply le_csSup
      · refine ⟨Fintype.card (YoungDiagram.Cell μ), ?_⟩
        rintro n ⟨S, _, rfl⟩
        rw [Set.ncard_eq_toFinset_card']
        exact Finset.card_le_univ _
      · refine ⟨fun i : Fin k => C.colorClass i.val, ?_, ?_⟩
        · intro i x hx y hy _ hadj
          have hx' : f x = i.val := hx
          have hy' : f y = i.val := hy
          exact C.valid hadj (hx'.trans hy'.symm)
        · have hunion : (⋃ i : Fin k, C.colorClass i.val) =
              ↑((Finset.range k).biUnion fun i => Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i) := by
            ext c
            simp only [Set.mem_iUnion, Finset.mem_coe, Finset.mem_biUnion, Finset.mem_range,
              Finset.mem_filter, Finset.mem_univ, true_and]
            exact ⟨fun ⟨i, hi⟩ => ⟨i.val, i.isLt, hi⟩, fun ⟨i, hik, hi⟩ => ⟨⟨i, hik⟩, hi⟩⟩
          rw [hunion, Set.ncard_coe_finset, Finset.card_biUnion]
          · refine Finset.sum_congr rfl fun i _ => ?_
            have : C.colorClass i = ↑(Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i) := by
              ext c; change f c = i ↔ c ∈ (Finset.univ.filter fun c : YoungDiagram.Cell μ => f c = i); simp
            rw [this, Set.ncard_coe_finset]
          · intro i₁ _ i₂ _ hne
            dsimp only [Function.onFun]
            rw [Finset.disjoint_left]
            intro c hc₁ hc₂
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc₁ hc₂
            exact hne (hc₁.symm.trans hc₂)
  rw [hsum_color, hsup]

theorem IsLatin.transpose_to_CDSColorable {μ : YoungDiagram} (hL : IsLatin μ.transpose) :
    SimpleGraph.CDSColorable (YoungDiagram.toSimpleGraph μ) :=
  (CDSColorable_congr (transposeGraphIso μ)).mpr hL.to_CDSColorable

/-- Every Latin Young diagram dominates its conjugate (`IsLatin μ → Dominates μ μ.transpose`). -/
theorem IsLatin.dominates_transpose {μ : YoungDiagram} (hL : IsLatin μ) :
    Dominates μ μ.transpose := by
  classical
  rcases hL with ⟨f, hlt, hrow_inj, hcol_inj⟩
  intro a
  let S : Finset (YoungDiagram.Cell μ) := Finset.univ.filter fun c => c.val.2 < a
  have hS_lhs : ∑ j ∈ Finset.range a, μ.transpose.rowLen j = S.card := by
    have hpart : S = (Finset.range a).biUnion fun j => Finset.univ.filter fun c : YoungDiagram.Cell μ => c.val.2 = j := by
      ext c
      simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_biUnion, Finset.mem_range]
      exact ⟨fun h => ⟨c.val.2, h, rfl⟩, fun ⟨_, hlt', heq⟩ => heq ▸ hlt'⟩
    rw [hpart, Finset.card_biUnion]
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [YoungDiagram.rowLen_transpose, μ.colLen_eq_card]
      refine Finset.card_bij (fun x hx => ⟨x, (YoungDiagram.mem_col_iff.mp hx).1⟩) ?_ ?_ ?_
      · intro x hx
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        exact (YoungDiagram.mem_col_iff.mp hx).2
      · intro x₁ _ x₂ _ h; exact congrArg Subtype.val h
      · intro c hc
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc
        exact ⟨c.val, YoungDiagram.mem_col_iff.mpr ⟨c.property, hc⟩, Subtype.ext rfl⟩
    · intro j₁ _ j₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro c h1 h2
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2
      exact hne (h1.symm.trans h2)
  have hS_part : S.card = ∑ col ∈ Finset.range (μ.rowLen 0), (S.filter fun c => f c = col).card := by
    rw [← Finset.card_biUnion]
    · congr 1; ext c
      simp only [Finset.mem_biUnion, Finset.mem_range, Finset.mem_filter]
      exact ⟨fun hc => ⟨f c, lt_of_lt_of_le (hlt c) (rowLen_le_of_le μ (Nat.zero_le _)), hc, rfl⟩,
        fun ⟨_, _, hc, _⟩ => hc⟩
    · intro c₁ _ c₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro x h1 h2
      exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
  have hbound : ∀ col ∈ Finset.range (μ.rowLen 0),
      (S.filter fun c => f c = col).card ≤ min (μ.colLen col) a := by
    intro col _
    rw [le_min_iff]
    constructor
    · have hinj : Set.InjOn (fun c : YoungDiagram.Cell μ => c.val.1) (S.filter fun c => f c = col) := by
        intro c₁ h1 c₂ h2 heq
        simp only [Finset.mem_coe, Finset.mem_filter] at h1 h2
        exact hrow_inj c₁ c₂ heq (h1.2.trans h2.2.symm)
      rw [← Finset.card_image_of_injOn hinj]
      have hsub : (S.filter fun c => f c = col).image (fun c => c.val.1) ⊆ Finset.range (μ.colLen col) := by
        intro r hr
        rcases Finset.mem_image.mp hr with ⟨c, hc, rfl⟩
        have hfc : col < μ.rowLen c.val.1 := (Finset.mem_filter.mp hc).2 ▸ hlt c
        rw [Finset.mem_range, ← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]
        exact hfc
      exact le_trans (Finset.card_le_card hsub) (Finset.card_range _).le
    · have hinj : Set.InjOn (fun c : YoungDiagram.Cell μ => c.val.2) (S.filter fun c => f c = col) := by
        intro c₁ h1 c₂ h2 heq
        simp only [Finset.mem_coe, Finset.mem_filter] at h1 h2
        exact hcol_inj c₁ c₂ heq (h1.2.trans h2.2.symm)
      rw [← Finset.card_image_of_injOn hinj]
      have hsub : (S.filter fun c => f c = col).image (fun c => c.val.2) ⊆ Finset.range a := by
        intro j hj
        rcases Finset.mem_image.mp hj with ⟨c, hc, rfl⟩
        exact Finset.mem_range.mpr (Finset.mem_filter.mp (Finset.mem_filter.mp hc).1).2
      exact le_trans (Finset.card_le_card hsub) (Finset.card_range _).le
  calc ∑ j ∈ Finset.range a, μ.transpose.rowLen j
      = S.card := hS_lhs
    _ = ∑ col ∈ Finset.range (μ.rowLen 0), (S.filter fun c => f c = col).card := hS_part
    _ ≤ ∑ col ∈ Finset.range (μ.rowLen 0), min (μ.colLen col) a := Finset.sum_le_sum hbound
    _ = ∑ i ∈ Finset.range a, μ.rowLen i := (sum_rowLen_eq_sum_min_colLen μ a).symm

private lemma sublist_exists_strictMono_getElem {α : Type*} :
    ∀ {l₁ l₂ : List α}, l₁.Sublist l₂ →
      ∃ σ : Fin l₁.length → Fin l₂.length, StrictMono σ ∧ ∀ i : Fin l₁.length, l₂[(σ i).val] = l₁[i.val]
  | _, _, .slnil => ⟨fun i => Fin.elim0 i, fun i => Fin.elim0 i, fun i => Fin.elim0 i⟩
  | _, _ :: _, .cons _ h => by
    obtain ⟨σ, hmono, hget⟩ := sublist_exists_strictMono_getElem h
    refine ⟨fun i => (σ i).succ, fun i j hij => Fin.succ_lt_succ_iff.mpr (hmono hij), fun i => ?_⟩
    simpa using hget i
  | _ :: _, _ :: _, .cons_cons _ h => by
    obtain ⟨σ, hmono, hget⟩ := sublist_exists_strictMono_getElem h
    refine ⟨Fin.cases ⟨0, Nat.succ_pos _⟩ (fun i => (σ i).succ), ?_, ?_⟩
    · intro i j hij
      rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨i', rfl⟩ <;>
        rcases Fin.eq_zero_or_eq_succ j with rfl | ⟨j', rfl⟩
      · exact absurd hij (lt_irrefl _)
      · simp only [Fin.cases_zero, Fin.cases_succ]; exact Fin.succ_pos _
      · exact absurd hij (not_lt.mpr (Fin.zero_le _))
      · simp only [Fin.cases_succ]
        exact Fin.succ_lt_succ_iff.mpr (hmono (Fin.succ_lt_succ_iff.mp hij))
    · intro i
      rcases Fin.eq_zero_or_eq_succ i with rfl | ⟨i', rfl⟩
      · rfl
      · simpa using hget i'

/-- Every Latin Young diagram is wide (`IsLatin μ → IsWide μ`). -/
theorem IsLatin.isWide {μ : YoungDiagram} (hL : IsLatin μ) : IsWide μ := by
  rcases hL with ⟨f, hlt, hrow_inj, hcol_inj⟩
  intro w hw
  have hsort : w.SortedGE :=
    List.sortedGE_iff_pairwise.mpr ((List.sortedGE_iff_pairwise.mp μ.rowLens_sorted).sublist hw)
  let ν := YoungDiagram.ofRowLens w hsort
  obtain ⟨σ, hσ_mono, hσ_get⟩ := sublist_exists_strictMono_getElem hw
  have hmem_map : ∀ c : YoungDiagram.Cell ν,
      ∃ h1 : c.val.1 < w.length, ((σ ⟨c.val.1, h1⟩).val, c.val.2) ∈ μ := by
    intro c
    have hmem_of := YoungDiagram.mem_ofRowLens.mp c.property
    rcases hmem_of with ⟨h1, h2⟩
    refine ⟨h1, ?_⟩
    rw [YoungDiagram.mem_iff_lt_rowLen]
    have hget_μ : μ.rowLens[(σ ⟨c.val.1, h1⟩).val] = μ.rowLen (σ ⟨c.val.1, h1⟩).val :=
      μ.get_rowLens (h := (σ ⟨c.val.1, h1⟩).isLt)
    have heq : μ.rowLens[(σ ⟨c.val.1, h1⟩).val] = w[c.val.1]'h1 := hσ_get ⟨c.val.1, h1⟩
    omega
  let embed : YoungDiagram.Cell ν → YoungDiagram.Cell μ := fun c =>
    ⟨((σ ⟨c.val.1, (hmem_map c).1⟩).val, c.val.2), (hmem_map c).2⟩
  have hν_latin : IsLatin ν := by
    refine ⟨fun c => f (embed c), ?_, ?_, ?_⟩
    · intro c
      have h1 := (hmem_map c).1
      have hltc := hlt (embed c)
      dsimp only [embed] at hltc ⊢
      have hget_μ : μ.rowLens[(σ ⟨c.val.1, h1⟩).val] = μ.rowLen (σ ⟨c.val.1, h1⟩).val :=
        μ.get_rowLens (h := (σ ⟨c.val.1, h1⟩).isLt)
      have heq : μ.rowLens[(σ ⟨c.val.1, h1⟩).val] = w[c.val.1]'h1 := hσ_get ⟨c.val.1, h1⟩
      have hrow_eq : ν.rowLen c.val.1 = w[c.val.1]'h1 := YoungDiagram.rowLen_ofRowLens ⟨c.val.1, h1⟩
      rw [hrow_eq]; omega
    · intro c₁ c₂ hr hfeq
      have h1 := (hmem_map c₁).1
      have h2 := (hmem_map c₂).1
      have hsame : (embed c₁).val.1 = (embed c₂).val.1 := by
        dsimp only [embed]
        have : (⟨c₁.val.1, h1⟩ : Fin w.length) = ⟨c₂.val.1, h2⟩ := Fin.ext hr
        rw [this]
      have hemb := hrow_inj (embed c₁) (embed c₂) hsame hfeq
      have hsnd : c₁.val.2 = c₂.val.2 := congrArg (fun x : YoungDiagram.Cell μ => x.val.2) hemb
      exact Subtype.ext (Prod.ext hr hsnd)
    · intro c₁ c₂ hc hfeq
      have hemb := hcol_inj (embed c₁) (embed c₂) hc hfeq
      have hfst : (σ ⟨c₁.val.1, (hmem_map c₁).1⟩).val = (σ ⟨c₂.val.1, (hmem_map c₂).1⟩).val :=
        congrArg (fun x : YoungDiagram.Cell μ => x.val.1) hemb
      have hfin : (⟨c₁.val.1, (hmem_map c₁).1⟩ : Fin w.length) = ⟨c₂.val.1, (hmem_map c₂).1⟩ :=
        hσ_mono.injective (Fin.ext hfst)
      exact Subtype.ext (Prod.ext (congrArg Fin.val hfin) hc)
  exact hν_latin.dominates_transpose

-- ============================================================================
-- SECTION 2: CORE ALGEBRAIC LEMMAS FOR THEOREM A1
-- ============================================================================

/-- Exact algebraic reduction for Step 1 / Step 4 budget. -/
theorem budget_cap_sub_ge (p q1 s1 s2 : ℤ)
    (hs1 : s1 ≤ p) (hs2 : s2 ≤ p) (hq1 : q1 ≤ p) :
    let s1' := max s1 q1
    let s2' := max s2 q1
    s1' * s2' ≤ (s1' - s1) * p + (s2' - s2) * p + s1 * s2 := by
  intro s1' s2'
  have h1 : 0 ≤ s1' - s1 := sub_nonneg.mpr (le_max_left s1 q1)
  have h2 : 0 ≤ s2' - s2 := sub_nonneg.mpr (le_max_left s2 q1)
  have h3 : 0 ≤ p - s2' := sub_nonneg.mpr (max_le hs2 hq1)
  have h4 : 0 ≤ p - s1 := sub_nonneg.mpr hs1
  have hid :
      (s1' - s1) * p + (s2' - s2) * p + s1 * s2 - s1' * s2' =
      (s1' - s1) * (p - s2') + (s2' - s2) * (p - s1) := by ring
  nlinarith

/-- Universal 3-line dominance two-prefix inequality. -/
theorem dominance_two_prefix_bound {ell : ℕ} (lam : Fin ell → ℕ) (a b : ℕ)
    (hdom : (∑ i : Fin ell, min (lam i) a) ≤
            ∑ i ∈ Finset.univ.filter (fun i : Fin ell => i.val < a), lam i) :
    (∑ i : Fin ell, min (lam i) a) + (∑ i : Fin ell, min (lam i) b) ≤
    (∑ i : Fin ell, lam i) + a * b := by
  classical
  set S : Finset (Fin ell) := Finset.univ.filter (fun i : Fin ell => i.val < a)
  set T : Finset (Fin ell) := Finset.univ.filter (fun i : Fin ell => ¬ i.val < a)
  have hsplit_lam : (∑ i : Fin ell, lam i) = (∑ i ∈ S, lam i) + (∑ i ∈ T, lam i) := by
    simpa [S, T] using (Finset.sum_filter_add_sum_filter_not Finset.univ (fun i : Fin ell => i.val < a) lam).symm
  have hsplit_b : (∑ i : Fin ell, min (lam i) b) =
      (∑ i ∈ S, min (lam i) b) + (∑ i ∈ T, min (lam i) b) := by
    simpa [S, T] using (Finset.sum_filter_add_sum_filter_not Finset.univ (fun i : Fin ell => i.val < a) (fun i => min (lam i) b)).symm
  have hT : (∑ i ∈ T, min (lam i) b) ≤ ∑ i ∈ T, lam i :=
    Finset.sum_le_sum (fun i _ => Nat.min_le_left (lam i) b)
  have hS_le : (∑ i ∈ S, min (lam i) b) ≤ S.card * b := by
    calc (∑ i ∈ S, min (lam i) b)
        ≤ ∑ _i ∈ S, b := Finset.sum_le_sum (fun i _ => Nat.min_le_right (lam i) b)
      _ = S.card * b := by simp
  have hcard : S.card ≤ a := by
    have hinj : S.card = (S.image Fin.val).card :=
      (Finset.card_image_of_injective S Fin.val_injective).symm
    have hsub : S.image Fin.val ⊆ Finset.range a := by
      intro x hx
      rcases Finset.mem_image.mp hx with ⟨i, hi, rfl⟩
      exact Finset.mem_range.mpr (Finset.mem_filter.mp hi).2
    calc S.card = (S.image Fin.val).card := hinj
      _ ≤ (Finset.range a).card := Finset.card_le_card hsub
      _ = a := Finset.card_range a
  have hS_ab : S.card * b ≤ a * b := Nat.mul_le_mul_right b hcard
  omega

/-- Exact Step-4 algebraic cancellation. -/
theorem budget_cancellation_step4 (k ell s1' s2' Pa Pb tot : ℤ)
    (hdom : Pa + Pb ≤ tot + (k + s1') * (k + s2')) :
    (Pa - k * ell - k * s1') + (Pb - k * ell - k * s2') - s1' * s2' ≤
    tot - 2 * k * ell + k * k := by
  nlinarith

/-- Exact 6-line algebraic core of Step 2 (Claim 2.1 strict slack `> k`). -/
theorem overflow_alpha_q1_e1_core (k n p q1 e1 a b S_rem : ℤ)
    (h_half : n ≤ 2 * k)
    (hp : 1 ≤ p)
    (hq1_le : q1 ≤ p)
    (hr1 : p + e1 ≤ n - k - 1)
    (ha : 0 ≤ a)
    (hb : 0 ≤ b)
    (hab : a + b < e1)
    (hS : k * (k + p + e1 + 1) - a * n - (k - a) * (k + p + b) ≤ S_rem) :
    q1 * e1 + k < q1 * (a + b) + S_rem := by
  have hkq1 : 0 < k - q1 := by omega
  have heb : a + 1 ≤ e1 - b := by omega
  have hcoef : n - k - p - b - q1 ≤ k - q1 - 1 := by omega
  have hprod : a * (n - k - p - b - q1) ≤ a * (k - q1 - 1) :=
    mul_le_mul_of_nonneg_left hcoef ha
  have hprod2 : (k - q1) * (a + 1) ≤ (k - q1) * (e1 - b) :=
    mul_le_mul_of_nonneg_left heb (le_of_lt hkq1)
  nlinarith

/-- Exact 4-case list-size lower bound for Step 3 (`|L_A(t, u)| ≥ p + 1 > p ≥ Δ(A)`). -/
theorem galvin_list_size_gt_p (k p rt ru : ℤ)
    (h_p_le_k : p ≤ k)
    (hrt_pos : 1 ≤ rt) (hru_pos : 1 ≤ ru)
    (hrt_lt_k : rt ≤ k - 1) (hru_lt_k : ru ≤ k - 1) :
    let et := max 0 (rt - p)
    let eu := max 0 (ru - p)
    (p < rt ∧ p < ru → p + 1 ≤ min rt ru) ∧
    (p < rt ∧ ru ≤ p → p + 1 ≤ k + ru - et) ∧
    (rt ≤ p ∧ p < ru → p + 1 ≤ k + rt - eu) ∧
    (rt ≤ p ∧ ru ≤ p → p + 1 ≤ k + min rt ru) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro h <;> omega

-- ============================================================================
-- SECTION 3: STEP 6 — LEFT-BLOCK KŐNIG COMPLETION (SHARED BY CASE 0 & MAIN CASE)
-- ============================================================================

private lemma left_block_completion (μ : YoungDiagram) (ell n k m : ℕ)
    (hell_eq : ell = μ.colLen 0) (hn_eq : n = μ.rowLen 0)
    (hk_eq : k = μ.rowLen (ell - 1)) (hm_eq : m = n - k)
    (hell_pos : 0 < ell)
    (fR : Fin ell × Fin m → ℕ)
    (hfR_lt : ∀ e ∈ (Finset.univ.filter fun e : Fin ell × Fin m => k + e.2.val < μ.rowLen e.1.val),
      fR e < μ.rowLen e.1.val)
    (hfR_row : ∀ e₁ ∈ (Finset.univ.filter fun e : Fin ell × Fin m => k + e.2.val < μ.rowLen e.1.val),
      ∀ e₂ ∈ (Finset.univ.filter fun e : Fin ell × Fin m => k + e.2.val < μ.rowLen e.1.val),
      e₁.1 = e₂.1 → fR e₁ = fR e₂ → e₁ = e₂)
    (hfR_col : ∀ e₁ ∈ (Finset.univ.filter fun e : Fin ell × Fin m => k + e.2.val < μ.rowLen e.1.val),
      ∀ e₂ ∈ (Finset.univ.filter fun e : Fin ell × Fin m => k + e.2.val < μ.rowLen e.1.val),
      e₁.2 = e₂.2 → fR e₁ = fR e₂ → e₁ = e₂)
    (hsym_cap : ∀ s : Fin n,
      μ.colLen s.val - ((Finset.univ.filter fun e : Fin ell × Fin m => k + e.2.val < μ.rowLen e.1.val).filter fun e => fR e = s.val).card ≤ k) :
    IsLatin μ := by
  classical
  let R_edges : Finset (Fin ell × Fin m) :=
    Finset.univ.filter fun e => k + e.2.val < μ.rowLen e.1.val
  have hk_le_row : ∀ i : Fin ell, k ≤ μ.rowLen i.val := fun i =>
    hk_eq ▸ rowLen_le_of_le μ (by omega)
  have hrow_le_n : ∀ i : Fin ell, μ.rowLen i.val ≤ n := fun i =>
    hn_eq ▸ rowLen_le_of_le μ (Nat.zero_le _)
  let E_L : Finset (Fin ell × Fin n) :=
    Finset.univ.filter fun p =>
      p.2.val < μ.rowLen p.1.val ∧ ¬ ∃ u : Fin m, (p.1, u) ∈ R_edges ∧ fR (p.1, u) = p.2.val
  have hEL_row_card : ∀ i : Fin ell, (E_L.filter fun p => p.1 = i).card = k := by
    intro i
    let allS : Finset (Fin n) := Finset.univ.filter fun s : Fin n => s.val < μ.rowLen i.val
    let usedR : Finset (Fin ell × Fin m) := R_edges.filter fun e => e.1 = i
    let usedS : Finset (Fin n) := allS.filter fun s => ∃ u : Fin m, (i, u) ∈ R_edges ∧ fR (i, u) = s.val
    have hallS_card : allS.card = μ.rowLen i.val := by
      have hbij : allS.card = (Finset.range (μ.rowLen i.val)).card := by
        refine Finset.card_bij (fun s _ => s.val) ?_ ?_ ?_
        · intro s hs; exact Finset.mem_range.mpr (Finset.mem_filter.mp hs).2
        · intro s₁ _ s₂ _ h; exact Fin.ext h
        · intro x hx
          have hxn : x < n := lt_of_lt_of_le (Finset.mem_range.mp hx) (hrow_le_n i)
          exact ⟨⟨x, hxn⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_range.mp hx⟩, rfl⟩
      rw [hbij, Finset.card_range]
    have husedR_card : usedR.card = μ.rowLen i.val - k := by
      have hbij : usedR.card = (Finset.range (μ.rowLen i.val - k)).card := by
        refine Finset.card_bij (fun e _ => e.2.val) ?_ ?_ ?_
        · intro e he
          rcases Finset.mem_filter.mp he with ⟨heR, hei⟩
          have hlt : k + e.2.val < μ.rowLen e.1.val := (Finset.mem_filter.mp heR).2
          rw [hei] at hlt
          rw [Finset.mem_range]; omega
        · intro e₁ h1 e₂ h2 heq
          have hi1 := (Finset.mem_filter.mp h1).2
          have hi2 := (Finset.mem_filter.mp h2).2
          exact Prod.ext (hi1.trans hi2.symm) (Fin.ext heq)
        · intro x hx
          rw [Finset.mem_range] at hx
          have hxm : x < m := by have := hrow_le_n i; omega
          refine ⟨(i, ⟨x, hxm⟩), ?_, rfl⟩
          exact Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, rfl⟩
      rw [hbij, Finset.card_range]
    have husedS_card : usedS.card = usedR.card := by
      symm
      refine Finset.card_bij (fun e he => ⟨fR e, lt_of_lt_of_le (hfR_lt e (Finset.mem_filter.mp he).1) (hrow_le_n e.1)⟩) ?_ ?_ ?_
      · intro e he
        rcases Finset.mem_filter.mp he with ⟨heR, hei⟩
        refine Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, ?_⟩
        · dsimp only; rw [← hei]; exact hfR_lt e heR
        · refine ⟨e.2, ?_, ?_⟩
          · rw [← hei]; exact heR
          · cases e; dsimp only at hei ⊢; subst hei; rfl
      · intro e₁ h1 e₂ h2 hEq
        have heq_val : fR e₁ = fR e₂ := congrArg Fin.val hEq
        exact hfR_row e₁ (Finset.mem_filter.mp h1).1 e₂ (Finset.mem_filter.mp h2).1
          ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm) heq_val
      · intro s hs
        rcases Finset.mem_filter.mp hs with ⟨_, u, huR, hfu⟩
        exact ⟨(i, u), Finset.mem_filter.mpr ⟨huR, rfl⟩, Fin.ext hfu⟩
    have hEL_bij : (E_L.filter fun p => p.1 = i).card = (allS \ usedS).card := by
      refine Finset.card_bij (fun p _ => p.2) ?_ ?_ ?_
      · intro p hp
        rcases Finset.mem_filter.mp hp with ⟨hpL, hpi⟩
        rcases Finset.mem_filter.mp hpL with ⟨_, hlt_r, hnot⟩
        rw [hpi] at hlt_r hnot
        exact Finset.mem_sdiff.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt_r⟩,
          fun h => hnot (Finset.mem_filter.mp h).2⟩
      · intro p₁ h1 p₂ h2 h2eq
        exact Prod.ext ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm) h2eq
      · intro s hs
        rcases Finset.mem_sdiff.mp hs with ⟨hsA, hsNot⟩
        have hlt_r := (Finset.mem_filter.mp hsA).2
        have hnot : ¬ ∃ u : Fin m, (i, u) ∈ R_edges ∧ fR (i, u) = s.val :=
          fun h => hsNot (Finset.mem_filter.mpr ⟨hsA, h⟩)
        exact ⟨(i, s), Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt_r, hnot⟩, rfl⟩, rfl⟩
    have hsub : usedS ⊆ allS := Finset.filter_subset _ allS
    rw [hEL_bij, Finset.card_sdiff_of_subset hsub, hallS_card, husedS_card, husedR_card]
    have := hk_le_row i
    omega
  have hEL_col_le : ∀ s : Fin n, (E_L.filter fun p => p.2 = s).card ≤ k := by
    intro s
    let allI : Finset (Fin ell) := Finset.univ.filter fun i : Fin ell => s.val < μ.rowLen i.val
    let usedI : Finset (Fin ell) := allI.filter fun i => ∃ u : Fin m, (i, u) ∈ R_edges ∧ fR (i, u) = s.val
    have hallI_card : allI.card = μ.colLen s.val := by
      have hcol_le : μ.colLen s.val ≤ ell := hell_eq ▸ colLen_le_of_le μ (Nat.zero_le _)
      have hbij : allI.card = (Finset.range (μ.colLen s.val)).card := by
        refine Finset.card_bij (fun i _ => i.val) ?_ ?_ ?_
        · intro i hi
          rw [Finset.mem_range, ← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]
          exact (Finset.mem_filter.mp hi).2
        · intro i₁ _ i₂ _ h; exact Fin.ext h
        · intro r hr
          rw [Finset.mem_range] at hr
          have hrl : r < ell := lt_of_lt_of_le hr hcol_le
          have hsr : s.val < μ.rowLen r := by
            rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]; exact hr
          exact ⟨⟨r, hrl⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hsr⟩, rfl⟩
      rw [hbij, Finset.card_range]
    have husedI_card : usedI.card = (R_edges.filter fun e => fR e = s.val).card := by
      symm
      refine Finset.card_bij (fun e _ => e.1) ?_ ?_ ?_
      · intro e he
        rcases Finset.mem_filter.mp he with ⟨heR, hfe⟩
        refine Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, ⟨e.2, heR, hfe⟩⟩
        rw [← hfe]; exact hfR_lt e heR
      · intro e₁ h1 e₂ h2 h1eq
        exact hfR_row e₁ (Finset.mem_filter.mp h1).1 e₂ (Finset.mem_filter.mp h2).1 h1eq
          ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)
      · intro i hi
        rcases Finset.mem_filter.mp hi with ⟨_, u, huR, hfu⟩
        exact ⟨(i, u), Finset.mem_filter.mpr ⟨huR, hfu⟩, rfl⟩
    have hEL_bij : (E_L.filter fun p => p.2 = s).card = (allI \ usedI).card := by
      refine Finset.card_bij (fun p _ => p.1) ?_ ?_ ?_
      · intro p hp
        rcases Finset.mem_filter.mp hp with ⟨hpL, hps⟩
        rcases Finset.mem_filter.mp hpL with ⟨_, hlt_r, hnot⟩
        rw [hps] at hlt_r hnot
        exact Finset.mem_sdiff.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt_r⟩,
          fun h => hnot (Finset.mem_filter.mp h).2⟩
      · intro p₁ h1 p₂ h2 h1eq
        exact Prod.ext h1eq ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)
      · intro i hi
        rcases Finset.mem_sdiff.mp hi with ⟨hiA, hiNot⟩
        have hlt_r := (Finset.mem_filter.mp hiA).2
        have hnot : ¬ ∃ u : Fin m, (i, u) ∈ R_edges ∧ fR (i, u) = s.val :=
          fun h => hiNot (Finset.mem_filter.mpr ⟨hiA, h⟩)
        exact ⟨(i, s), Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt_r, hnot⟩, rfl⟩, rfl⟩
    rw [hEL_bij, Finset.card_sdiff_of_subset (Finset.filter_subset _ allI), hallI_card, husedI_card]
    exact hsym_cap s
  obtain ⟨c_L, hcL_lt, hcL_row, hcL_col⟩ :=
    konig_edge_coloring E_L k (fun i => (hEL_row_card i).le) hEL_col_le
  have hL_surj : ∀ (i : Fin ell) (j : ℕ), j < k →
      ∃ s : Fin n, (i, s) ∈ E_L ∧ c_L (i, s) = j := by
    intro i j hj
    let rowL := E_L.filter fun p => p.1 = i
    have himg : rowL.image c_L = Finset.range k := by
      apply Finset.eq_of_subset_of_card_le
      · intro x hx
        rcases Finset.mem_image.mp hx with ⟨p, hp, rfl⟩
        exact Finset.mem_range.mpr (hcL_lt p (Finset.mem_filter.mp hp).1)
      · rw [Finset.card_range, Finset.card_image_of_injOn]
        · exact (hEL_row_card i).ge
        · intro p₁ h1 p₂ h2 heq
          exact hcL_row p₁ (Finset.mem_filter.mp h1).1 p₂ (Finset.mem_filter.mp h2).1
            ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm) heq
    have hj_mem : j ∈ rowL.image c_L := by rw [himg]; exact Finset.mem_range.mpr hj
    rcases Finset.mem_image.mp hj_mem with ⟨⟨i', s⟩, hp, hcp⟩
    rcases Finset.mem_filter.mp hp with ⟨hpL, hpi⟩
    dsimp only at hpi; subst hpi
    exact ⟨s, hpL, hcp⟩
  let leftSym : Fin ell → (j : ℕ) → j < k → Fin n := fun i j hj => Classical.choose (hL_surj i j hj)
  have hleft_mem : ∀ i j hj, (i, leftSym i j hj) ∈ E_L :=
    fun i j hj => (Classical.choose_spec (hL_surj i j hj)).1
  have hleft_col : ∀ i j hj, c_L (i, leftSym i j hj) = j :=
    fun i j hj => (Classical.choose_spec (hL_surj i j hj)).2
  have hcell_ell : ∀ c : YoungDiagram.Cell μ, c.val.1 < ell := fun c => hell_eq ▸ cell_fst_lt_colLen μ c
  have hcell_n : ∀ c : YoungDiagram.Cell μ, c.val.2 < n := fun c => hn_eq ▸ cell_snd_lt_rowLen μ c
  let f : YoungDiagram.Cell μ → ℕ := fun c =>
    let i : Fin ell := ⟨c.val.1, hcell_ell c⟩
    if hj : c.val.2 < k then
      (leftSym i c.val.2 hj).val
    else
      have hlt_n : c.val.2 < n := hcell_n c
      fR (i, ⟨c.val.2 - k, by omega⟩)
  refine ⟨f, ?_, ?_, ?_⟩
  · intro c
    dsimp only [f]
    split_ifs with hj
    · exact (Finset.mem_filter.mp (hleft_mem ⟨c.val.1, hcell_ell c⟩ c.val.2 hj)).2.1
    · have hlt_r : c.val.2 < μ.rowLen c.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c.property
      have hlt_n : c.val.2 < n := hcell_n c
      have hmemR : (⟨c.val.1, hcell_ell c⟩, ⟨c.val.2 - k, by omega⟩) ∈ R_edges :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩
      exact hfR_lt _ hmemR
  · intro c₁ c₂ hr hfeq
    dsimp only [f] at hfeq
    set i₁ : Fin ell := ⟨c₁.val.1, hcell_ell c₁⟩
    set i₂ : Fin ell := ⟨c₂.val.1, hcell_ell c₂⟩
    have hi_eq : i₁ = i₂ := Fin.ext hr
    by_cases h1 : c₁.val.2 < k <;> by_cases h2 : c₂.val.2 < k
    · simp only [h1, h2, ↓reduceDIte] at hfeq
      have hs_eq : leftSym i₁ c₁.val.2 h1 = leftSym i₂ c₂.val.2 h2 := Fin.ext hfeq
      have hj_eq : c₁.val.2 = c₂.val.2 := by
        have hc1 := hleft_col i₁ c₁.val.2 h1
        have hc2 := hleft_col i₂ c₂.val.2 h2
        rw [← hc1, ← hc2, hs_eq, hi_eq]
      exact Subtype.ext (Prod.ext hr hj_eq)
    · simp only [h1, h2, ↓reduceDIte] at hfeq
      exfalso
      have hnot := (Finset.mem_filter.mp (hleft_mem i₁ c₁.val.2 h1)).2.2
      have hlt_r2 : c₂.val.2 < μ.rowLen c₂.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c₂.property
      have hlt_n2 : c₂.val.2 < n := hcell_n c₂
      refine hnot ⟨⟨c₂.val.2 - k, by omega⟩, ?_, ?_⟩
      · change (i₁, ⟨c₂.val.2 - k, by omega⟩) ∈ R_edges
        rw [hi_eq]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only [i₂]; omega⟩
      · change fR (i₁, ⟨c₂.val.2 - k, by omega⟩) = (leftSym i₁ c₁.val.2 h1).val
        exact (congrArg (fun r => fR (r, ⟨c₂.val.2 - k, by omega⟩)) hi_eq).trans hfeq.symm
    · simp only [h1, h2, ↓reduceDIte] at hfeq
      exfalso
      have hnot := (Finset.mem_filter.mp (hleft_mem i₂ c₂.val.2 h2)).2.2
      have hlt_r1 : c₁.val.2 < μ.rowLen c₁.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c₁.property
      have hlt_n1 : c₁.val.2 < n := hcell_n c₁
      refine hnot ⟨⟨c₁.val.2 - k, by omega⟩, ?_, ?_⟩
      · change (i₂, ⟨c₁.val.2 - k, by omega⟩) ∈ R_edges
        rw [← hi_eq]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only [i₁]; omega⟩
      · change fR (i₂, ⟨c₁.val.2 - k, by omega⟩) = (leftSym i₂ c₂.val.2 h2).val
        exact (congrArg (fun r => fR (r, ⟨c₁.val.2 - k, by omega⟩)) hi_eq.symm).trans hfeq
    · simp only [h1, h2, ↓reduceDIte] at hfeq
      have hlt_r1 : c₁.val.2 < μ.rowLen c₁.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c₁.property
      have hlt_r2 : c₂.val.2 < μ.rowLen c₂.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c₂.property
      have hlt_n1 : c₁.val.2 < n := hcell_n c₁
      have hlt_n2 : c₂.val.2 < n := hcell_n c₂
      have hm1 : (i₁, ⟨c₁.val.2 - k, by omega⟩) ∈ R_edges :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only [i₁]; omega⟩
      have hm2 : (i₂, ⟨c₂.val.2 - k, by omega⟩) ∈ R_edges :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only [i₂]; omega⟩
      have heq := hfR_row _ hm1 _ hm2 hi_eq hfeq
      have hu : c₁.val.2 - k = c₂.val.2 - k := congrArg (fun x : Fin ell × Fin m => x.2.val) heq
      exact Subtype.ext (Prod.ext hr (by omega))
  · intro c₁ c₂ hc hfeq
    dsimp only [f] at hfeq
    set i₁ : Fin ell := ⟨c₁.val.1, hcell_ell c₁⟩
    set i₂ : Fin ell := ⟨c₂.val.1, hcell_ell c₂⟩
    by_cases h1 : c₁.val.2 < k
    · have h2 : c₂.val.2 < k := hc ▸ h1
      simp only [h1, h2, ↓reduceDIte] at hfeq
      have hs_eq : leftSym i₁ c₁.val.2 h1 = leftSym i₂ c₂.val.2 h2 := Fin.ext hfeq
      have hceq : c_L (i₁, leftSym i₁ c₁.val.2 h1) = c_L (i₂, leftSym i₂ c₂.val.2 h2) := by
        rw [hleft_col i₁ c₁.val.2 h1, hleft_col i₂ c₂.val.2 h2, hc]
      have hpeq := hcL_col _ (hleft_mem i₁ c₁.val.2 h1) _ (hleft_mem i₂ c₂.val.2 h2) hs_eq hceq
      have h1eq : c₁.val.1 = c₂.val.1 := congrArg (fun p : Fin ell × Fin n => p.1.val) hpeq
      exact Subtype.ext (Prod.ext h1eq hc)
    · have h2 : ¬ c₂.val.2 < k := hc ▸ h1
      simp only [h1, h2, ↓reduceDIte] at hfeq
      have hlt_r1 : c₁.val.2 < μ.rowLen c₁.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c₁.property
      have hlt_r2 : c₂.val.2 < μ.rowLen c₂.val.1 := YoungDiagram.mem_iff_lt_rowLen.mp c₂.property
      have hlt_n1 : c₁.val.2 < n := hcell_n c₁
      have hlt_n2 : c₂.val.2 < n := hcell_n c₂
      have hm1 : (i₁, ⟨c₁.val.2 - k, by omega⟩) ∈ R_edges :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only [i₁]; omega⟩
      have hm2 : (i₂, ⟨c₂.val.2 - k, by omega⟩) ∈ R_edges :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only [i₂]; omega⟩
      have hu_eq : (⟨c₁.val.2 - k, by omega⟩ : Fin m) = ⟨c₂.val.2 - k, by omega⟩ :=
        Fin.ext (by dsimp only; omega)
      have heq := hfR_col _ hm1 _ hm2 hu_eq hfeq
      have h1eq : c₁.val.1 = c₂.val.1 := congrArg (fun x : Fin ell × Fin m => x.1.val) heq
      exact Subtype.ext (Prod.ext h1eq hc)

-- ============================================================================
-- SECTION 4: THEOREM A1 — ALL-q HALF-BOUNDED WIDE PARTITION & LATIN TABLEAU
-- ============================================================================

section MainCaseHelpers

/-- Helper: prefix characterization of `{t : Fin p | p < r t.val}` for antitone `r`. -/
private lemma antitone_gt_prefix {p : ℕ} (r : ℕ → ℕ)
    (hanti : ∀ t₁ t₂ : Fin p, t₁.val ≤ t₂.val → r t₂.val ≤ r t₁.val) :
    ∀ t : Fin p, p < r t.val ↔ t.val < (Finset.univ.filter fun t : Fin p => p < r t.val).card := by
  classical
  set Q := Finset.univ.filter fun t : Fin p => p < r t.val
  set q1 := Q.card
  have hq1_le_p : q1 ≤ p := by have := Finset.card_le_univ Q; simpa [q1] using this
  have hQ_eq : Q = Finset.univ.filter fun t : Fin p => t.val < q1 := by
    apply Finset.eq_of_subset_of_card_le
    · intro b hb
      have hsub : (Finset.univ.filter fun a : Fin p => a.val ≤ b.val) ⊆ Q := by
        intro a ha
        have hrb : p < r b.val := (Finset.mem_filter.mp hb).2
        have hle := hanti a b (Finset.mem_filter.mp ha).2
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ a, by omega⟩
      have h1 : (Finset.univ.filter fun a : Fin p => a.val ≤ b.val).card = b.val + 1 := by
        have hbij : (Finset.univ.filter fun a : Fin p => a.val ≤ b.val).card = (Finset.range (b.val + 1)).card := by
          refine Finset.card_bij (fun a _ => a.val) ?_ ?_ ?_
          · intro a ha; rw [Finset.mem_range]; have := (Finset.mem_filter.mp ha).2; omega
          · intro a₁ _ a₂ _ heq; exact Fin.ext heq
          · intro x hx
            rw [Finset.mem_range] at hx
            exact ⟨⟨x, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, rfl⟩
        rw [hbij, Finset.card_range]
      have hle := Finset.card_le_card hsub
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ b, by change b.val < Q.card; omega⟩
    · have hcard_pref : (Finset.univ.filter fun t : Fin p => t.val < q1).card = q1 := by
        have hbij : (Finset.univ.filter fun t : Fin p => t.val < q1).card = (Finset.range q1).card := by
          refine Finset.card_bij (fun t _ => t.val) ?_ ?_ ?_
          · intro t ht; exact Finset.mem_range.mpr (Finset.mem_filter.mp ht).2
          · intro t₁ _ t₂ _ heq; exact Fin.ext heq
          · intro x hx
            rw [Finset.mem_range] at hx
            exact ⟨⟨x, lt_of_lt_of_le hx hq1_le_p⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hx⟩, rfl⟩
        rw [hbij, Finset.card_range]
      rw [hcard_pref]
  intro t
  have hmem : t ∈ Q ↔ t ∈ Finset.univ.filter fun t : Fin p => t.val < q1 := by rw [hQ_eq]
  simpa [Q, q1] using hmem

/-- Step 1: Core binary matrix `A ⊆ Fin p × Fin p` via bipartite Max-Flow Min-Cut and greedy
zero-flip completion, with antitone prefix cut witness `s1, s2 ≤ p`. -/
private lemma step1_core_matrix {p : ℕ} (r_tilde : Fin p → ℕ)
    (hanti : ∀ t₁ t₂ : Fin p, t₁.val ≤ t₂.val → r_tilde t₂ ≤ r_tilde t₁)
    (hle : ∀ t : Fin p, r_tilde t ≤ p) :
    ∃ (A : Finset (Fin p × Fin p)) (s1 s2 : ℕ),
      s1 ≤ p ∧ s2 ≤ p ∧
      (∀ t : Fin p, r_tilde t ≤ (A.filter fun e => e.1 = t).card) ∧
      (∀ u : Fin p, r_tilde u ≤ (A.filter fun e => e.2 = u).card) ∧
      A.card + s1 * s2 ≤
        (∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s1), r_tilde t) +
        (∑ u ∈ Finset.univ.filter (fun u : Fin p => u.val < s2), r_tilde u) := by
  classical
  obtain ⟨A₀, S, T, hvalid, hcut⟩ := bipartite_max_flow_min_cut r_tilde r_tilde (fun _ _ => 1)
  obtain ⟨A, hrowA, hcolA, hcardA⟩ := complete_binary_matrix_degrees r_tilde r_tilde hle hle A₀ hvalid
  have hS_le : S.card ≤ p := by have := Finset.card_le_univ S; simpa using this
  have hT_le : T.card ≤ p := by have := Finset.card_le_univ T; simpa using this
  have hones : ∑ t ∈ S, ∑ _u ∈ T, (1 : ℕ) = S.card * T.card := by simp
  rw [hones] at hcut
  have hS_tot : (∑ t ∈ S, r_tilde t) + (∑ t ∈ Sᶜ, r_tilde t) = ∑ t : Fin p, r_tilde t :=
    Finset.sum_add_sum_compl S r_tilde
  have hT_tot : (∑ u ∈ T, r_tilde u) + (∑ u ∈ Tᶜ, r_tilde u) = ∑ u : Fin p, r_tilde u :=
    Finset.sum_add_sum_compl T r_tilde
  have hprefS := sum_le_prefix_sum_of_antitone r_tilde hanti S
  have hprefT := sum_le_prefix_sum_of_antitone r_tilde hanti T
  refine ⟨A, S.card, T.card, hS_le, hT_le, hrowA, hcolA, ?_⟩
  omega

/-- Step 2: Overflow matchings `M' : Fin p → Finset (Fin k × Fin (m - p))` on `H_full`,
via Max-Flow Min-Cut + Claim 2.1 (`overflow_alpha_q1_e1_core`) + de Werra exact matchings. -/
private lemma step2_overflow_matchings (μ : YoungDiagram) (ell n k m p : ℕ)
    (hell_eq : ell = μ.colLen 0) (hn_eq : n = μ.rowLen 0)
    (hk_eq : k = μ.rowLen (ell - 1)) (hm_eq : m = n - k) (hp_eq : p = μ.rowLen k - k)
    (hdom : Dominates μ μ.transpose)
    (hk_lt_ell : k < ell)
    (hhalf : n ≤ 2 * k) :
    ∃ M' : Fin p → Finset (Fin k × Fin (m - p)),
      (∀ t : Fin p, (M' t).card = (μ.colLen (k + t.val) - k) - p) ∧
      (∀ t : Fin p, IsBipartiteMatching (M' t)) ∧
      (∀ t₁ t₂ : Fin p, t₁ ≠ t₂ → Disjoint (M' t₁) (M' t₂)) ∧
      (∀ t : Fin p, ∀ x ∈ M' t, x.1.val < μ.colLen (k + (p + x.2.val))) := by
  classical
  let h : ℕ → ℕ := fun t => μ.colLen (k + t)
  let r : ℕ → ℕ := fun t => h t - k
  let e : Fin p → ℕ := fun t => r t.val - p
  let q1 := (Finset.univ.filter fun t : Fin p => p < r t.val).card
  have hell_le_n : ell ≤ n := by
    have h1 := hdom 1
    simpa [← hell_eq, ← hn_eq, YoungDiagram.rowLen_transpose] using h1
  have hanti_r : ∀ t₁ t₂ : Fin p, t₁.val ≤ t₂.val → r t₂.val ≤ r t₁.val := fun t₁ t₂ hle =>
    Nat.sub_le_sub_right (colLen_le_of_le μ (by omega)) k
  have hq1_iff : ∀ t : Fin p, p < r t.val ↔ t.val < q1 := antitone_gt_prefix r hanti_r
  by_cases hq1_zero : q1 = 0
  · refine ⟨fun _ => ∅, ?_, fun _ => ⟨fun _ h => absurd h (Finset.notMem_empty _),
      fun _ h => absurd h (Finset.notMem_empty _)⟩,
      fun _ _ _ => Finset.disjoint_empty_left _, fun _ _ h => absurd h (Finset.notMem_empty _)⟩
    intro t
    have hnot : ¬ p < r t.val := by rw [hq1_iff t, hq1_zero]; omega
    change 0 = r t.val - p; omega
  · have hq1_pos : 0 < q1 := Nat.pos_of_ne_zero hq1_zero
    have hq1_le_p : q1 ≤ p := by
      have := Finset.card_le_univ (Finset.univ.filter fun t : Fin p => p < r t.val)
      simpa [q1] using this
    have hp_pos : 0 < p := lt_of_lt_of_le hq1_pos hq1_le_p
    have hp_le_m : p ≤ m := by
      have : μ.rowLen k ≤ n := hn_eq ▸ rowLen_le_of_le μ (Nat.zero_le k)
      omega
    have hh0_lt_ell : h 0 ≤ ell - 1 := by
      have hnot : ¬ (ell - 1, k) ∈ μ := by
        rw [YoungDiagram.mem_iff_lt_rowLen, ← hk_eq]; omega
      rw [YoungDiagram.mem_iff_lt_colLen] at hnot
      change μ.colLen (k + 0) ≤ ell - 1
      rw [Nat.add_zero]; omega
    let e1 : ℕ := e ⟨0, hp_pos⟩
    have hr0_gt_p : p < r 0 := (hq1_iff ⟨0, hp_pos⟩).mpr hq1_pos
    have hpe1_eq : p + e1 = r 0 := by dsimp [e1, e]; omega
    have hr0_le : r 0 ≤ ell - 1 - k := by dsimp [r]; omega
    have hpe1_le : p + e1 ≤ n - k - 1 := by omega
    have hpe1_ell : k + p + e1 + 1 ≤ ell := by
      have hpos_r0 : 0 < h 0 - k := by change 0 < r 0; omega
      have : k + r 0 = h 0 := by dsimp [r]; omega
      omega
    let cH : Fin k → Fin (m - p) → ℕ := fun i u => if i.val < h (p + u.val) then 1 else 0
    obtain ⟨F₀, A_cut, B_cut, hFvalid, hFcut⟩ :=
      bipartite_max_flow_min_cut (fun _ : Fin k => q1) (fun _ : Fin (m - p) => q1) cH
    have hflow_ge : q1 * e1 ≤ flowVal F₀ := by
      set a := A_cutᶜ.card
      set b := B_cutᶜ.card
      have ha_le : a ≤ k := by have := Finset.card_le_univ A_cutᶜ; simpa [a] using this
      have hcut_simp : flowVal F₀ = q1 * (a + b) + ∑ i ∈ A_cut, ∑ u ∈ B_cut, cH i u := by
        rw [hFcut]
        simp only [Finset.sum_const, smul_eq_mul, a, b]
        ring
      by_cases hab : e1 ≤ a + b
      · rw [hcut_simp]
        exact le_trans (Nat.mul_le_mul_left q1 hab) (Nat.le_add_right _ _)
      · push Not at hab
        have hanti_u : ∀ i : Fin k, ∀ u₁ u₂ : Fin (m - p), u₁.val ≤ u₂.val → cH i u₂ ≤ cH i u₁ := by
          intro i u₁ u₂ hle
          dsimp [cH]
          have hh : h (p + u₂.val) ≤ h (p + u₁.val) := colLen_le_of_le μ (by omega)
          split_ifs <;> omega
        have hinner : ∀ i : Fin k,
            ∑ u ∈ Finset.univ.filter (fun u : Fin (m - p) => b ≤ u.val), cH i u ≤
              ∑ u ∈ B_cut, cH i u := fun i => suffix_sum_le_of_antitone (cH i) (hanti_u i) B_cut
        have hinner_eq : ∀ i : Fin k,
            ∑ u ∈ Finset.univ.filter (fun u : Fin (m - p) => b ≤ u.val), cH i u =
              μ.rowLen i.val - (k + p + b) := by
          intro i
          let S_u := (Finset.univ.filter (fun u : Fin (m - p) => b ≤ u.val)).filter
            fun u => i.val < h (p + u.val)
          have hsum_card : (∑ u ∈ Finset.univ.filter (fun u : Fin (m - p) => b ≤ u.val), cH i u) = S_u.card := by
            rw [Finset.card_filter]
          rw [hsum_card]
          have hrow_le_n : μ.rowLen i.val ≤ n := hn_eq ▸ rowLen_le_of_le μ (Nat.zero_le _)
          have hbij : S_u.card = (Finset.range (μ.rowLen i.val - (k + p + b))).card := by
            refine Finset.card_bij (fun u _ => u.val - b) ?_ ?_ ?_
            · intro u hu
              rcases Finset.mem_filter.mp hu with ⟨huB, hlt_h⟩
              have hbu : b ≤ u.val := (Finset.mem_filter.mp huB).2
              have hlt_r : k + (p + u.val) < μ.rowLen i.val := by
                rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]; exact hlt_h
              rw [Finset.mem_range]; omega
            · intro u₁ h1 u₂ h2 heq
              have hb1 : b ≤ u₁.val := (Finset.mem_filter.mp (Finset.mem_filter.mp h1).1).2
              have hb2 : b ≤ u₂.val := (Finset.mem_filter.mp (Finset.mem_filter.mp h2).1).2
              exact Fin.ext (by omega)
            · intro x hx
              rw [Finset.mem_range] at hx
              have hxb : b + x < m - p := by omega
              refine ⟨⟨b + x, hxb⟩, ?_, by dsimp only; omega⟩
              refine Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, ?_⟩
              dsimp only [h]
              rw [← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]; omega
          rw [hbij, Finset.card_range]
        let S_rem : ℕ := ∑ i ∈ Finset.univ.filter (fun i : Fin k => a ≤ i.val), (μ.rowLen i.val - (k + p + b))
        have hSrem_le : S_rem ≤ ∑ i ∈ A_cut, ∑ u ∈ B_cut, cH i u := by
          have hanti_row : ∀ i₁ i₂ : Fin k, i₁.val ≤ i₂.val →
              μ.rowLen i₂.val - (k + p + b) ≤ μ.rowLen i₁.val - (k + p + b) := fun i₁ i₂ hle =>
            Nat.sub_le_sub_right (rowLen_le_of_le μ hle) _
          calc S_rem
              ≤ ∑ i ∈ A_cut, (μ.rowLen i.val - (k + p + b)) :=
                suffix_sum_le_of_antitone (fun i : Fin k => μ.rowLen i.val - (k + p + b)) hanti_row A_cut
            _ = ∑ i ∈ A_cut, ∑ u ∈ Finset.univ.filter (fun u : Fin (m - p) => b ≤ u.val), cH i u :=
                Finset.sum_congr rfl fun i _ => (hinner_eq i).symm
            _ ≤ ∑ i ∈ A_cut, ∑ u ∈ B_cut, cH i u := Finset.sum_le_sum fun i _ => hinner i
        have hdom_k : k * ell ≤ ∑ i : Fin k, μ.rowLen i.val := by
          have hd := hdom k
          have hlhs : ∑ j ∈ Finset.range k, μ.transpose.rowLen j = k * ell := by
            have heq : ∀ j ∈ Finset.range k, μ.transpose.rowLen j = ell := by
              intro j hj
              rw [YoungDiagram.rowLen_transpose]
              apply le_antisymm (hell_eq ▸ colLen_le_of_le μ (Nat.zero_le j))
              have hmem : (ell - 1, j) ∈ μ :=
                YoungDiagram.mem_iff_lt_rowLen.mpr (hk_eq ▸ Finset.mem_range.mp hj)
              have hlt : ell - 1 < μ.colLen j := YoungDiagram.mem_iff_lt_colLen.mp hmem
              omega
            rw [Finset.sum_congr rfl heq, Finset.sum_const, Finset.card_range, smul_eq_mul]
          have hrhs : ∑ i ∈ Finset.range k, μ.rowLen i = ∑ i : Fin k, μ.rowLen i.val :=
            (Fin.sum_univ_eq_sum_range (fun i => μ.rowLen i) k).symm
          rw [hlhs, hrhs] at hd; exact hd
        have hS_int : (k : ℤ) * ((k : ℤ) + (p : ℤ) + (e1 : ℤ) + 1) - (a : ℤ) * (n : ℤ) -
            ((k : ℤ) - (a : ℤ)) * ((k : ℤ) + (p : ℤ) + (b : ℤ)) ≤ (S_rem : ℤ) := by
          let PrefA : Finset (Fin k) := Finset.univ.filter fun i : Fin k => i.val < a
          let SufA : Finset (Fin k) := Finset.univ.filter fun i : Fin k => a ≤ i.val
          have hsplit : ∑ i : Fin k, μ.rowLen i.val = (∑ i ∈ PrefA, μ.rowLen i.val) + ∑ i ∈ SufA, μ.rowLen i.val := by
            have h := (Finset.sum_filter_add_sum_filter_not Finset.univ (fun i : Fin k => i.val < a)
              (fun i : Fin k => μ.rowLen i.val)).symm
            have hsuf_eq : Finset.univ.filter (fun i : Fin k => ¬ i.val < a) = SufA := by
              ext i; simp [SufA]
            rw [hsuf_eq] at h; exact h
          have hPrefA_card : PrefA.card = a := by
            have hbij : PrefA.card = (Finset.range a).card := by
              refine Finset.card_bij (fun i _ => i.val) ?_ ?_ ?_
              · intro i hi; exact Finset.mem_range.mpr (Finset.mem_filter.mp hi).2
              · intro i₁ _ i₂ _ heq; exact Fin.ext heq
              · intro x hx
                rw [Finset.mem_range] at hx
                exact ⟨⟨x, lt_of_lt_of_le hx ha_le⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hx⟩, rfl⟩
            rw [hbij, Finset.card_range]
          have hSufA_card : SufA.card = k - a := by
            have h := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin k)))
              (p := fun i : Fin k => i.val < a)
            have hsuf_eq : Finset.univ.filter (fun i : Fin k => ¬ i.val < a) = SufA := by
              ext i; simp [SufA]
            rw [hsuf_eq] at h
            simp only [Finset.card_univ, Fintype.card_fin] at h
            change PrefA.card + SufA.card = k at h
            omega
          have hPrefA_le : ∑ i ∈ PrefA, μ.rowLen i.val ≤ a * n := by
            calc ∑ i ∈ PrefA, μ.rowLen i.val
                ≤ ∑ _i ∈ PrefA, n := Finset.sum_le_sum fun i _ => hn_eq ▸ rowLen_le_of_le μ (Nat.zero_le _)
              _ = PrefA.card * n := by simp
              _ = a * n := by rw [hPrefA_card]
          have hSrem_lb : (∑ i ∈ SufA, (μ.rowLen i.val : ℤ)) - ((k : ℤ) - (a : ℤ)) * ((k : ℤ) + (p : ℤ) + (b : ℤ)) ≤ (S_rem : ℤ) := by
            have hcast : (S_rem : ℤ) = ∑ i ∈ SufA, ((μ.rowLen i.val - (k + p + b) : ℕ) : ℤ) := by
              simp [S_rem, SufA]
            rw [hcast]
            have hterm : ∑ i ∈ SufA, ((μ.rowLen i.val : ℤ) - ((k : ℤ) + (p : ℤ) + (b : ℤ))) ≤
                ∑ i ∈ SufA, ((μ.rowLen i.val - (k + p + b) : ℕ) : ℤ) :=
              Finset.sum_le_sum fun i _ => by omega
            have hsub_sum : ∑ i ∈ SufA, ((μ.rowLen i.val : ℤ) - ((k : ℤ) + (p : ℤ) + (b : ℤ))) =
                (∑ i ∈ SufA, (μ.rowLen i.val : ℤ)) - (SufA.card : ℤ) * ((k : ℤ) + (p : ℤ) + (b : ℤ)) := by
              rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
            rw [hsub_sum, hSufA_card, Nat.cast_sub ha_le] at hterm
            exact hterm
          have hdom_k_int : (k : ℤ) * ((k : ℤ) + (p : ℤ) + (e1 : ℤ) + 1) ≤ (∑ i : Fin k, (μ.rowLen i.val : ℤ)) := by
            have h1 : k * (k + p + e1 + 1) ≤ ∑ i : Fin k, μ.rowLen i.val :=
              le_trans (Nat.mul_le_mul_left k hpe1_ell) hdom_k
            exact_mod_cast h1
          have hsplit_int : (∑ i : Fin k, (μ.rowLen i.val : ℤ)) =
              (∑ i ∈ PrefA, (μ.rowLen i.val : ℤ)) + ∑ i ∈ SufA, (μ.rowLen i.val : ℤ) := by
            exact_mod_cast hsplit
          have hPrefA_int : (∑ i ∈ PrefA, (μ.rowLen i.val : ℤ)) ≤ (a : ℤ) * (n : ℤ) := by
            exact_mod_cast hPrefA_le
          linarith
        have hcore := overflow_alpha_q1_e1_core (k : ℤ) (n : ℤ) (p : ℤ) (q1 : ℤ) (e1 : ℤ) (a : ℤ) (b : ℤ) (S_rem : ℤ)
          (by exact_mod_cast hhalf) (by omega) (by exact_mod_cast hq1_le_p)
          (by omega) (by omega) (by omega) (by exact_mod_cast hab) hS_int
        have hstrict_nat : q1 * e1 + k < q1 * (a + b) + S_rem := by exact_mod_cast hcore
        rw [hcut_simp]; omega
    let F_all : Finset (Fin k × Fin (m - p)) := Finset.univ.filter fun x => F₀ x.1 x.2 = 1
    have hFall_sub : ∀ x ∈ F_all, x.1.val < h (p + x.2.val) := by
      intro x hx
      have h1 : F₀ x.1 x.2 = 1 := (Finset.mem_filter.mp hx).2
      have hle : F₀ x.1 x.2 ≤ cH x.1 x.2 := hFvalid.1 x.1 x.2
      dsimp [cH] at hle
      by_contra hnot; rw [if_neg hnot] at hle; omega
    have hFall_card : F_all.card = flowVal F₀ := by
      unfold flowVal
      rw [← Fintype.sum_prod_type', Finset.card_filter]
      refine Finset.sum_congr rfl fun x _ => ?_
      have hle : F₀ x.1 x.2 ≤ cH x.1 x.2 := hFvalid.1 x.1 x.2
      have hc1 : cH x.1 x.2 ≤ 1 := by dsimp [cH]; split_ifs <;> omega
      split_ifs <;> omega
    obtain ⟨F, hF_sub, hF_card⟩ :=
      Finset.exists_subset_card_eq (s := F_all) (n := q1 * e1) (by omega)
    have hF_row : ∀ i : Fin k, (F.filter fun x => x.1 = i).card ≤ q1 := by
      intro i
      calc (F.filter fun x => x.1 = i).card
          ≤ (F_all.filter fun x => x.1 = i).card := Finset.card_le_card (Finset.filter_subset_filter _ hF_sub)
        _ = ∑ u : Fin (m - p), F₀ i u := by
            have hbij : (F_all.filter fun x => x.1 = i).card = (Finset.univ.filter fun u : Fin (m - p) => F₀ i u = 1).card := by
              refine Finset.card_bij (fun x _ => x.2) ?_ ?_ ?_
              · intro x hx
                rcases Finset.mem_filter.mp hx with ⟨hxA, hxi⟩
                have h1 := (Finset.mem_filter.mp hxA).2
                rw [hxi] at h1; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1⟩
              · intro x₁ h1 x₂ h2 h2eq
                exact Prod.ext ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm) h2eq
              · intro u hu
                exact ⟨(i, u), Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hu).2⟩, rfl⟩, rfl⟩
            rw [hbij, Finset.card_filter]
            refine Finset.sum_congr rfl fun u _ => ?_
            have hle : F₀ i u ≤ cH i u := hFvalid.1 i u
            have hc1 : cH i u ≤ 1 := by dsimp [cH]; split_ifs <;> omega
            split_ifs <;> omega
        _ ≤ q1 := hFvalid.2.1 i
    have hF_col : ∀ u : Fin (m - p), (F.filter fun x => x.2 = u).card ≤ q1 := by
      intro u
      calc (F.filter fun x => x.2 = u).card
          ≤ (F_all.filter fun x => x.2 = u).card := Finset.card_le_card (Finset.filter_subset_filter _ hF_sub)
        _ = ∑ i : Fin k, F₀ i u := by
            have hbij : (F_all.filter fun x => x.2 = u).card = (Finset.univ.filter fun i : Fin k => F₀ i u = 1).card := by
              refine Finset.card_bij (fun x _ => x.1) ?_ ?_ ?_
              · intro x hx
                rcases Finset.mem_filter.mp hx with ⟨hxA, hxu⟩
                have h1 := (Finset.mem_filter.mp hxA).2
                rw [hxu] at h1; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1⟩
              · intro x₁ h1 x₂ h2 h1eq
                exact Prod.ext h1eq ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)
              · intro i hi
                exact ⟨(i, u), Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hi).2⟩, rfl⟩, rfl⟩
            rw [hbij, Finset.card_filter]
            refine Finset.sum_congr rfl fun i _ => ?_
            have hle : F₀ i u ≤ cH i u := hFvalid.1 i u
            have hc1 : cH i u ≤ 1 := by dsimp [cH]; split_ifs <;> omega
            split_ifs <;> omega
        _ ≤ q1 := hFvalid.2.2 u
    obtain ⟨cF, hcF_prop, hcF_exact⟩ := de_werra_exact_matchings F q1 e1 hq1_pos hF_card hF_row hF_col
    have hpickM : ∀ t : Fin p, ∃ S : Finset (Fin k × Fin (m - p)),
        S ⊆ F.filter (fun x => cF x = t.val) ∧ S.card = e t := by
      intro t
      by_cases ht : t.val < q1
      · have het_le : e t ≤ e1 := Nat.sub_le_sub_right (hanti_r ⟨0, hp_pos⟩ t (Nat.zero_le _)) p
        exact Finset.exists_subset_card_eq (s := F.filter (fun x => cF x = t.val)) (n := e t)
          (by rw [hcF_exact t.val ht]; exact het_le)
      · have het0 : e t = 0 := by
          have hnot : ¬ p < r t.val := by rw [hq1_iff t]; exact ht
          dsimp [e]; omega
        exact ⟨∅, Finset.empty_subset _, by simp [het0]⟩
    choose M' hM'_sub hM'_card using hpickM
    refine ⟨M', hM'_card, ?_, ?_, ?_⟩
    · intro t
      refine ⟨fun x₁ h1 x₂ h2 hrow => ?_, fun x₁ h1 x₂ h2 hcol => ?_⟩
      · have h1' := Finset.mem_filter.mp (hM'_sub t h1)
        have h2' := Finset.mem_filter.mp (hM'_sub t h2)
        exact hcF_prop.2.1 x₁ h1'.1 x₂ h2'.1 hrow (h1'.2.trans h2'.2.symm)
      · have h1' := Finset.mem_filter.mp (hM'_sub t h1)
        have h2' := Finset.mem_filter.mp (hM'_sub t h2)
        exact hcF_prop.2.2 x₁ h1'.1 x₂ h2'.1 hcol (h1'.2.trans h2'.2.symm)
    · intro t₁ t₂ hne
      rw [Finset.disjoint_left]
      intro x hx1 hx2
      have h1 := (Finset.mem_filter.mp (hM'_sub t₁ hx1)).2
      have h2 := (Finset.mem_filter.mp (hM'_sub t₂ hx2)).2
      exact hne (Fin.ext (h1.symm.trans h2))
    · intro t x hx
      exact hFall_sub x (hF_sub (Finset.mem_filter.mp (hM'_sub t hx)).1)

/-- Step 3: Galvin (1995) list-edge-coloring on core `A ⊆ Fin p × Fin p` avoiding `U t ∪ U u`. -/
private lemma step3_galvin_core {k p : ℕ}
    (r : ℕ → ℕ) (U : Fin p → Finset (Fin k)) (A : Finset (Fin p × Fin p))
    (hp_le_k : p ≤ k)
    (hr_pos : ∀ t : Fin p, 1 ≤ r t.val)
    (hr_lt_k : ∀ t : Fin p, r t.val ≤ k - 1)
    (hU_card : ∀ t : Fin p, (U t).card = r t.val - p) :
    ∃ cA : Fin p × Fin p → ℕ,
      (∀ e ∈ A, cA e < k + min (r e.1.val) (r e.2.val)) ∧
      (∀ e ∈ A, ∀ i : Fin k, i ∈ U e.1 → cA e ≠ i.val) ∧
      (∀ e ∈ A, ∀ i : Fin k, i ∈ U e.2 → cA e ≠ i.val) ∧
      (∀ e₁ ∈ A, ∀ e₂ ∈ A, e₁.1 = e₂.1 → cA e₁ = cA e₂ → e₁ = e₂) ∧
      (∀ e₁ ∈ A, ∀ e₂ ∈ A, e₁.2 = e₂.2 → cA e₁ = cA e₂ → e₁ = e₂) := by
  classical
  let L : Fin p × Fin p → Finset ℕ := fun e =>
    (Finset.range (k + min (r e.1.val) (r e.2.val))) \
      ((U e.1).image Fin.val ∪ (U e.2).image Fin.val)
  have hL_ge : ∀ e ∈ A, p ≤ (L e).card := by
    intro ⟨t, u⟩ _
    have hcases := galvin_list_size_gt_p (k : ℤ) (p : ℤ) (r t.val : ℤ) (r u.val : ℤ)
      (by exact_mod_cast hp_le_k) (by exact_mod_cast hr_pos t) (by exact_mod_cast hr_pos u)
      (by have := hr_lt_k t; have := hr_pos t; omega) (by have := hr_lt_k u; have := hr_pos u; omega)
    have hUt_card : ((U t).image Fin.val).card = r t.val - p := by
      rw [Finset.card_image_of_injective _ Fin.val_injective, hU_card t]
    have hUu_card : ((U u).image Fin.val).card = r u.val - p := by
      rw [Finset.card_image_of_injective _ Fin.val_injective, hU_card u]
    have hUt_sub : (U t).image Fin.val ⊆ Finset.range k := fun x hx => by
      rcases Finset.mem_image.mp hx with ⟨i, _, rfl⟩; exact Finset.mem_range.mpr i.isLt
    have hUu_sub : (U u).image Fin.val ⊆ Finset.range k := fun x hx => by
      rcases Finset.mem_image.mp hx with ⟨i, _, rfl⟩; exact Finset.mem_range.mpr i.isLt
    by_cases ht : p < r t.val <;> by_cases hu : p < r u.val
    · let hi := (Finset.range (k + min (r t.val) (r u.val))).filter fun x => k ≤ x
      have hhi_sub : hi ⊆ L (t, u) := by
        intro x hx
        rcases Finset.mem_filter.mp hx with ⟨hxr, hxk⟩
        refine Finset.mem_sdiff.mpr ⟨hxr, fun hmem => ?_⟩
        rcases Finset.mem_union.mp hmem with h1 | h2
        · have := Finset.mem_range.mp (hUt_sub h1); omega
        · have := Finset.mem_range.mp (hUu_sub h2); omega
      have hhi_card : hi.card = min (r t.val) (r u.val) := by
        have hbij : hi.card = (Finset.range (min (r t.val) (r u.val))).card := by
          refine Finset.card_bij (fun x _ => x - k) ?_ ?_ ?_
          · intro x hx
            rcases Finset.mem_filter.mp hx with ⟨hxr, hxk⟩
            rw [Finset.mem_range] at hxr ⊢; omega
          · intro x₁ h1 x₂ h2 heq
            have h1' := (Finset.mem_filter.mp h1).2
            have h2' := (Finset.mem_filter.mp h2).2
            omega
          · intro y hy
            rw [Finset.mem_range] at hy
            exact ⟨k + y, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), by omega⟩, by omega⟩
        rw [hbij, Finset.card_range]
      have hge1 := hcases.1 ⟨by exact_mod_cast ht, by exact_mod_cast hu⟩
      have hle_c := Finset.card_le_card hhi_sub
      omega
    · have hUu_emp : U u = ∅ := Finset.card_eq_zero.mp (by rw [hU_card u]; omega)
      have hsub_rng : (U t).image Fin.val ⊆ Finset.range (k + min (r t.val) (r u.val)) :=
        hUt_sub.trans (Finset.range_mono (Nat.le_add_right _ _))
      have hcardL : (L (t, u)).card = k + min (r t.val) (r u.val) - (r t.val - p) := by
        simp only [L, hUu_emp, Finset.image_empty, Finset.union_empty]
        rw [Finset.card_sdiff_of_subset hsub_rng, Finset.card_range, hUt_card]
      have hge2 := hcases.2.1 ⟨by exact_mod_cast ht, by omega⟩
      have hmin_eq : min (r t.val) (r u.val) = r u.val := min_eq_right (by omega)
      rw [hcardL, hmin_eq]; omega
    · have hUt_emp : U t = ∅ := Finset.card_eq_zero.mp (by rw [hU_card t]; omega)
      have hsub_rng : (U u).image Fin.val ⊆ Finset.range (k + min (r t.val) (r u.val)) :=
        hUu_sub.trans (Finset.range_mono (Nat.le_add_right _ _))
      have hcardL : (L (t, u)).card = k + min (r t.val) (r u.val) - (r u.val - p) := by
        simp only [L, hUt_emp, Finset.image_empty, Finset.empty_union]
        rw [Finset.card_sdiff_of_subset hsub_rng, Finset.card_range, hUu_card]
      have hge3 := hcases.2.2.1 ⟨by omega, by exact_mod_cast hu⟩
      have hmin_eq : min (r t.val) (r u.val) = r t.val := min_eq_left (by omega)
      rw [hcardL, hmin_eq]; omega
    · have hUt_emp : U t = ∅ := Finset.card_eq_zero.mp (by rw [hU_card t]; omega)
      have hUu_emp : U u = ∅ := Finset.card_eq_zero.mp (by rw [hU_card u]; omega)
      have hcardL : (L (t, u)).card = k + min (r t.val) (r u.val) := by
        simp only [L, hUt_emp, hUu_emp, Finset.image_empty, Finset.union_empty, Finset.sdiff_empty,
          Finset.card_range]
      have hge4 := hcases.2.2.2 ⟨by omega, by omega⟩
      rw [hcardL]; omega
  have hrow_A : ∀ t : Fin p, (A.filter fun e => e.1 = t).card ≤ p := by
    intro t
    calc (A.filter fun e => e.1 = t).card
        ≤ (Finset.univ.filter fun e : Fin p × Fin p => e.1 = t).card :=
          Finset.card_le_card (Finset.filter_subset_filter _ (Finset.subset_univ _))
      _ = p := by
          have hbij : (Finset.univ.filter fun e : Fin p × Fin p => e.1 = t).card = (Finset.univ : Finset (Fin p)).card := by
            refine Finset.card_bij (fun e _ => e.2) (fun _ _ => Finset.mem_univ _) ?_ ?_
            · intro e₁ h1 e₂ h2 h2eq
              exact Prod.ext ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm) h2eq
            · intro u _; exact ⟨(t, u), Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩, rfl⟩
          rw [hbij, Finset.card_univ, Fintype.card_fin]
  have hcol_A : ∀ u : Fin p, (A.filter fun e => e.2 = u).card ≤ p := by
    intro u
    calc (A.filter fun e => e.2 = u).card
        ≤ (Finset.univ.filter fun e : Fin p × Fin p => e.2 = u).card :=
          Finset.card_le_card (Finset.filter_subset_filter _ (Finset.subset_univ _))
      _ = p := by
          have hbij : (Finset.univ.filter fun e : Fin p × Fin p => e.2 = u).card = (Finset.univ : Finset (Fin p)).card := by
            refine Finset.card_bij (fun e _ => e.1) (fun _ _ => Finset.mem_univ _) ?_ ?_
            · intro e₁ h1 e₂ h2 h1eq
              exact Prod.ext h1eq ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)
            · intro t _; exact ⟨(t, u), Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩, rfl⟩
          rw [hbij, Finset.card_univ, Fintype.card_fin]
  obtain ⟨cA, hcA_mem, hcA_row, hcA_col⟩ := galvin_list_edge_coloring A p L hrow_A hcol_A hL_ge
  refine ⟨cA, ?_, ?_, ?_, hcA_row, hcA_col⟩
  · intro e he; exact Finset.mem_range.mp (Finset.mem_sdiff.mp (hcA_mem e he)).1
  · intro e he i hi heq
    have hnot := (Finset.mem_sdiff.mp (hcA_mem e he)).2
    exact hnot (Finset.mem_union_left _ (Finset.mem_image.mpr ⟨i, hi, heq.symm⟩))
  · intro e he i hi heq
    have hnot := (Finset.mem_sdiff.mp (hcA_mem e he)).2
    exact hnot (Finset.mem_union_right _ (Finset.mem_image.mpr ⟨i, hi, heq.symm⟩))

/-- Step 4: Exact Red-cell budget `A_card + 2 * ∑ e + k * (ell - k) ≤ |R(μ)|`. -/
private lemma step4_red_budget (μ : YoungDiagram) (ell k p A_card s1 s2 : ℕ)
    (hell_eq : ell = μ.colLen 0) (hk_eq : k = μ.rowLen (ell - 1)) (hp_eq : p = μ.rowLen k - k)
    (hdom : Dominates μ μ.transpose)
    (hk_lt_ell : k < ell)
    (hs1 : s1 ≤ p) (hs2 : s2 ≤ p)
    (hA_bound : A_card + s1 * s2 ≤
      (∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s1), min (μ.colLen (k + t.val) - k) p) +
      (∑ u ∈ Finset.univ.filter (fun u : Fin p => u.val < s2), min (μ.colLen (k + u.val) - k) p)) :
    A_card + 2 * (∑ t : Fin p, ((μ.colLen (k + t.val) - k) - p)) + k * (ell - k) ≤
      (∑ i ∈ Finset.range ell, μ.rowLen i) - k * ell := by
  classical
  let h : ℕ → ℕ := fun t => μ.colLen (k + t)
  let r : ℕ → ℕ := fun t => h t - k
  let r_tilde : Fin p → ℕ := fun t => min (r t.val) p
  let e : Fin p → ℕ := fun t => r t.val - p
  let q1 := (Finset.univ.filter fun t : Fin p => p < r t.val).card
  have hq1_le_p : q1 ≤ p := by
    have := Finset.card_le_univ (Finset.univ.filter fun t : Fin p => p < r t.val)
    simpa [q1] using this
  have hanti_r : ∀ t₁ t₂ : Fin p, t₁.val ≤ t₂.val → r t₂.val ≤ r t₁.val := fun t₁ t₂ hle =>
    Nat.sub_le_sub_right (colLen_le_of_le μ (by omega)) k
  have hq1_iff : ∀ t : Fin p, p < r t.val ↔ t.val < q1 := antitone_gt_prefix r hanti_r
  have hshift : ∀ s : ℕ, s ≤ p →
      (∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s), r_tilde t) +
      (∑ t : Fin p, e t) + (max s q1 - s) * p =
      ∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < max s q1), r t.val := by
    intro s hs
    have he_eq : ∑ t : Fin p, e t = ∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < q1), e t := by
      symm
      refine Finset.sum_subset (Finset.subset_univ _) fun t _ ht => ?_
      have hnot : ¬ p < r t.val := by rw [hq1_iff t]; simpa using ht
      dsimp [e]; omega
    rw [he_eq]
    by_cases hsq : s ≤ q1
    · rw [max_eq_right hsq]
      let P1 := Finset.univ.filter fun t : Fin p => t.val < s
      let P2 := Finset.univ.filter fun t : Fin p => s ≤ t.val ∧ t.val < q1
      let PQ := Finset.univ.filter fun t : Fin p => t.val < q1
      have hPQ_union : PQ = P1 ∪ P2 := by
        ext t; simp only [PQ, P1, P2, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]; omega
      have hdisj : Disjoint P1 P2 := by
        rw [Finset.disjoint_left]; intro t h1 h2
        simp only [P1, P2, Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2; omega
      have hP2_card : P2.card = q1 - s := by
        have hbij : P2.card = (Finset.range (q1 - s)).card := by
          refine Finset.card_bij (fun t _ => t.val - s) ?_ ?_ ?_
          · intro t ht; simp only [P2, Finset.mem_filter, Finset.mem_univ, true_and] at ht
            rw [Finset.mem_range]; omega
          · intro t₁ h1 t₂ h2 heq
            simp only [P2, Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2
            exact Fin.ext (by omega)
          · intro x hx
            rw [Finset.mem_range] at hx
            exact ⟨⟨s + x, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, by dsimp only; omega⟩
        rw [hbij, Finset.card_range]
      have hmul : (q1 - s) * p = ∑ _t ∈ P2, p := by rw [Finset.sum_const, smul_eq_mul, hP2_card]
      change (∑ t ∈ P1, r_tilde t) + (∑ t ∈ PQ, e t) + (q1 - s) * p = ∑ t ∈ PQ, r t.val
      rw [hmul, hPQ_union, Finset.sum_union hdisj, Finset.sum_union hdisj]
      have h1 : (∑ t ∈ P1, r_tilde t) + (∑ t ∈ P1, e t) = ∑ t ∈ P1, r t.val := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun t _ => by dsimp [r_tilde, e]; omega
      have h2 : (∑ t ∈ P2, e t) + (∑ _t ∈ P2, p) = ∑ t ∈ P2, r t.val := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun t ht => ?_
        have hlt : t.val < q1 := (Finset.mem_filter.mp ht).2.2
        have hgt : p < r t.val := (hq1_iff t).mpr hlt
        dsimp [e]; omega
      omega
    · have hqs : q1 ≤ s := Nat.le_of_not_le hsq
      rw [max_eq_left hqs, Nat.sub_self, zero_mul, add_zero]
      let P1 := Finset.univ.filter fun t : Fin p => t.val < q1
      let P2 := Finset.univ.filter fun t : Fin p => q1 ≤ t.val ∧ t.val < s
      let PS := Finset.univ.filter fun t : Fin p => t.val < s
      have hPS_union : PS = P1 ∪ P2 := by
        ext t; simp only [PS, P1, P2, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]; omega
      have hdisj : Disjoint P1 P2 := by
        rw [Finset.disjoint_left]; intro t h1 h2
        simp only [P1, P2, Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2; omega
      change (∑ t ∈ PS, r_tilde t) + ∑ t ∈ P1, e t = ∑ t ∈ PS, r t.val
      rw [hPS_union, Finset.sum_union hdisj, Finset.sum_union hdisj]
      have h1 : (∑ t ∈ P1, r_tilde t) + (∑ t ∈ P1, e t) = ∑ t ∈ P1, r t.val := by
        rw [← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun t _ => by dsimp [r_tilde, e]; omega
      have h2 : ∑ t ∈ P2, r_tilde t = ∑ t ∈ P2, r t.val := by
        refine Finset.sum_congr rfl fun t ht => ?_
        have hge : q1 ≤ t.val := (Finset.mem_filter.mp ht).2.1
        have hnot : ¬ p < r t.val := by rw [hq1_iff t]; omega
        dsimp [r_tilde]; omega
      omega
  set s1' := max s1 q1
  set s2' := max s2 q1
  have hs1'_le : s1' ≤ p := max_le hs1 hq1_le_p
  have hs2'_le : s2' ≤ p := max_le hs2 hq1_le_p
  have hr_sum_eq : ∀ s' : ℕ, s' ≤ p →
      (∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s'), r t.val) + k * ell + k * s' =
        ∑ i ∈ Finset.range ell, min (μ.rowLen i) (k + s') := by
    intro s' hs'
    have hcol_sum : ∑ j ∈ Finset.range (k + s'), μ.colLen j =
        ∑ i ∈ Finset.range ell, min (μ.rowLen i) (k + s') := by
      rw [hell_eq]; exact sum_colLen_eq_sum_min_rowLen μ (k + s')
    rw [← hcol_sum, Finset.sum_range_add]
    have hfirst : ∑ j ∈ Finset.range k, μ.colLen j = k * ell := by
      have heq : ∀ j ∈ Finset.range k, μ.colLen j = ell := by
        intro j hj
        apply le_antisymm (hell_eq ▸ colLen_le_of_le μ (Nat.zero_le j))
        have hmem : (ell - 1, j) ∈ μ := YoungDiagram.mem_iff_lt_rowLen.mpr (hk_eq ▸ Finset.mem_range.mp hj)
        have hlt : ell - 1 < μ.colLen j := YoungDiagram.mem_iff_lt_colLen.mp hmem
        omega
      rw [Finset.sum_congr rfl heq, Finset.sum_const, Finset.card_range, smul_eq_mul]
    have hsecond : (∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s'), r t.val) + k * s' =
        ∑ j ∈ Finset.range s', μ.colLen (k + j) := by
      have hbij : ∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s'), r t.val =
          ∑ j ∈ Finset.range s', r j := by
        refine Finset.sum_bij (fun t _ => t.val) ?_ ?_ ?_ (fun _ _ => rfl)
        · intro t ht; exact Finset.mem_range.mpr (Finset.mem_filter.mp ht).2
        · intro t₁ _ t₂ _ heq; exact Fin.ext heq
        · intro j hj; exact ⟨⟨j, lt_of_lt_of_le (Finset.mem_range.mp hj) hs'⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_range.mp hj⟩, rfl⟩
      rw [hbij]
      have hks : k * s' = ∑ _j ∈ Finset.range s', k := by rw [Finset.sum_const, Finset.card_range, smul_eq_mul, mul_comm]
      rw [hks, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjp : j < p := lt_of_lt_of_le (Finset.mem_range.mp hj) hs'
      have hkj : k + j < μ.rowLen k := by omega
      have hlt_col : k < μ.colLen (k + j) := by
        rw [← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]; exact hkj
      dsimp [r, h]; omega
    omega
  let lam : Fin ell → ℕ := fun i => μ.rowLen i.val
  have hdom_a : (∑ i : Fin ell, min (lam i) (k + s1')) ≤
      ∑ i ∈ Finset.univ.filter (fun i : Fin ell => i.val < k + s1'), lam i := by
    have hd := hdom (k + s1')
    have hlhs : ∑ j ∈ Finset.range (k + s1'), μ.transpose.rowLen j = ∑ i : Fin ell, min (lam i) (k + s1') := by
      simp_rw [YoungDiagram.rowLen_transpose]
      rw [sum_colLen_eq_sum_min_rowLen, ← hell_eq, ← Fin.sum_univ_eq_sum_range]
    have hrhs : ∑ i ∈ Finset.range (k + s1'), μ.rowLen i =
        ∑ i ∈ Finset.univ.filter (fun i : Fin ell => i.val < k + s1'), lam i := by
      have hsub_sum : ∑ i ∈ Finset.range (k + s1'), μ.rowLen i =
          ∑ i ∈ Finset.range (min ell (k + s1')), μ.rowLen i := by
        by_cases hle : k + s1' ≤ ell
        · rw [min_eq_right hle]
        · rw [min_eq_left (Nat.le_of_not_le hle)]
          symm
          refine Finset.sum_subset (Finset.range_mono (Nat.le_of_not_le hle)) fun i _ hi => ?_
          rw [Finset.mem_range] at hi
          exact rowLen_eq_zero_of_ge_colLen μ (hell_eq ▸ Nat.le_of_not_lt hi)
      rw [hsub_sum]
      refine Finset.sum_bij (fun i hi => ⟨i, lt_of_lt_of_le (Finset.mem_range.mp hi) (min_le_left _ _)⟩) ?_ ?_ ?_ (fun _ _ => rfl)
      · intro i hi
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, lt_of_lt_of_le (Finset.mem_range.mp hi) (min_le_right _ _)⟩
      · intro i₁ _ i₂ _ heq; exact congrArg Fin.val heq
      · intro i hi
        exact ⟨i.val, Finset.mem_range.mpr (lt_min i.isLt (Finset.mem_filter.mp hi).2), Fin.ext rfl⟩
    rw [hlhs, hrhs] at hd; exact hd
  have htwo := dominance_two_prefix_bound lam (k + s1') (k + s2') hdom_a
  -- Assemble the integer chain cleanly using named `ℕ` totals (zero `push_cast` sum-expansion mismatch!)
  set S_rt1 : ℕ := ∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s1), r_tilde t
  set S_rt2 : ℕ := ∑ u ∈ Finset.univ.filter (fun u : Fin p => u.val < s2), r_tilde u
  set S_e : ℕ := ∑ t : Fin p, e t
  set S_r1' : ℕ := ∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s1'), r t.val
  set S_r2' : ℕ := ∑ t ∈ Finset.univ.filter (fun t : Fin p => t.val < s2'), r t.val
  set Pa : ℕ := ∑ i ∈ Finset.range ell, min (μ.rowLen i) (k + s1')
  set Pb : ℕ := ∑ i ∈ Finset.range ell, min (μ.rowLen i) (k + s2')
  set tot : ℕ := ∑ i ∈ Finset.range ell, μ.rowLen i
  have hPa_eq : ∑ i : Fin ell, min (lam i) (k + s1') = Pa :=
    Fin.sum_univ_eq_sum_range (fun i => min (μ.rowLen i) (k + s1')) ell
  have hPb_eq : ∑ i : Fin ell, min (lam i) (k + s2') = Pb :=
    Fin.sum_univ_eq_sum_range (fun i => min (μ.rowLen i) (k + s2')) ell
  have htot_eq : ∑ i : Fin ell, lam i = tot :=
    Fin.sum_univ_eq_sum_range (fun i => μ.rowLen i) ell
  have htwo' : Pa + Pb ≤ tot + (k + s1') * (k + s2') := by rwa [hPa_eq, hPb_eq, htot_eq] at htwo
  have hsh1 : S_rt1 + S_e + (s1' - s1) * p = S_r1' := hshift s1 hs1
  have hsh2 : S_rt2 + S_e + (s2' - s2) * p = S_r2' := hshift s2 hs2
  have hrs1 : S_r1' + k * ell + k * s1' = Pa := hr_sum_eq s1' hs1'_le
  have hrs2 : S_r2' + k * ell + k * s2' = Pb := hr_sum_eq s2' hs2'_le
  have htot_ge : k * ell ≤ tot := by
    calc k * ell = ∑ _i ∈ Finset.range ell, k := by rw [Finset.sum_const, Finset.card_range, smul_eq_mul, mul_comm]
      _ ≤ tot := Finset.sum_le_sum fun i hi => hk_eq ▸ rowLen_le_of_le μ (by rw [Finset.mem_range] at hi; omega)
  have hbud := budget_cap_sub_ge (p : ℤ) (q1 : ℤ) (s1 : ℤ) (s2 : ℤ)
    (by exact_mod_cast hs1) (by exact_mod_cast hs2) (by exact_mod_cast hq1_le_p)
  have hcancel := budget_cancellation_step4 (k : ℤ) (ell : ℤ) (s1' : ℤ) (s2' : ℤ)
    (Pa : ℤ) (Pb : ℤ) (tot : ℤ) (by exact_mod_cast htwo')
  have hA_z : (A_card : ℤ) + (s1 : ℤ) * (s2 : ℤ) ≤ (S_rt1 : ℤ) + (S_rt2 : ℤ) := by exact_mod_cast hA_bound
  have hsh1_z : (S_rt1 : ℤ) + (S_e : ℤ) + ((s1' : ℤ) - (s1 : ℤ)) * (p : ℤ) = (S_r1' : ℤ) := by
    have hle : s1 ≤ s1' := le_max_left s1 q1
    zify [hle] at hsh1; exact hsh1
  have hsh2_z : (S_rt2 : ℤ) + (S_e : ℤ) + ((s2' : ℤ) - (s2 : ℤ)) * (p : ℤ) = (S_r2' : ℤ) := by
    have hle : s2 ≤ s2' := le_max_left s2 q1
    zify [hle] at hsh2; exact hsh2
  have hrs1_z : (S_r1' : ℤ) + (k : ℤ) * (ell : ℤ) + (k : ℤ) * (s1' : ℤ) = (Pa : ℤ) := by exact_mod_cast hrs1
  have hrs2_z : (S_r2' : ℤ) + (k : ℤ) * (ell : ℤ) + (k : ℤ) * (s2' : ℤ) = (Pb : ℤ) := by exact_mod_cast hrs2
  have hmax1 : max (s1 : ℤ) (q1 : ℤ) = (s1' : ℤ) := by exact_mod_cast rfl
  have hmax2 : max (s2 : ℤ) (q1 : ℤ) = (s2' : ℤ) := by exact_mod_cast rfl
  dsimp only at hbud
  rw [hmax1, hmax2] at hbud
  have hgoal_z : (A_card : ℤ) + 2 * (S_e : ℤ) + (k : ℤ) * ((ell : ℤ) - (k : ℤ)) ≤ (tot : ℤ) - (k : ℤ) * (ell : ℤ) := by
    linarith
  have hkle : k ≤ ell := le_of_lt hk_lt_ell
  change A_card + 2 * S_e + k * (ell - k) ≤ tot - k * ell
  zify [hkle, htot_ge]
  exact hgoal_z

/-- Steps 1–3 Red Set Assembly (Exact Literal Text Orientation):
Produces `Z_edges ⊆ R_edges` and `redSym : Fin ell × Fin m → ℕ` satisfying all Red validity,
collision-freedom, degree, and cardinality invariants. -/
private lemma assemble_red_set (μ : YoungDiagram) (ell n k m p : ℕ)
    (hell_eq : ell = μ.colLen 0) (hn_eq : n = μ.rowLen 0)
    (hk_eq : k = μ.rowLen (ell - 1)) (hm_eq : m = n - k) (hp_eq : p = μ.rowLen k - k)
    (hdom : Dominates μ μ.transpose)
    (hk_lt_ell : k < ell) (hhalf : n ≤ 2 * k) :
    let R_edges : Finset (Fin ell × Fin m) :=
      Finset.univ.filter fun e => k + e.2.val < μ.rowLen e.1.val
    ∃ (Z_edges : Finset (Fin ell × Fin m)) (redSym : Fin ell × Fin m → ℕ),
      Z_edges ⊆ R_edges ∧
      Z_edges.card + k * (ell - k) ≤ R_edges.card ∧
      (∀ z ∈ Z_edges, k ≤ redSym z ∧ redSym z < μ.rowLen z.1.val) ∧
      (∀ z₁ ∈ Z_edges, ∀ z₂ ∈ Z_edges, z₁.1 = z₂.1 → redSym z₁ = redSym z₂ → z₁ = z₂) ∧
      (∀ z₁ ∈ Z_edges, ∀ z₂ ∈ Z_edges, z₁.2 = z₂.2 → redSym z₁ = redSym z₂ → z₁ = z₂) ∧
      (∀ u : Fin p, μ.colLen (k + u.val) - k ≤ (Z_edges.filter fun z => z.2.val = u.val).card) ∧
      (∀ t : Fin p, μ.colLen (k + t.val) - k ≤ (Z_edges.filter fun z => redSym z = k + t.val).card) := by
  classical
  intro R_edges
  let h : ℕ → ℕ := fun t => μ.colLen (k + t)
  let r : ℕ → ℕ := fun t => h t - k
  let r_tilde : Fin p → ℕ := fun t => min (r t.val) p
  let e : Fin p → ℕ := fun t => r t.val - p
  have hell_le_n : ell ≤ n := by
    have h1 := hdom 1
    simpa [← hell_eq, ← hn_eq, YoungDiagram.rowLen_transpose] using h1
  have hm_le_k : m ≤ k := by omega
  have hp_le_m : p ≤ m := by
    have : μ.rowLen k ≤ n := hn_eq ▸ rowLen_le_of_le μ (Nat.zero_le k)
    omega
  have hp_le_k : p ≤ k := le_trans hp_le_m hm_le_k
  have hh0_le : h 0 ≤ ell - 1 := by
    have hnot : ¬ (ell - 1, k) ∈ μ := by rw [YoungDiagram.mem_iff_lt_rowLen, ← hk_eq]; omega
    rw [YoungDiagram.mem_iff_lt_colLen] at hnot
    change μ.colLen (k + 0) ≤ ell - 1; rw [Nat.add_zero]; omega
  have hr_pos : ∀ t : Fin p, 1 ≤ r t.val := by
    intro t
    have hmem : (k, k + t.val) ∈ μ := YoungDiagram.mem_iff_lt_rowLen.mpr (by omega)
    have hlt : k < h t.val := YoungDiagram.mem_iff_lt_colLen.mp hmem
    dsimp [r]; omega
  have hr_lt_k : ∀ t : Fin p, r t.val ≤ k - 1 := by
    intro t
    have hle : h t.val ≤ h 0 := colLen_le_of_le μ (by omega)
    dsimp [r]; omega
  have hh_eq_kr : ∀ t : Fin p, h t.val = k + r t.val := by
    intro t; have := hr_pos t; dsimp [r] at this ⊢; omega
  -- Step 1
  have hanti_rt : ∀ t₁ t₂ : Fin p, t₁.val ≤ t₂.val → r_tilde t₂ ≤ r_tilde t₁ := fun t₁ t₂ hle =>
    min_le_min_right p (Nat.sub_le_sub_right (colLen_le_of_le μ (by omega)) k)
  obtain ⟨A, s1, s2, hs1, hs2, hA_row, hA_col, hA_card⟩ :=
    step1_core_matrix r_tilde hanti_rt (fun t => min_le_right _ _)
  -- Step 2
  obtain ⟨M', hM'_card, hM'_match, hM'_disj, hM'_Hfull⟩ :=
    step2_overflow_matchings μ ell n k m p hell_eq hn_eq hk_eq hm_eq hp_eq hdom hk_lt_ell hhalf
  let U : Fin p → Finset (Fin k) := fun t => (M' t).image Prod.fst
  have hU_card : ∀ t : Fin p, (U t).card = e t := fun t => by
    rw [Finset.card_image_of_injOn (fun x₁ h1 x₂ h2 h1eq => (hM'_match t).1 x₁ h1 x₂ h2 h1eq), hM'_card t]
  -- Step 3
  obtain ⟨cA, hcA_lt, hcA_notUt, hcA_notUu, hcA_row, hcA_col⟩ :=
    step3_galvin_core r U A hp_le_k hr_pos hr_lt_k hU_card
  -- Assemble `ZA`, `ZB`, `ZC`
  let mkCellA : (x : Fin p × Fin p) → x ∈ A → Fin ell × Fin m := fun x hx =>
    have hlt_ell : cA x < ell := by
      have h1 := hcA_lt x hx
      have h2 : min (r x.1.val) (r x.2.val) ≤ r x.2.val := min_le_right _ _
      have h3 := hh_eq_kr x.2
      have h4 : h x.2.val ≤ ell := hell_eq ▸ colLen_le_of_le μ (Nat.zero_le _)
      omega
    (⟨cA x, hlt_ell⟩, ⟨x.2.val, lt_of_lt_of_le x.2.isLt hp_le_m⟩)
  let ZA : Finset (Fin ell × Fin m) := A.attach.image fun x => mkCellA x.1 x.2
  let ZB : Finset (Fin ell × Fin m) :=
    Finset.univ.biUnion fun t : Fin p => (M' t).image fun x =>
      (⟨x.1.val, lt_trans x.1.isLt hk_lt_ell⟩, ⟨p + x.2.val, by omega⟩)
  let ZC : Finset (Fin ell × Fin m) :=
    Finset.univ.biUnion fun t : Fin p => (M' t).image fun x =>
      (⟨x.1.val, lt_trans x.1.isLt hk_lt_ell⟩, ⟨t.val, lt_of_lt_of_le t.isLt hp_le_m⟩)
  have hZA_card : ZA.card = A.card := by
    have hinj : Function.Injective (fun x : {x // x ∈ A} => mkCellA x.1 x.2) := by
      intro ⟨x₁, h1⟩ ⟨x₂, h2⟩ hEq
      have hfst : cA x₁ = cA x₂ := congrArg (fun z : Fin ell × Fin m => z.1.val) hEq
      have hsnd : x₁.2 = x₂.2 := Fin.ext (congrArg (fun z : Fin ell × Fin m => z.2.val) hEq)
      exact Subtype.ext (hcA_col x₁ h1 x₂ h2 hsnd hfst)
    rw [Finset.card_image_of_injective _ hinj, Finset.card_attach]
  have hZB_card : ZB.card = ∑ t : Fin p, e t := by
    rw [Finset.card_biUnion]
    · refine Finset.sum_congr rfl fun t _ => ?_
      have hinj : Function.Injective (fun x : Fin k × Fin (m - p) =>
          ((⟨x.1.val, lt_trans x.1.isLt hk_lt_ell⟩ : Fin ell), (⟨p + x.2.val, by omega⟩ : Fin m))) := by
        intro x₁ x₂ hEq
        have h1 : x₁.1 = x₂.1 := Fin.ext (congrArg (fun z : Fin ell × Fin m => z.1.val) hEq)
        have h2 : x₁.2 = x₂.2 := Fin.ext (by have := congrArg (fun z : Fin ell × Fin m => z.2.val) hEq; dsimp only at this; omega)
        exact Prod.ext h1 h2
      rw [Finset.card_image_of_injective _ hinj, hM'_card t]
    · intro t₁ _ t₂ _ hne
      dsimp only [Function.onFun]; rw [Finset.disjoint_left]
      intro z hz1 hz2
      rcases Finset.mem_image.mp hz1 with ⟨x₁, hx1, rfl⟩
      rcases Finset.mem_image.mp hz2 with ⟨x₂, hx2, hEq⟩
      have h1 : x₁.1 = x₂.1 := Fin.ext (congrArg (fun w : Fin ell × Fin m => w.1.val) hEq).symm
      have h2 : x₁.2 = x₂.2 := Fin.ext (by have := congrArg (fun w : Fin ell × Fin m => w.2.val) hEq; dsimp only at this; omega)
      exact Finset.disjoint_left.mp (hM'_disj t₁ t₂ hne) hx1 (Prod.ext h1 h2 ▸ hx2)
  have hZC_card : ZC.card = ∑ t : Fin p, e t := by
    rw [Finset.card_biUnion]
    · refine Finset.sum_congr rfl fun t _ => ?_
      have hinj : Set.InjOn (fun x : Fin k × Fin (m - p) =>
          ((⟨x.1.val, lt_trans x.1.isLt hk_lt_ell⟩ : Fin ell), (⟨t.val, lt_of_lt_of_le t.isLt hp_le_m⟩ : Fin m))) (M' t) := by
        intro x₁ h1 x₂ h2 hEq
        exact (hM'_match t).1 x₁ h1 x₂ h2 (Fin.ext (congrArg (fun z : Fin ell × Fin m => z.1.val) hEq))
      rw [Finset.card_image_of_injOn hinj, hM'_card t]
    · intro t₁ _ t₂ _ hne
      dsimp only [Function.onFun]; rw [Finset.disjoint_left]
      intro z hz1 hz2
      rcases Finset.mem_image.mp hz1 with ⟨_, _, rfl⟩
      rcases Finset.mem_image.mp hz2 with ⟨_, _, hEq⟩
      exact hne (Fin.ext (congrArg (fun w : Fin ell × Fin m => w.2.val) hEq).symm)
  have hdisj_AB : Disjoint ZA ZB := by
    rw [Finset.disjoint_left]; intro z hzA hzB
    rcases Finset.mem_image.mp hzA with ⟨⟨x, hx⟩, _, rfl⟩
    rcases Finset.mem_biUnion.mp hzB with ⟨t, _, hzt⟩
    rcases Finset.mem_image.mp hzt with ⟨y, _, hEq⟩
    have hsnd := congrArg (fun w : Fin ell × Fin m => w.2.val) hEq
    dsimp only [mkCellA] at hsnd; omega
  have hdisj_CB : Disjoint ZC ZB := by
    rw [Finset.disjoint_left]; intro z hzC hzB
    rcases Finset.mem_biUnion.mp hzC with ⟨t₁, _, hz1⟩
    rcases Finset.mem_image.mp hz1 with ⟨_, _, rfl⟩
    rcases Finset.mem_biUnion.mp hzB with ⟨t₂, _, hz2⟩
    rcases Finset.mem_image.mp hz2 with ⟨_, _, hEq⟩
    have hsnd := congrArg (fun w : Fin ell × Fin m => w.2.val) hEq
    dsimp only at hsnd; omega
  have hdisj_AC : Disjoint ZA ZC := by
    rw [Finset.disjoint_left]; intro z hzA hzC
    rcases Finset.mem_image.mp hzA with ⟨⟨x, hx⟩, _, rfl⟩
    rcases Finset.mem_biUnion.mp hzC with ⟨t, _, hzt⟩
    rcases Finset.mem_image.mp hzt with ⟨y, hy, hEq⟩
    have hfst : y.1.val = cA x := congrArg (fun w : Fin ell × Fin m => w.1.val) hEq
    have hsnd : t = x.2 := Fin.ext (congrArg (fun w : Fin ell × Fin m => w.2.val) hEq)
    subst hsnd
    exact hcA_notUu x hx y.1 (Finset.mem_image.mpr ⟨y, hy, rfl⟩) hfst.symm
  let Z_edges : Finset (Fin ell × Fin m) := (ZA ∪ ZB) ∪ ZC
  have hZ_card : Z_edges.card = A.card + 2 * ∑ t : Fin p, e t := by
    rw [Finset.card_union_of_disjoint (Finset.disjoint_union_left.mpr ⟨hdisj_AC, hdisj_CB.symm⟩),
      Finset.card_union_of_disjoint hdisj_AB, hZA_card, hZB_card, hZC_card]
    omega
  have hZ_sub_R : Z_edges ⊆ R_edges := by
    intro z hz
    rcases Finset.mem_union.mp hz with hzAB | hzC
    · rcases Finset.mem_union.mp hzAB with hzA | hzB
      · rcases Finset.mem_image.mp hzA with ⟨⟨x, hx⟩, _, rfl⟩
        refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
        dsimp only [mkCellA]
        rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]
        have h1 := hcA_lt x hx; have h2 := min_le_right (r x.1.val) (r x.2.val); have h3 := hh_eq_kr x.2
        change cA x < h x.2.val; omega
      · rcases Finset.mem_biUnion.mp hzB with ⟨t, _, hzt⟩
        rcases Finset.mem_image.mp hzt with ⟨y, hy, rfl⟩
        refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
        dsimp only
        rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]
        exact hM'_Hfull t y hy
    · rcases Finset.mem_biUnion.mp hzC with ⟨t, _, hzt⟩
      rcases Finset.mem_image.mp hzt with ⟨y, hy, rfl⟩
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      dsimp only
      rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]
      have h1 := y.1.isLt; have h2 := hr_pos t; have h3 := hh_eq_kr t
      change y.1.val < h t.val; omega
  -- Red symbol map `redSym`
  have hZA_wit : ∀ z ∈ ZA, ∃ x : Fin p × Fin p, x ∈ A ∧ z.1.val = cA x ∧ z.2.val = x.2.val := by
    intro z hz; rcases Finset.mem_image.mp hz with ⟨⟨x, hx⟩, _, rfl⟩; exact ⟨x, hx, rfl, rfl⟩
  have hZB_wit : ∀ z ∈ ZB, ∃ t : Fin p, ∃ y : Fin k × Fin (m - p),
      y ∈ M' t ∧ z.1.val = y.1.val ∧ z.2.val = p + y.2.val := by
    intro z hz; rcases Finset.mem_biUnion.mp hz with ⟨t, _, hzt⟩
    rcases Finset.mem_image.mp hzt with ⟨y, hy, rfl⟩; exact ⟨t, y, hy, rfl, rfl⟩
  have hZC_wit : ∀ z ∈ ZC, ∃ t : Fin p, ∃ y : Fin k × Fin (m - p),
      y ∈ M' t ∧ z.1.val = y.1.val ∧ z.2.val = t.val := by
    intro z hz; rcases Finset.mem_biUnion.mp hz with ⟨t, _, hzt⟩
    rcases Finset.mem_image.mp hzt with ⟨y, hy, rfl⟩; exact ⟨t, y, hy, rfl, rfl⟩
  let redSym : Fin ell × Fin m → ℕ := fun z =>
    if hA : z ∈ ZA then k + (Classical.choose (hZA_wit z hA)).1.val
    else if hB : z ∈ ZB then k + (Classical.choose (hZB_wit z hB)).val
    else if hC : z ∈ ZC then k + p + (Classical.choose (Classical.choose_spec (hZC_wit z hC))).2.val
    else k
  have hredA_eq : ∀ (x : Fin p × Fin p) (hx : x ∈ A),
      redSym (mkCellA x hx) = k + x.1.val := by
    intro x hx
    have hmem : mkCellA x hx ∈ ZA := Finset.mem_image.mpr ⟨⟨x, hx⟩, Finset.mem_attach _ _, rfl⟩
    simp only [redSym, dif_pos hmem]
    obtain ⟨hx', h1, h2⟩ := Classical.choose_spec (hZA_wit _ hmem)
    dsimp only [mkCellA] at h1 h2
    have hxeq : Classical.choose (hZA_wit _ hmem) = x :=
      hcA_col _ hx' x hx (Fin.ext h2.symm) h1.symm
    rw [hxeq]
  have hredB_eq : ∀ (t : Fin p) (y : Fin k × Fin (m - p)) (hy : y ∈ M' t),
      redSym (⟨y.1.val, lt_trans y.1.isLt hk_lt_ell⟩, ⟨p + y.2.val, by omega⟩) = k + t.val := by
    intro t y hy
    set z : Fin ell × Fin m := (⟨y.1.val, lt_trans y.1.isLt hk_lt_ell⟩, ⟨p + y.2.val, by omega⟩)
    have hmemB : z ∈ ZB := Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ t, Finset.mem_image.mpr ⟨y, hy, rfl⟩⟩
    have hnotA : z ∉ ZA := Finset.disjoint_right.mp hdisj_AB hmemB
    simp only [redSym, dif_neg hnotA, dif_pos hmemB]
    obtain ⟨y', hy', h1, h2⟩ := Classical.choose_spec (hZB_wit z hmemB)
    have hyeq : y' = y := Prod.ext (Fin.ext h1.symm) (Fin.ext (by dsimp only [z] at h2; omega))
    have hteq : Classical.choose (hZB_wit z hmemB) = t := by
      by_contra hne
      exact Finset.disjoint_left.mp (hM'_disj _ t hne) hy' (hyeq ▸ hy)
    rw [hteq]
  have hredC_eq : ∀ (t : Fin p) (y : Fin k × Fin (m - p)) (hy : y ∈ M' t),
      redSym (⟨y.1.val, lt_trans y.1.isLt hk_lt_ell⟩, ⟨t.val, lt_of_lt_of_le t.isLt hp_le_m⟩) = k + p + y.2.val := by
    intro t y hy
    set z : Fin ell × Fin m := (⟨y.1.val, lt_trans y.1.isLt hk_lt_ell⟩, ⟨t.val, lt_of_lt_of_le t.isLt hp_le_m⟩)
    have hmemC : z ∈ ZC := Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ t, Finset.mem_image.mpr ⟨y, hy, rfl⟩⟩
    have hnotA : z ∉ ZA := Finset.disjoint_right.mp hdisj_AC hmemC
    have hnotB : z ∉ ZB := Finset.disjoint_left.mp hdisj_CB hmemC
    simp only [redSym, dif_neg hnotA, dif_neg hnotB, dif_pos hmemC]
    obtain ⟨hy', h1, h2⟩ := Classical.choose_spec (Classical.choose_spec (hZC_wit z hmemC))
    have hteq : Classical.choose (hZC_wit z hmemC) = t := Fin.ext h2.symm
    have hy'_in_t : Classical.choose (Classical.choose_spec (hZC_wit z hmemC)) ∈ M' t := hteq ▸ hy'
    have hyeq : Classical.choose (Classical.choose_spec (hZC_wit z hmemC)) = y :=
      (hM'_match t).1 _ hy'_in_t y hy (Fin.ext h1.symm)
    rw [hyeq]
  -- Budget bound `Z_edges.card + k * (ell - k) ≤ R_edges.card`
  have hR_card : R_edges.card = (∑ i ∈ Finset.range ell, μ.rowLen i) - k * ell := by
    have hpart : R_edges = Finset.univ.biUnion fun i : Fin ell => R_edges.filter fun e => e.1 = i := by
      ext e; simp
    rw [hpart, Finset.card_biUnion]
    · have hrow_c : ∀ i : Fin ell, (R_edges.filter fun e => e.1 = i).card = μ.rowLen i.val - k := by
        intro i
        have hbij : (R_edges.filter fun e => e.1 = i).card = (Finset.range (μ.rowLen i.val - k)).card := by
          refine Finset.card_bij (fun e _ => e.2.val) ?_ ?_ ?_
          · intro e he
            rcases Finset.mem_filter.mp he with ⟨heR, hei⟩
            have hlt : k + e.2.val < μ.rowLen e.1.val := (Finset.mem_filter.mp heR).2
            rw [hei] at hlt
            rw [Finset.mem_range]; omega
          · intro e₁ h1 e₂ h2 h2eq
            exact Prod.ext ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm) (Fin.ext h2eq)
          · intro x hx
            rw [Finset.mem_range] at hx
            have hxm : x < m := by have : μ.rowLen i.val ≤ n := hn_eq ▸ rowLen_le_of_le μ (Nat.zero_le _); omega
            exact ⟨(i, ⟨x, hxm⟩), Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, by dsimp only; omega⟩, rfl⟩, rfl⟩
        rw [hbij, Finset.card_range]
      simp_rw [hrow_c]
      have hadd : (∑ i : Fin ell, (μ.rowLen i.val - k)) + k * ell = ∑ i ∈ Finset.range ell, μ.rowLen i := by
        have hkell : k * ell = ∑ _i : Fin ell, k := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_comm]
        rw [hkell, ← Finset.sum_add_distrib, ← Fin.sum_univ_eq_sum_range]
        exact Finset.sum_congr rfl fun i _ => Nat.sub_add_cancel (hk_eq ▸ rowLen_le_of_le μ (by omega))
      omega
    · intro i₁ _ i₂ _ hne
      dsimp only [Function.onFun]; rw [Finset.disjoint_left]
      intro e h1 h2; exact hne ((Finset.mem_filter.mp h1).2.symm.trans (Finset.mem_filter.mp h2).2)
  have hbudget : Z_edges.card + k * (ell - k) ≤ R_edges.card := by
    rw [hZ_card, hR_card]
    exact step4_red_budget μ ell k p A.card s1 s2 hell_eq hk_eq hp_eq hdom hk_lt_ell hs1 hs2 hA_card
  refine ⟨Z_edges, redSym, hZ_sub_R, hbudget, ?_, ?_, ?_, ?_, ?_⟩
  · -- Bounds `k ≤ redSym z < μ.rowLen z.1`
    intro z hz
    rcases Finset.mem_union.mp hz with hzAB | hzC
    · rcases Finset.mem_union.mp hzAB with hzA | hzB
      · rcases Finset.mem_image.mp hzA with ⟨⟨x, hx⟩, _, rfl⟩
        rw [hredA_eq x hx]
        refine ⟨Nat.le_add_right _ _, ?_⟩
        dsimp only [mkCellA]
        rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]
        have h1 := hcA_lt x hx; have h2 := min_le_left (r x.1.val) (r x.2.val); have h3 := hh_eq_kr x.1
        change cA x < h x.1.val; omega
      · rcases Finset.mem_biUnion.mp hzB with ⟨t, _, hzt⟩
        rcases Finset.mem_image.mp hzt with ⟨y, hy, rfl⟩
        rw [hredB_eq t y hy]
        refine ⟨Nat.le_add_right _ _, ?_⟩
        dsimp only
        rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]
        have h1 := y.1.isLt; have h2 := hr_pos t; have h3 := hh_eq_kr t
        change y.1.val < h t.val; omega
    · rcases Finset.mem_biUnion.mp hzC with ⟨t, _, hzt⟩
      rcases Finset.mem_image.mp hzt with ⟨y, hy, rfl⟩
      rw [hredC_eq t y hy]
      refine ⟨by omega, ?_⟩
      dsimp only
      rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]
      have := hM'_Hfull t y hy
      change y.1.val < μ.colLen (k + p + y.2.val)
      simpa [Nat.add_assoc] using this
  · -- Row-injectivity on `Z_edges`
    intro z₁ hz1 z₂ hz2 hr hseq
    rcases Finset.mem_union.mp hz1 with h1AB | h1C <;> rcases Finset.mem_union.mp hz2 with h2AB | h2C
    · rcases Finset.mem_union.mp h1AB with h1A | h1B <;> rcases Finset.mem_union.mp h2AB with h2A | h2B
      · rcases Finset.mem_image.mp h1A with ⟨⟨x₁, hx1⟩, _, rfl⟩
        rcases Finset.mem_image.mp h2A with ⟨⟨x₂, hx2⟩, _, rfl⟩
        rw [hredA_eq x₁ hx1, hredA_eq x₂ hx2] at hseq
        have ht : x₁.1 = x₂.1 := Fin.ext (by omega)
        have hca : cA x₁ = cA x₂ := congrArg (Fin.val (n := ell)) hr
        have hx : x₁ = x₂ := hcA_row x₁ hx1 x₂ hx2 ht hca
        subst hx; rfl
      · rcases Finset.mem_image.mp h1A with ⟨⟨x₁, hx1⟩, _, rfl⟩
        rcases Finset.mem_biUnion.mp h2B with ⟨t₂, _, hz2'⟩
        rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
        rw [hredA_eq x₁ hx1, hredB_eq t₂ y₂ hy2] at hseq
        have ht : t₂ = x₁.1 := Fin.ext (by omega)
        subst ht
        have hca : cA x₁ = y₂.1.val := congrArg (Fin.val (n := ell)) hr
        exact absurd hca (hcA_notUt x₁ hx1 y₂.1 (Finset.mem_image.mpr ⟨y₂, hy2, rfl⟩))
      · rcases Finset.mem_biUnion.mp h1B with ⟨t₁, _, hz1'⟩
        rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
        rcases Finset.mem_image.mp h2A with ⟨⟨x₂, hx2⟩, _, rfl⟩
        rw [hredB_eq t₁ y₁ hy1, hredA_eq x₂ hx2] at hseq
        have ht : t₁ = x₂.1 := Fin.ext (by omega)
        subst ht
        have hca : cA x₂ = y₁.1.val := (congrArg (Fin.val (n := ell)) hr).symm
        exact absurd hca (hcA_notUt x₂ hx2 y₁.1 (Finset.mem_image.mpr ⟨y₁, hy1, rfl⟩))
      · rcases Finset.mem_biUnion.mp h1B with ⟨t₁, _, hz1'⟩
        rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
        rcases Finset.mem_biUnion.mp h2B with ⟨t₂, _, hz2'⟩
        rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
        rw [hredB_eq t₁ y₁ hy1, hredB_eq t₂ y₂ hy2] at hseq
        have ht : t₁ = t₂ := Fin.ext (by omega)
        subst ht
        have hy : y₁ = y₂ := (hM'_match t₁).1 y₁ hy1 y₂ hy2 (Fin.ext (congrArg (Fin.val (n := ell)) hr))
        subst hy; rfl
    · rcases Finset.mem_biUnion.mp h2C with ⟨t₂, _, hz2'⟩
      rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
      rw [hredC_eq t₂ y₂ hy2] at hseq
      rcases Finset.mem_union.mp h1AB with h1A | h1B
      · rcases Finset.mem_image.mp h1A with ⟨⟨x₁, hx1⟩, _, rfl⟩
        rw [hredA_eq x₁ hx1] at hseq; omega
      · rcases Finset.mem_biUnion.mp h1B with ⟨t₁, _, hz1'⟩
        rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
        rw [hredB_eq t₁ y₁ hy1] at hseq; omega
    · rcases Finset.mem_biUnion.mp h1C with ⟨t₁, _, hz1'⟩
      rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
      rw [hredC_eq t₁ y₁ hy1] at hseq
      rcases Finset.mem_union.mp h2AB with h2A | h2B
      · rcases Finset.mem_image.mp h2A with ⟨⟨x₂, hx2⟩, _, rfl⟩
        rw [hredA_eq x₂ hx2] at hseq; omega
      · rcases Finset.mem_biUnion.mp h2B with ⟨t₂, _, hz2'⟩
        rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
        rw [hredB_eq t₂ y₂ hy2] at hseq; omega
    · rcases Finset.mem_biUnion.mp h1C with ⟨t₁, _, hz1'⟩
      rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
      rcases Finset.mem_biUnion.mp h2C with ⟨t₂, _, hz2'⟩
      rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
      rw [hredC_eq t₁ y₁ hy1, hredC_eq t₂ y₂ hy2] at hseq
      have hy1eq : y₁.1 = y₂.1 := Fin.ext (congrArg (Fin.val (n := ell)) hr)
      have hy : y₁ = y₂ := Prod.ext hy1eq (Fin.ext (by omega))
      have ht : t₁ = t₂ := by
        by_contra hne
        exact Finset.disjoint_left.mp (hM'_disj t₁ t₂ hne) hy1 (hy ▸ hy2)
      subst hy; subst ht; rfl
  · -- Column-injectivity on `Z_edges`
    intro z₁ hz1 z₂ hz2 hc hseq
    rcases Finset.mem_union.mp hz1 with h1AB | h1C <;> rcases Finset.mem_union.mp hz2 with h2AB | h2C
    · rcases Finset.mem_union.mp h1AB with h1A | h1B <;> rcases Finset.mem_union.mp h2AB with h2A | h2B
      · rcases Finset.mem_image.mp h1A with ⟨⟨x₁, hx1⟩, _, rfl⟩
        rcases Finset.mem_image.mp h2A with ⟨⟨x₂, hx2⟩, _, rfl⟩
        rw [hredA_eq x₁ hx1, hredA_eq x₂ hx2] at hseq
        have hcol_val : x₁.2.val = x₂.2.val := congrArg (Fin.val (n := m)) hc
        have hx : x₁ = x₂ := Prod.ext (Fin.ext (by omega)) (Fin.ext hcol_val)
        subst hx; rfl
      · rcases Finset.mem_image.mp h1A with ⟨⟨x₁, hx1⟩, _, rfl⟩
        rcases Finset.mem_biUnion.mp h2B with ⟨t₂, _, hz2'⟩
        rcases Finset.mem_image.mp hz2' with ⟨y₂, _, rfl⟩
        have := congrArg (Fin.val (n := m)) hc; dsimp only [mkCellA] at this; omega
      · rcases Finset.mem_biUnion.mp h1B with ⟨t₁, _, hz1'⟩
        rcases Finset.mem_image.mp hz1' with ⟨y₁, _, rfl⟩
        rcases Finset.mem_image.mp h2A with ⟨⟨x₂, hx2⟩, _, rfl⟩
        have := congrArg (Fin.val (n := m)) hc; dsimp only [mkCellA] at this; omega
      · rcases Finset.mem_biUnion.mp h1B with ⟨t₁, _, hz1'⟩
        rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
        rcases Finset.mem_biUnion.mp h2B with ⟨t₂, _, hz2'⟩
        rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
        rw [hredB_eq t₁ y₁ hy1, hredB_eq t₂ y₂ hy2] at hseq
        have ht : t₁ = t₂ := Fin.ext (by omega)
        subst ht
        have hy2eq : y₁.2 = y₂.2 := Fin.ext (by have := congrArg (Fin.val (n := m)) hc; dsimp only at this; omega)
        have hy : y₁ = y₂ := (hM'_match t₁).2 y₁ hy1 y₂ hy2 hy2eq
        subst hy; rfl
    · rcases Finset.mem_biUnion.mp h2C with ⟨t₂, _, hz2'⟩
      rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
      rw [hredC_eq t₂ y₂ hy2] at hseq
      rcases Finset.mem_union.mp h1AB with h1A | h1B
      · rcases Finset.mem_image.mp h1A with ⟨⟨x₁, hx1⟩, _, rfl⟩
        rw [hredA_eq x₁ hx1] at hseq; omega
      · rcases Finset.mem_biUnion.mp h1B with ⟨t₁, _, hz1'⟩
        rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
        rw [hredB_eq t₁ y₁ hy1] at hseq; omega
    · rcases Finset.mem_biUnion.mp h1C with ⟨t₁, _, hz1'⟩
      rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
      rw [hredC_eq t₁ y₁ hy1] at hseq
      rcases Finset.mem_union.mp h2AB with h2A | h2B
      · rcases Finset.mem_image.mp h2A with ⟨⟨x₂, hx2⟩, _, rfl⟩
        rw [hredA_eq x₂ hx2] at hseq; omega
      · rcases Finset.mem_biUnion.mp h2B with ⟨t₂, _, hz2'⟩
        rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
        rw [hredB_eq t₂ y₂ hy2] at hseq; omega
    · rcases Finset.mem_biUnion.mp h1C with ⟨t₁, _, hz1'⟩
      rcases Finset.mem_image.mp hz1' with ⟨y₁, hy1, rfl⟩
      rcases Finset.mem_biUnion.mp h2C with ⟨t₂, _, hz2'⟩
      rcases Finset.mem_image.mp hz2' with ⟨y₂, hy2, rfl⟩
      rw [hredC_eq t₁ y₁ hy1, hredC_eq t₂ y₂ hy2] at hseq
      have ht : t₁ = t₂ := Fin.ext (congrArg (Fin.val (n := m)) hc)
      subst ht
      have hy : y₁ = y₂ := (hM'_match t₁).2 y₁ hy1 y₂ hy2 (Fin.ext (by omega))
      subst hy; rfl
  · -- Column red counts `≥ r u`
    intro u
    have hZA_u : (A.filter fun x => x.2 = u).card ≤ (ZA.filter fun z => z.2.val = u.val).card := by
      refine Finset.card_le_card_of_injOn (fun x => if hx : x ∈ A then mkCellA x hx else (⟨0, by omega⟩, ⟨u.val, lt_of_lt_of_le u.isLt hp_le_m⟩)) ?_ ?_
      · intro x hx
        have hxA := (Finset.mem_filter.mp (Finset.mem_coe.mp hx)).1
        have hxu := (Finset.mem_filter.mp (Finset.mem_coe.mp hx)).2
        simp only [Finset.mem_coe, dif_pos hxA, Finset.mem_filter]
        exact ⟨Finset.mem_image.mpr ⟨⟨x, hxA⟩, Finset.mem_attach _ _, rfl⟩, by dsimp [mkCellA]; rw [hxu]⟩
      · intro x₁ h1 x₂ h2 hEq
        have hx1 := (Finset.mem_filter.mp (Finset.mem_coe.mp h1)).1
        have hx2 := (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).1
        simp only [dif_pos hx1, dif_pos hx2] at hEq
        exact hcA_col x₁ hx1 x₂ hx2
          ((Finset.mem_filter.mp (Finset.mem_coe.mp h1)).2.trans (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).2.symm)
          (congrArg (fun z : Fin ell × Fin m => z.1.val) hEq)
    have hZC_u : (M' u).card ≤ (ZC.filter fun z => z.2.val = u.val).card := by
      refine Finset.card_le_card_of_injOn (fun y => (⟨y.1.val, lt_trans y.1.isLt hk_lt_ell⟩, ⟨u.val, lt_of_lt_of_le u.isLt hp_le_m⟩)) ?_ ?_
      · intro y hy
        exact Finset.mem_coe.mpr (Finset.mem_filter.mpr
          ⟨Finset.mem_biUnion.mpr ⟨u, Finset.mem_univ u, Finset.mem_image.mpr ⟨y, Finset.mem_coe.mp hy, rfl⟩⟩, rfl⟩)
      · intro y₁ h1 y₂ h2 hEq
        exact (hM'_match u).1 y₁ (Finset.mem_coe.mp h1) y₂ (Finset.mem_coe.mp h2)
          (Fin.ext (congrArg (fun z : Fin ell × Fin m => z.1.val) hEq))
    have hsub : (ZA.filter fun z => z.2.val = u.val) ∪ (ZC.filter fun z => z.2.val = u.val) ⊆
        Z_edges.filter fun z => z.2.val = u.val := by
      intro z hz
      rcases Finset.mem_union.mp hz with h1 | h2
      · exact Finset.mem_filter.mpr ⟨Finset.mem_union_left _ (Finset.mem_union_left _ (Finset.mem_filter.mp h1).1), (Finset.mem_filter.mp h1).2⟩
      · exact Finset.mem_filter.mpr ⟨Finset.mem_union_right _ (Finset.mem_filter.mp h2).1, (Finset.mem_filter.mp h2).2⟩
    have hcard_u : (ZA.filter fun z => z.2.val = u.val).card + (ZC.filter fun z => z.2.val = u.val).card ≤
        (Z_edges.filter fun z => z.2.val = u.val).card := by
      rw [← Finset.card_union_of_disjoint (Disjoint.mono (Finset.filter_subset _ _) (Finset.filter_subset _ _) hdisj_AC)]
      exact Finset.card_le_card hsub
    have h1 : min (r u.val) p ≤ (A.filter fun x => x.2 = u).card := hA_col u
    have h2 : (M' u).card = r u.val - p := hM'_card u
    change r u.val ≤ (Z_edges.filter fun z => z.2.val = u.val).card
    omega
  · -- Symbol red counts `≥ r t`
    intro t
    have hZA_t : (A.filter fun x => x.1 = t).card ≤ (ZA.filter fun z => redSym z = k + t.val).card := by
      refine Finset.card_le_card_of_injOn (fun x => if hx : x ∈ A then mkCellA x hx else (⟨0, by omega⟩, ⟨t.val, lt_of_lt_of_le t.isLt hp_le_m⟩)) ?_ ?_
      · intro x hx
        have hxA := (Finset.mem_filter.mp (Finset.mem_coe.mp hx)).1
        have hxt := (Finset.mem_filter.mp (Finset.mem_coe.mp hx)).2
        simp only [Finset.mem_coe, dif_pos hxA, Finset.mem_filter]
        exact ⟨Finset.mem_image.mpr ⟨⟨x, hxA⟩, Finset.mem_attach _ _, rfl⟩, by rw [hredA_eq x hxA, hxt]⟩
      · intro x₁ h1 x₂ h2 hEq
        have hx1 := (Finset.mem_filter.mp (Finset.mem_coe.mp h1)).1
        have hx2 := (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).1
        simp only [dif_pos hx1, dif_pos hx2] at hEq
        exact hcA_row x₁ hx1 x₂ hx2
          ((Finset.mem_filter.mp (Finset.mem_coe.mp h1)).2.trans (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).2.symm)
          (congrArg (fun z : Fin ell × Fin m => z.1.val) hEq)
    have hZB_t : (M' t).card ≤ (ZB.filter fun z => redSym z = k + t.val).card := by
      refine Finset.card_le_card_of_injOn (fun y => (⟨y.1.val, lt_trans y.1.isLt hk_lt_ell⟩, ⟨p + y.2.val, by omega⟩)) ?_ ?_
      · intro y hy
        exact Finset.mem_coe.mpr (Finset.mem_filter.mpr
          ⟨Finset.mem_biUnion.mpr ⟨t, Finset.mem_univ t, Finset.mem_image.mpr ⟨y, Finset.mem_coe.mp hy, rfl⟩⟩,
            hredB_eq t y (Finset.mem_coe.mp hy)⟩)
      · intro y₁ _ y₂ _ hEq
        exact Prod.ext (Fin.ext (congrArg (fun z : Fin ell × Fin m => z.1.val) hEq))
          (Fin.ext (by have := congrArg (fun z : Fin ell × Fin m => z.2.val) hEq; dsimp only at this; omega))
    have hsub : (ZA.filter fun z => redSym z = k + t.val) ∪ (ZB.filter fun z => redSym z = k + t.val) ⊆
        Z_edges.filter fun z => redSym z = k + t.val := by
      intro z hz
      rcases Finset.mem_union.mp hz with h1 | h2
      · exact Finset.mem_filter.mpr ⟨Finset.mem_union_left _ (Finset.mem_union_left _ (Finset.mem_filter.mp h1).1), (Finset.mem_filter.mp h1).2⟩
      · exact Finset.mem_filter.mpr ⟨Finset.mem_union_left _ (Finset.mem_union_right _ (Finset.mem_filter.mp h2).1), (Finset.mem_filter.mp h2).2⟩
    have hcard_t : (ZA.filter fun z => redSym z = k + t.val).card + (ZB.filter fun z => redSym z = k + t.val).card ≤
        (Z_edges.filter fun z => redSym z = k + t.val).card := by
      rw [← Finset.card_union_of_disjoint (Disjoint.mono (Finset.filter_subset _ _) (Finset.filter_subset _ _) hdisj_AB)]
      exact Finset.card_le_card hsub
    have h1 : min (r t.val) p ≤ (A.filter fun x => x.1 = t).card := hA_row t
    have h2 : (M' t).card = r t.val - p := hM'_card t
    change r t.val ≤ (Z_edges.filter fun z => redSym z = k + t.val).card
    omega

end MainCaseHelpers

/-- **Theorem A1 (Main Unconditional All-$q$ Half-Bounded Wide Partition & Latin Tableau Theorem):**
For EVERY Young diagram `μ` (arbitrary number `q ≥ 1` of distinct part sizes) satisfying
`μ ▷eq μ'` and `μ₁ ≤ 2 * μ_ℓ`, `μ` is **Latin** (`IsLatin μ`). -/
theorem half_bounded_isLatin (μ : YoungDiagram)
    (hdom : Dominates μ μ.transpose) (hhalf : IsHalfBounded μ) :
    IsLatin μ := by
  classical
  set ell := μ.colLen 0 with hell_eq
  set n := μ.rowLen 0 with hn_eq
  by_cases hell0 : ell = 0
  · refine ⟨fun _ => 0, fun c => absurd (cell_fst_lt_colLen μ c) (by omega),
      fun c => absurd (cell_fst_lt_colLen μ c) (by omega),
      fun c => absurd (cell_fst_lt_colLen μ c) (by omega)⟩
  have hell_pos : 0 < ell := Nat.pos_of_ne_zero hell0
  set k := μ.rowLen (ell - 1) with hk_eq
  have hk_pos : 0 < k := by
    have hmem : (ell - 1, 0) ∈ μ := YoungDiagram.mem_iff_lt_colLen.mpr (by omega)
    exact YoungDiagram.mem_iff_lt_rowLen.mp hmem
  have hhalf_k : n ≤ 2 * k := (isHalfBounded_iff_last μ hell_pos).mp hhalf
  set m := n - k with hm_eq
  have hm_le_k : m ≤ k := by omega
  let R_edges : Finset (Fin ell × Fin m) :=
    Finset.univ.filter fun e => k + e.2.val < μ.rowLen e.1.val
  by_cases hcase0 : ell ≤ k
  · -- **Case 0 (`ell ≤ k`, squarish subcase):** two applications of Kőnig's Theorem!
    have hR_row : ∀ i : Fin ell, (R_edges.filter fun e => e.1 = i).card ≤ k := by
      intro i
      have hinj : Set.InjOn (Prod.snd : Fin ell × Fin m → Fin m) ↑(R_edges.filter fun e => e.1 = i) := by
        intro e₁ h1 e₂ h2 h2eq
        have h1' := (Finset.mem_filter.mp (Finset.mem_coe.mp h1)).2
        have h2' := (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).2
        exact Prod.ext (h1'.trans h2'.symm) h2eq
      calc (R_edges.filter fun e => e.1 = i).card
          = ((R_edges.filter fun e => e.1 = i).image Prod.snd).card := (Finset.card_image_of_injOn hinj).symm
        _ ≤ (Finset.univ : Finset (Fin m)).card := Finset.card_le_card (Finset.subset_univ _)
        _ = m := by simp
        _ ≤ k := hm_le_k
    have hR_col : ∀ u : Fin m, (R_edges.filter fun e => e.2 = u).card ≤ k := by
      intro u
      have hinj : Set.InjOn (Prod.fst : Fin ell × Fin m → Fin ell) ↑(R_edges.filter fun e => e.2 = u) := by
        intro e₁ h1 e₂ h2 h1eq
        have h1' := (Finset.mem_filter.mp (Finset.mem_coe.mp h1)).2
        have h2' := (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).2
        exact Prod.ext h1eq (h1'.trans h2'.symm)
      calc (R_edges.filter fun e => e.2 = u).card
          = ((R_edges.filter fun e => e.2 = u).image Prod.fst).card := (Finset.card_image_of_injOn hinj).symm
        _ ≤ (Finset.univ : Finset (Fin ell)).card := Finset.card_le_card (Finset.subset_univ _)
        _ = ell := by simp
        _ ≤ k := hcase0
    obtain ⟨cR, hcR_lt, hcR_row, hcR_col⟩ := konig_edge_coloring R_edges k hR_row hR_col
    apply left_block_completion μ ell n k m hell_eq hn_eq hk_eq hm_eq hell_pos cR
    · intro e he
      exact lt_of_lt_of_le (hcR_lt e he) (hk_eq ▸ rowLen_le_of_le μ (by omega))
    · exact hcR_row
    · exact hcR_col
    · intro s
      have hcol_le : μ.colLen s.val ≤ ell := hell_eq ▸ colLen_le_of_le μ (Nat.zero_le _)
      omega
  · -- **Main Case (`k < ell ≤ n ≤ 2k`):** Steps 1–6!
    have hk_lt_ell : k < ell := Nat.lt_of_not_ge hcase0
    set p := μ.rowLen k - k with hp_eq
    have hh_short : ∀ u : ℕ, p ≤ u → μ.colLen (k + u) ≤ k := by
      intro u hu
      by_contra hgt
      have hlt : k < μ.colLen (k + u) := Nat.lt_of_not_ge hgt
      have hlt_r : k + u < μ.rowLen k := by
        rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]; exact hlt
      omega
    have hh_tall : ∀ t : Fin p, k < μ.colLen (k + t.val) := by
      intro t
      rw [← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]; omega
    -- Steps 1–4: Red set `Z_edges` + `redSym`
    obtain ⟨Z_edges, redSym, hZ_sub_R, hbudget, hred_bounds, hred_row_inj, hred_col_inj,
      hred_col_cnt, hred_sym_cnt⟩ :=
      assemble_red_set μ ell n k m p hell_eq hn_eq hk_eq hm_eq hp_eq hdom hk_lt_ell hhalf_k
    -- Step 5: Blue equitable `k`-edge-coloring via de Werra's Theorem
    let G_blue : Finset (Fin ell × Fin m) := R_edges \ Z_edges
    have hblue_card : k * (ell - k) ≤ G_blue.card := by
      rw [Finset.card_sdiff_of_subset hZ_sub_R]; omega
    have hblue_row : ∀ i : Fin ell, (G_blue.filter fun e => e.1 = i).card ≤ k := by
      intro i
      have hinj : Set.InjOn (Prod.snd : Fin ell × Fin m → Fin m) ↑(G_blue.filter fun e => e.1 = i) := by
        intro e₁ h1 e₂ h2 h2eq
        have h1' := (Finset.mem_filter.mp (Finset.mem_coe.mp h1)).2
        have h2' := (Finset.mem_filter.mp (Finset.mem_coe.mp h2)).2
        exact Prod.ext (h1'.trans h2'.symm) h2eq
      calc (G_blue.filter fun e => e.1 = i).card
          = ((G_blue.filter fun e => e.1 = i).image Prod.snd).card := (Finset.card_image_of_injOn hinj).symm
        _ ≤ (Finset.univ : Finset (Fin m)).card := Finset.card_le_card (Finset.subset_univ _)
        _ = m := by simp
        _ ≤ k := hm_le_k
    have hblue_col : ∀ u : Fin m, (G_blue.filter fun e => e.2 = u).card ≤ k := by
      intro u
      have hRu_card : (R_edges.filter fun e => e.2 = u).card = μ.colLen (k + u.val) := by
        have hcol_le : μ.colLen (k + u.val) ≤ ell := hell_eq ▸ colLen_le_of_le μ (Nat.zero_le _)
        have hbij : (R_edges.filter fun e => e.2 = u).card = (Finset.range (μ.colLen (k + u.val))).card := by
          refine Finset.card_bij (fun e _ => e.1.val) ?_ ?_ ?_
          · intro e he
            rcases Finset.mem_filter.mp he with ⟨heR, heu⟩
            have hlt : k + e.2.val < μ.rowLen e.1.val := (Finset.mem_filter.mp heR).2
            rw [heu] at hlt
            rw [Finset.mem_range, ← YoungDiagram.mem_iff_lt_colLen, YoungDiagram.mem_iff_lt_rowLen]; exact hlt
          · intro e₁ h1 e₂ h2 h1eq
            exact Prod.ext (Fin.ext h1eq) ((Finset.mem_filter.mp h1).2.trans (Finset.mem_filter.mp h2).2.symm)
          · intro r' hr'
            rw [Finset.mem_range] at hr'
            have hlt_r : k + u.val < μ.rowLen r' := by
              rw [← YoungDiagram.mem_iff_lt_rowLen, YoungDiagram.mem_iff_lt_colLen]; exact hr'
            exact ⟨(⟨r', lt_of_lt_of_le hr' hcol_le⟩, u),
              Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt_r⟩, rfl⟩, rfl⟩
        rw [hbij, Finset.card_range]
      have hsplit : (G_blue.filter fun e => e.2 = u).card + (Z_edges.filter fun e => e.2 = u).card =
          (R_edges.filter fun e => e.2 = u).card := by
        have hdisj : Disjoint (G_blue.filter fun e => e.2 = u) (Z_edges.filter fun e => e.2 = u) := by
          rw [Finset.disjoint_left]
          intro e he1 he2
          exact (Finset.mem_sdiff.mp (Finset.mem_filter.mp he1).1).2 (Finset.mem_filter.mp he2).1
        have hunion : (G_blue.filter fun e => e.2 = u) ∪ (Z_edges.filter fun e => e.2 = u) =
            (R_edges.filter fun e => e.2 = u) := by
          ext e
          simp only [Finset.mem_union, Finset.mem_filter]
          constructor
          · rintro (⟨hG, hu⟩ | ⟨hZ, hu⟩)
            · exact ⟨(Finset.mem_sdiff.mp hG).1, hu⟩
            · exact ⟨hZ_sub_R hZ, hu⟩
          · rintro ⟨hR, hu⟩
            by_cases hZ : e ∈ Z_edges
            · exact Or.inr ⟨hZ, hu⟩
            · exact Or.inl ⟨Finset.mem_sdiff.mpr ⟨hR, hZ⟩, hu⟩
        rw [← Finset.card_union_of_disjoint hdisj, hunion]
      by_cases hup : u.val < p
      · have hZu : μ.colLen (k + u.val) - k ≤ (Z_edges.filter fun e => e.2 = u).card := by
          have heq : (Z_edges.filter fun e => e.2 = u) = Z_edges.filter fun z => z.2.val = u.val := by
            ext z; simp [Fin.ext_iff]
          rw [heq]; exact hred_col_cnt ⟨u.val, hup⟩
        have hku := hh_tall ⟨u.val, hup⟩
        omega
      · have hshort := hh_short u.val (Nat.le_of_not_lt hup)
        omega
    obtain ⟨cB, hcB_prop, _, hcB_ge⟩ := de_werra_equitable_edge_coloring G_blue k hk_pos hblue_row hblue_col
    -- Step 6: Combine Red + Blue and complete the Left Block!
    let fR : Fin ell × Fin m → ℕ := fun z => if z ∈ Z_edges then redSym z else cB z
    apply left_block_completion μ ell n k m hell_eq hn_eq hk_eq hm_eq hell_pos fR
    · intro z hz
      dsimp only [fR]; split_ifs with hZ
      · exact (hred_bounds z hZ).2
      · exact lt_of_lt_of_le (hcB_prop.1 z (Finset.mem_sdiff.mpr ⟨hz, hZ⟩)) (hk_eq ▸ rowLen_le_of_le μ (by omega))
    · intro z₁ h1 z₂ h2 hr hfeq
      dsimp only [fR] at hfeq
      by_cases hZ1 : z₁ ∈ Z_edges <;> by_cases hZ2 : z₂ ∈ Z_edges <;> simp only [hZ1, hZ2, ↓reduceIte] at hfeq
      · exact hred_row_inj z₁ hZ1 z₂ hZ2 hr hfeq
      · have := (hred_bounds z₁ hZ1).1; have := hcB_prop.1 z₂ (Finset.mem_sdiff.mpr ⟨h2, hZ2⟩); omega
      · have := (hred_bounds z₂ hZ2).1; have := hcB_prop.1 z₁ (Finset.mem_sdiff.mpr ⟨h1, hZ1⟩); omega
      · exact hcB_prop.2.1 z₁ (Finset.mem_sdiff.mpr ⟨h1, hZ1⟩) z₂ (Finset.mem_sdiff.mpr ⟨h2, hZ2⟩) hr hfeq
    · intro z₁ h1 z₂ h2 hc hfeq
      dsimp only [fR] at hfeq
      by_cases hZ1 : z₁ ∈ Z_edges <;> by_cases hZ2 : z₂ ∈ Z_edges <;> simp only [hZ1, hZ2, ↓reduceIte] at hfeq
      · exact hred_col_inj z₁ hZ1 z₂ hZ2 hc hfeq
      · have := (hred_bounds z₁ hZ1).1; have := hcB_prop.1 z₂ (Finset.mem_sdiff.mpr ⟨h2, hZ2⟩); omega
      · have := (hred_bounds z₂ hZ2).1; have := hcB_prop.1 z₁ (Finset.mem_sdiff.mpr ⟨h1, hZ1⟩); omega
      · exact hcB_prop.2.2 z₁ (Finset.mem_sdiff.mpr ⟨h1, hZ1⟩) z₂ (Finset.mem_sdiff.mpr ⟨h2, hZ2⟩) hc hfeq
    · intro s
      by_cases hsk : s.val < k
      · have hsub : G_blue.filter (fun z => cB z = s.val) ⊆ R_edges.filter (fun z => fR z = s.val) := by
          intro z hz
          rcases Finset.mem_filter.mp hz with ⟨hzB, hcz⟩
          rcases Finset.mem_sdiff.mp hzB with ⟨hzR, hzNotZ⟩
          exact Finset.mem_filter.mpr ⟨hzR, by simp [fR, hzNotZ, hcz]⟩
        have hge1 : ell - k ≤ (G_blue.filter fun z => cB z = s.val).card := by
          have hdiv : ell - k ≤ G_blue.card / k := by
            rw [Nat.le_div_iff_mul_le hk_pos, Nat.mul_comm]; exact hblue_card
          exact le_trans hdiv (hcB_ge s.val hsk)
        have hge2 := le_trans hge1 (Finset.card_le_card hsub)
        dsimp only [R_edges] at hge2
        have hcol_le : μ.colLen s.val ≤ ell := hell_eq ▸ colLen_le_of_le μ (Nat.zero_le _)
        omega
      · have hks : k ≤ s.val := Nat.le_of_not_lt hsk
        by_cases htp : s.val - k < p
        · let t : Fin p := ⟨s.val - k, htp⟩
          have hsub : Z_edges.filter (fun z => redSym z = k + t.val) ⊆ R_edges.filter (fun z => fR z = s.val) := by
            intro z hz
            rcases Finset.mem_filter.mp hz with ⟨hzZ, hrs⟩
            refine Finset.mem_filter.mpr ⟨hZ_sub_R hzZ, ?_⟩
            simp only [fR, if_pos hzZ, hrs]; dsimp [t]; omega
          have hge := le_trans (hred_sym_cnt t) (Finset.card_le_card hsub)
          dsimp only [R_edges] at hge
          have hkt : k + t.val = s.val := by dsimp [t]; omega
          have htall := hh_tall t
          rw [hkt] at htall hge
          omega
        · have hcol_le : μ.colLen s.val ≤ k := by
            have := hh_short (s.val - k) (Nat.le_of_not_lt htp)
            rwa [Nat.add_sub_of_le hks] at this
          omega

/-- Corollary: Every half-bounded dominant partition is wide (`IsWide μ`). -/
theorem half_bounded_isWide (μ : YoungDiagram)
    (hdom : Dominates μ μ.transpose) (hhalf : IsHalfBounded μ) :
    IsWide μ :=
  (half_bounded_isLatin μ hdom hhalf).isWide

/-- **Theorem A2 (Part 1 — Single-Dominance Equivalence):**
For every half-bounded Young diagram `μ` (`λ₁ ≤ 2 λ_ℓ`),
`Dominates μ μ.transpose ↔ IsWide μ ↔ IsLatin μ`. -/
theorem half_bounded_equiv (μ : YoungDiagram) (hhalf : IsHalfBounded μ) :
    (Dominates μ μ.transpose ↔ IsWide μ) ∧ (IsWide μ ↔ IsLatin μ) := by
  refine ⟨⟨fun hd => half_bounded_isWide μ hd hhalf, fun hw => hw.isSuffixWide.dominates_transpose⟩,
    ⟨fun hw => half_bounded_isLatin μ hw.isSuffixWide.dominates_transpose hhalf, fun hL => hL.isWide⟩⟩

/-- **Theorem A1 (`CDSColorable` — Row Form):** Every half-bounded dominant Young diagram has
a CDS-colorable rook graph (`SimpleGraph.CDSColorable (YoungDiagram.toSimpleGraph μ)`). -/
theorem half_bounded_CDSColorable (μ : YoungDiagram)
    (hdom : Dominates μ μ.transpose) (hhalf : IsHalfBounded μ) :
    SimpleGraph.CDSColorable (YoungDiagram.toSimpleGraph μ) :=
  (half_bounded_isLatin μ hdom hhalf).to_CDSColorable

/-- **Theorem A1 (`CDSColorable` — Transpose / Column Form):** If `μ.transpose` is dominant and
half-bounded, then `μ.toSimpleGraph` is also CDS-colorable. -/
theorem half_bounded_transpose_CDSColorable (μ : YoungDiagram)
    (hdom : Dominates μ.transpose μ) (hhalf : IsHalfBounded μ.transpose) :
    SimpleGraph.CDSColorable (YoungDiagram.toSimpleGraph μ) :=
  IsLatin.transpose_to_CDSColorable (half_bounded_isLatin μ.transpose
    (by simpa [YoungDiagram.transpose_transpose] using hdom) hhalf)


end HalfBoundedWPC

private theorem halfBounded_CDSColorable_iff {α : Type*} [Fintype α] (G : SimpleGraph α) :
    HalfBoundedWPC.SimpleGraph.CDSColorable G ↔ _root_.SimpleGraph.CDSColorable (G := G) := by
  unfold HalfBoundedWPC.SimpleGraph.CDSColorable _root_.SimpleGraph.CDSColorable
  constructor
  · rintro ⟨C, hC⟩
    refine ⟨C, fun k => ?_⟩
    rw [Nat.Iio_eq_range]
    exact hC k
  · rintro ⟨C, hC⟩
    refine ⟨C, fun k => ?_⟩
    have h := hC k
    rwa [Nat.Iio_eq_range] at h

theorem OMA.solution : OMA.R_LatinTableau_SimpleGraph_LatinTableauConjecture_R1_H2_R2_H2_R1.H1 := by
  intro μ _ h
  rcases h with ⟨hdom, hhalf⟩ | ⟨hdom, hhalf⟩
  · have hdom' : HalfBoundedWPC.Dominates μ μ.transpose := by
      intro a
      simpa only [YoungDiagram.rowLen_transpose] using hdom a
    exact (halfBounded_CDSColorable_iff _).mp
      (HalfBoundedWPC.half_bounded_CDSColorable μ hdom' hhalf)
  · have hdom' : HalfBoundedWPC.Dominates μ.transpose μ := by
      intro a
      simpa only [YoungDiagram.rowLen_transpose] using hdom a
    have hhalf' : HalfBoundedWPC.IsHalfBounded μ.transpose := by
      intro j hj
      simp only [YoungDiagram.colLen_transpose, YoungDiagram.rowLen_transpose] at hj ⊢
      exact hhalf j hj
    exact (halfBounded_CDSColorable_iff _).mp
      (HalfBoundedWPC.half_bounded_transpose_CDSColorable μ hdom' hhalf')
