import OMAReductions.R_oeis_a268755_R1

-- Credit: @SamPetkov
-- The finite recency-state argument follows Kozma's observation on OEIS A268755.
-- An eventually missing label would prevent any further alphabet growth.

namespace OMA.OeisA268755Recurrence

open OMA.S_oeis_a268755 (a build next)

private def term (n : ℕ) : ℕ := (build n).headD 0

private theorem term_eq_a (n : ℕ) : term n = a (n + 1) := by
  simp [term, a]

private theorem build_cons (n : ℕ) : build (n + 1) = term (n + 1) :: build n := rfl

private def recent (b : ℕ) : ℕ → List ℕ
  | 0 => []
  | d + 1 => term (b + d + 1) :: recent b d

private theorem build_eq_recent (b d : ℕ) :
    build (b + d) = recent b d ++ build b := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [Nat.add_succ, build_cons, recent, List.cons_append, ih]

private theorem mem_recent_iff {b d y : ℕ} :
    y ∈ recent b d ↔ ∃ i, b < i ∧ i ≤ b + d ∧ term i = y := by
  induction d with
  | zero =>
    simp [recent]
    omega
  | succ d ih =>
    simp only [recent, List.mem_cons, ih, Nat.add_succ]
    constructor
    · rintro (rfl | ⟨i, hi, hi', heq⟩)
      · exact ⟨_, by omega, le_rfl, rfl⟩
      · exact ⟨i, hi, by omega, heq⟩
    · rintro ⟨i, hi, hi', heq⟩
      by_cases h : i ≤ b + d
      · exact Or.inr ⟨i, hi, h, heq⟩
      · have : i = b + d + 1 := by omega
        subst i
        exact Or.inl heq.symm

private theorem mem_recent_mono {b d e y : ℕ} (h : d ≤ e) (hy : y ∈ recent b d) :
    y ∈ recent b e := by
  obtain ⟨i, hi, hi', heq⟩ := mem_recent_iff.mp hy
  exact mem_recent_iff.mpr ⟨i, hi, by omega, heq⟩

private theorem mem_build_mono {i j y : ℕ} (h : i ≤ j) (hy : y ∈ build i) :
    y ∈ build j := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h
  simp only [build_eq_recent, List.mem_append, hy, or_true]

private theorem term_mem_build (n : ℕ) : term n ∈ build n := by
  cases n with
  | zero => simp [term, build]
  | succ n => rw [build_cons]; exact List.mem_cons_self

private theorem next_le_card (l : List ℕ) : next l ≤ l.toFinset.card := by
  cases l with
  | nil => simp [next]
  | cons y ys =>
    simp only [next]
    split_ifs with h
    · apply Finset.card_le_card
      intro z hz
      simp only [List.mem_toFinset, List.mem_cons] at hz ⊢
      exact hz.imp_right (fun hz => List.take_subset _ _ hz)
    · exact Nat.zero_le _

private theorem build_toFinset_eq_range (n : ℕ) :
    (build n).toFinset = Finset.range (build n).toFinset.card := by
  induction n with
  | zero => decide
  | succ n ih =>
    let k := (build n).toFinset.card
    have hle : next (build n) ≤ k := next_le_card _
    rw [build, List.toFinset_cons]
    by_cases h : next (build n) < k
    · have hmem : next (build n) ∈ (build n).toFinset := by
        rw [ih]
        exact Finset.mem_range.mpr h
      rw [Finset.insert_eq_of_mem hmem]
      exact ih
    · have heq : next (build n) = k := by omega
      rw [heq, ih, ← Finset.range_add_one, Finset.card_range]

private theorem next_lt_card_of_recent {x y : ℕ} {r old : List ℕ}
    (hx : x ∈ old) (hxy : x ≠ y) (hxr : x ∉ r)
    (hy : y ∈ r ++ old → y ∈ r) :
    next (y :: (r ++ old)) < (y :: (r ++ old)).toFinset.card := by
  rw [next]
  split_ifs with h
  · have hm := hy h
    rw [List.idxOf_append_of_mem hm, List.take_append_of_le_length (by
      have hh := List.idxOf_lt_length_iff.mpr hm
      omega)]
    apply Finset.card_lt_card
    apply Finset.ssubset_iff_subset_ne.mpr
    constructor
    · intro z hz
      simp only [List.mem_toFinset, List.mem_cons, List.mem_append] at hz ⊢
      exact hz.imp_right (fun hz => Or.inl (List.take_subset _ _ hz))
    · intro heq
      have hxfull : x ∈ (y :: (r ++ old)).toFinset := by simp [hx]
      rw [← heq] at hxfull
      simp only [List.mem_toFinset, List.mem_cons] at hxfull
      exact hxfull.elim hxy (fun h => hxr (List.take_subset _ _ h))
  · exact Finset.card_pos.mpr ⟨y, by simp⟩

private def recency : List ℕ → List ℕ
  | [] => []
  | y :: ys => y :: (recency ys).erase y

@[simp] private theorem mem_recency {y : ℕ} {l : List ℕ} : y ∈ recency l ↔ y ∈ l := by
  induction l with
  | nil => simp [recency]
  | cons z zs ih =>
    by_cases h : y = z
    · simp [recency, h]
    · simp [recency, h, List.mem_erase_of_ne h, ih]

private theorem recency_nodup (l : List ℕ) : (recency l).Nodup := by
  induction l with
  | nil => simp [recency]
  | cons y ys ih =>
    rw [recency, List.nodup_cons]
    exact ⟨by rw [ih.erase_eq_filter]; simp, ih.erase _⟩

private theorem recency_append (u v : List ℕ) :
    recency (u ++ v) = recency u ++ (recency v).filter (fun z => z ∉ u) := by
  induction u with
  | nil => simp [recency]
  | cons y ys ih =>
    simp only [List.cons_append, recency]
    rw [(recency_nodup _).erase_eq_filter, (recency_nodup _).erase_eq_filter, ih,
      List.filter_append, List.filter_filter]
    congr 2
    exact List.filter_congr (fun z _ => by
      by_cases h : z = y
      · simp [h]
      · simp [h])

private theorem split_before_mem {y : ℕ} {l : List ℕ} (h : y ∈ l) :
    ∃ u v, y ∉ u ∧ l = u ++ y :: v := by
  induction l with
  | nil => simp at h
  | cons z zs ih =>
    by_cases hzy : y = z
    · subst z
      exact ⟨[], zs, by simp, rfl⟩
    · obtain ⟨u, v, hu, rfl⟩ := ih ((List.mem_cons.mp h).resolve_left hzy)
      exact ⟨z :: u, v, by simp [hzy, hu], rfl⟩

private theorem next_eq_recency_rank {y : ℕ} {l : List ℕ} (h : y ∈ l) :
    next (y :: l) = (recency l).idxOf y + 1 := by
  obtain ⟨u, v, hu, rfl⟩ := split_before_mem h
  have hc : (recency u).length = u.toFinset.card := by
    have heq : (recency u).toFinset = u.toFinset := by ext; simp
    rw [← heq, List.toFinset_card_of_nodup (recency_nodup u)]
  have hid : (u ++ y :: v).idxOf y = u.length := by
    rw [List.idxOf_append_of_notMem hu, List.idxOf_cons_self, Nat.add_zero]
  have hid' : (recency (u ++ y :: v)).idxOf y = (recency u).length := by
    rw [recency_append, List.idxOf_append_of_notMem (by simpa using hu), recency,
      List.filter_cons_of_pos (by simpa using hu), List.idxOf_cons_self, Nat.add_zero]
  rw [next, if_pos (by simp), hid, hid', hc]
  rw [List.take_append, List.take_of_length_le (by omega),
    show u.length + 1 - u.length = 1 by omega]
  have hset : (y :: (u ++ [y])).toFinset = insert y u.toFinset := by
    ext z
    simp
  change (y :: (u ++ [y])).toFinset.card = u.toFinset.card + 1
  rw [hset, Finset.card_insert_of_notMem (by simpa using hu)]

private theorem insertIdx_idxOf_erase {y : ℕ} {l : List ℕ} (h : y ∈ l) :
    (l.erase y).insertIdx (l.idxOf y) y = l := by
  induction l with
  | nil => simp at h
  | cons z zs ih =>
    by_cases hzy : y = z
    · subst z
      simp
    · rw [List.erase_cons_tail (by simpa using Ne.symm hzy), List.idxOf_cons_ne _ (Ne.symm hzy), List.insertIdx_succ_cons]
      rw [ih ((List.mem_cons.mp h).resolve_left hzy)]

private def state (n : ℕ) : List ℕ × ℕ := (recency (build n), next (build n))

private def rewind : List ℕ × ℕ → List ℕ × ℕ
  | ([], _) => ([], 0)
  | (y :: ys, k) => (ys.insertIdx (k - 1) y, y)

private theorem rewind_state {n : ℕ} (h : next (build n) ∈ build n) :
    rewind (state (n + 1)) = state n := by
  rw [state, build, recency, next_eq_recency_rank h]
  simp only [rewind, Nat.add_sub_cancel]
  rw [insertIdx_idxOf_erase (mem_recency.mpr h)]
  rfl

private theorem eq_term_of_mem_build {n y : ℕ} (h : y ∈ build n) : ∃ i ≤ n, term i = y := by
  rw [← Nat.zero_add n, build_eq_recent, List.mem_append] at h
  rcases h with h | h
  · obtain ⟨i, _, hi, hiy⟩ := mem_recent_iff.mp h
    exact ⟨i, by omega, hiy⟩
  · exact ⟨0, Nat.zero_le _, by simpa [term, build, eq_comm] using h⟩

private theorem finite_bounded_recency_states (K : ℕ) :
    {z : List ℕ × ℕ | z.1.length ≤ K ∧ (∀ x ∈ z.1, x < K) ∧ z.2 ≤ K}.Finite := by
  have hl := (List.finite_length_le (Fin K) K).image (List.map Fin.val)
  have hp := hl.prod (Finset.range (K + 1)).finite_toSet
  apply hp.subset
  rintro ⟨l, k⟩ ⟨hlen, hmem, hk⟩
  refine ⟨⟨l.pmap (fun x hx => (⟨x, hx⟩ : Fin K)) hmem, ?_, ?_⟩,
    Finset.mem_range.mpr (Nat.lt_succ_of_le hk)⟩
  · simpa only [Set.mem_ofPred_eq, List.length_pmap]
  · simp [List.map_pmap]

/-- Every natural number appears in the working-set sequence. -/
theorem surjective_positive_indices (K : ℕ) : ∃ i : ℕ, 1 ≤ i ∧ a i = K := by
  classical
  by_contra! hmiss
  have hno (n : ℕ) : term n ≠ K := by
    rw [term_eq_a]
    exact hmiss _ (by omega)
  let c (n : ℕ) := (build n).toFinset.card
  have hcap (n : ℕ) : c n ≤ K := by
    by_contra! hlt
    have hmem : K ∈ (build n).toFinset := by
      rw [build_toFinset_eq_range]
      exact Finset.mem_range.mpr hlt
    obtain ⟨i, _, hi⟩ := eq_term_of_mem_build (List.mem_toFinset.mp hmem)
    exact hno i hi
  let s := Nat.findGreatest (fun j => ∃ n, c n = j) K
  have hs : ∃ n, c n = s :=
    Nat.findGreatest_spec (P := fun j => ∃ n, c n = j) (hcap 0)
      (show ∃ n, c n = c 0 from ⟨0, rfl⟩)
  have hmax (n : ℕ) : c n ≤ s := Nat.le_findGreatest (hcap n) ⟨n, rfl⟩
  let m := Nat.find hs
  have hm : c m = s := Nat.find_spec hs
  have hstable {n : ℕ} (hn : m ≤ n) : c n = s := by
    refine le_antisymm (hmax n) ?_
    rw [← hm]
    apply Finset.card_le_card
    intro x hx
    exact List.mem_toFinset.mpr (mem_build_mono hn (List.mem_toFinset.mp hx))
  have hseen {n : ℕ} (hn : m ≤ n) : next (build n) ∈ build n := by
    have heq : (build n).toFinset = (build (n + 1)).toFinset := by
      rw [build_toFinset_eq_range n, build_toFinset_eq_range (n + 1)]
      change Finset.range (c n) = Finset.range (c (n + 1))
      rw [hstable hn, hstable (by omega : m ≤ n + 1)]
    apply List.mem_toFinset.mp
    rw [heq, build]
    simp
  have hmzero : (state m).2 = 0 := by
    cases hm' : m with
    | zero => simp [state, build, next]
    | succ t =>
      have hnew : next (build t) ∉ build t := by
        intro h
        have hsame : c (t + 1) = c t := by
          change (build (t + 1)).toFinset.card = (build t).toFinset.card
          rw [build, List.toFinset_cons, Finset.insert_eq_of_mem (List.mem_toFinset.mpr h)]
        have hct : c t = s := hsame.symm.trans (hm' ▸ hm)
        exact (Nat.find_min hs (by omega : t < m)) hct
      change (if next (build t) ∈ build t then _ else 0) = 0
      exact if_neg hnew
  have hpos (j : ℕ) : 0 < (state (m + (j + 1))).2 := by
    rw [Nat.add_succ, state, build, next_eq_recency_rank (hseen (by omega : m ≤ m + j))]
    exact Nat.zero_lt_succ _
  have hinj_le (i j : ℕ) (hij : i ≤ j) (heq : state (m + i) = state (m + j)) : i = j := by
    induction i generalizing j with
    | zero =>
      cases j with
      | zero => rfl
      | succ j =>
        have h := congrArg Prod.snd heq
        rw [Nat.add_zero, hmzero] at h
        exact ((Nat.ne_of_gt (hpos j)) h.symm).elim
    | succ i ih =>
      cases j with
      | zero => omega
      | succ j =>
        have h := congrArg rewind heq
        simp only [Nat.add_succ, rewind_state (hseen (by omega : m ≤ m + i)),
          rewind_state (hseen (by omega : m ≤ m + j))] at h
        exact congrArg Nat.succ (ih j (by omega) h)
  have hinj : Function.Injective (fun i => state (m + i)) := by
    intro i j h
    exact (le_total i j).elim (fun hle => hinj_le i j hle h)
      (fun hle => (hinj_le j i hle h.symm).symm)
  apply Set.infinite_range_of_injective hinj
  apply (finite_bounded_recency_states K).subset
  rintro _ ⟨i, rfl⟩
  refine ⟨?_, ?_, (next_le_card _).trans (hcap _)⟩
  · have heq : (recency (build (m + i))).toFinset = (build (m + i)).toFinset := by ext; simp
    change (recency (build (m + i))).length ≤ K
    rw [← List.toFinset_card_of_nodup (recency_nodup _), heq]
    exact hcap _
  · intro y hy
    have hym : y ∈ (build (m + i)).toFinset := List.mem_toFinset.mpr (mem_recency.mp hy)
    rw [build_toFinset_eq_range] at hym
    exact (Finset.mem_range.mp hym).trans_le (hcap _)

/-- If every natural number appears, every label appears arbitrarily late. -/
theorem recurrence_of_surjective (hsurj : ∀ x : ℕ, ∃ i : ℕ, 1 ≤ i ∧ a i = x) :
    ∀ x T : ℕ, ∃ i : ℕ, T < i ∧ a i = x := by
  classical
  have hall : ∀ y : ℕ, ∃ n : ℕ, term n = y := by
    intro y
    obtain ⟨i, hi, hy⟩ := hsurj y
    exact ⟨i - 1, by rw [term_eq_a, Nat.sub_add_cancel hi, hy]⟩
  intro x T
  by_contra! hT
  have hno : ∀ i, T < i → term i ≠ x := fun i hi => by
    rw [term_eq_a]
    exact hT _ (by omega)
  obtain ⟨i, hi⟩ := hall x
  let b := max T i
  have hTb : T ≤ b := le_max_left _ _
  have hxold : x ∈ build b :=
    mem_build_mono (le_max_right T i) (hi ▸ term_mem_build i)
  let w (y : ℕ) := if h : ∃ d, y ∈ recent b d then Nat.find h else 0
  let D := (build b).toFinset.sup w
  have hsteps : ∀ d ≥ D, (build (b + d + 2)).toFinset = (build (b + d + 1)).toFinset := by
    intro d hd
    have hxr : x ∉ recent b d := by
      intro hx
      obtain ⟨u, hu, _, hu'⟩ := mem_recent_iff.mp hx
      exact hno u (by omega) hu'
    have hxy : x ≠ term (b + d + 1) := Ne.symm (hno _ (by omega))
    have hy : term (b + d + 1) ∈ recent b d ++ build b →
        term (b + d + 1) ∈ recent b d := by
      rw [List.mem_append]
      intro h
      rcases h with h | h
      · exact h
      · let y := term (b + d + 1)
        have hw : ∃ e, y ∈ recent b e := ⟨d + 1, List.mem_cons_self⟩
        have hle : Nat.find hw ≤ d := by
          have hD : w y ≤ D := Finset.le_sup (List.mem_toFinset.mpr h)
          simpa only [w, dif_pos hw] using hD.trans hd
        exact mem_recent_mono hle (Nat.find_spec hw)
    have hlt : next (build (b + d + 1)) < (build (b + d + 1)).toFinset.card := by
      rw [build_cons, build_eq_recent]
      exact next_lt_card_of_recent hxold hxy hxr hy
    have hmem : next (build (b + d + 1)) ∈ (build (b + d + 1)).toFinset := by
      rw [build_toFinset_eq_range]
      exact Finset.mem_range.mpr hlt
    rw [show b + d + 2 = (b + d + 1) + 1 by omega, build, List.toFinset_cons,
      Finset.insert_eq_of_mem hmem]
  let N := b + D + 1
  have hstay (k : ℕ) : (build (N + k)).toFinset = (build N).toFinset := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [show N + (k + 1) = b + (D + k) + 2 by dsimp [N]; omega,
        hsteps (D + k) (by omega),
        show b + (D + k) + 1 = N + k by dsimp [N]; omega, ih]
  let k := (build N).toFinset.card
  obtain ⟨n, hn⟩ := hall k
  have hk : k ∈ (build N).toFinset := by
    have hmem : k ∈ build n := hn ▸ term_mem_build n
    by_cases hnN : n ≤ N
    · exact List.mem_toFinset.mpr (mem_build_mono hnN hmem)
    · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_ge hnN)
      rw [← hstay d]
      exact List.mem_toFinset.mpr hmem
  rw [build_toFinset_eq_range] at hk
  exact (Nat.lt_irrefl k) (Finset.mem_range.mp hk)

/-- Each natural number occurs arbitrarily late in the working-set sequence. -/
theorem recurrence : ∀ x T : ℕ, ∃ i : ℕ, T < i ∧ a i = x :=
  recurrence_of_surjective surjective_positive_indices

end OMA.OeisA268755Recurrence

theorem OMA.solution : OMA.R_oeis_a268755_R1.H1 := OMA.OeisA268755Recurrence.recurrence
