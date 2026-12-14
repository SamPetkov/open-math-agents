import OMAStatements.S_oeis_a268755

-- Credit: @SamPetkov
-- The two steps are recurrence and downward closure above 1.
-- The proof bounds a block on r labels by 2^(r+1)-2. Long gaps avoiding
-- a finite alphabet then give arbitrarily large followers in each row.

namespace OMA.R_oeis_a268755_R1

open OMA.S_oeis_a268755 (a build next)

def H1 : Prop := ∀ x T : ℕ, ∃ i : ℕ, T < i ∧ a i = x

def H2 : Prop := ∀ x y : ℕ, 2 ≤ y →
    (∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ a (i + 1) = y + 1) →
    ∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ a (i + 1) = y

@[simp] private lemma length_build (n : ℕ) : (build n).length = n + 1 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [build, ih]

private lemma a_succ_succ (n : ℕ) : a (n + 1 + 1) = next (build n) := rfl

private lemma getElem_build (n j : ℕ) (hj : j < (build n).length) :
    (build n)[j] = a (n + 1 - j) := by
  induction n generalizing j with
  | zero =>
    have : j = 0 := by simpa using hj
    subst j
    rfl
  | succ n ih =>
    cases j with
    | zero => rfl
    | succ j =>
      have hj' : j < (build n).length := by simp at hj ⊢; omega
      change (build n)[j]'hj' = _
      rw [ih j hj']
      congr 1
      omega

private lemma a_cons_build_tail (n : ℕ) :
    a (n + 1) :: (build n).tail = build n := by
  cases n <;> rfl

private lemma getElem_build_tail (n j : ℕ) (hj : j < (build n).tail.length) :
    (build n).tail[j] = a (n - j) := by
  rw [List.getElem_tail, getElem_build]
  congr 1
  omega

private lemma next_mem_Icc_of_repeat {l i p : ℕ} (hl : 1 ≤ l)
    (hlp : l ≤ p) (hpi : p < i) (hp : a p = a i)
    {S : Finset ℕ} (hS : ∀ j, l ≤ j → j ≤ i → a j ∈ S) :
    a (i + 1) ∈ Finset.Icc 1 S.card := by
  obtain ⟨n, rfl⟩ : ∃ n, i = n + 1 := ⟨i - 1, by omega⟩
  let rest := (build n).tail
  have length_rest : rest.length = n := by simp [rest]
  have hidx : n - p < rest.length := by omega
  have hget : rest[n - p] = a (n + 1) := by
    change ((build n).tail)[n - p] = _
    rw [getElem_build_tail]
    rwa [show n - (n - p) = p by omega]
  have hmemTake : a (n + 1) ∈ rest.take (n + 1 - l) := by
    have htake : n - p < (rest.take (n + 1 - l)).length := by
      simp only [List.length_take]
      omega
    rw [← hget, ← List.getElem_take (h := htake)]
    exact List.getElem_mem htake
  have hmem : a (n + 1) ∈ rest := List.mem_of_mem_take hmemTake
  have hidxOf : rest.idxOf (a (n + 1)) + 1 ≤ n + 1 - l := by
    have := (List.mem_take_iff_idxOf_lt hmem).mp hmemTake
    omega
  rw [a_succ_succ, ← a_cons_build_tail n]
  change (if a (n + 1) ∈ rest then
    (a (n + 1) :: rest.take (rest.idxOf (a (n + 1)) + 1)).toFinset.card else 0) ∈ _
  rw [if_pos hmem]
  apply Finset.mem_Icc.mpr
  constructor
  · apply Finset.card_pos.mpr
    exact ⟨a (n + 1), List.mem_toFinset.mpr (List.mem_cons_self ..)⟩
  · apply Finset.card_le_card
    intro x hx
    rcases List.mem_cons.mp (List.mem_toFinset.mp hx) with rfl | hx
    · exact hS _ (by omega) le_rfl
    · obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp hx
      rw [List.getElem_take]
      have hjrest : j < (build n).tail.length := by simpa only [List.length_take, rest] using (lt_min_iff.mp (by simpa only [List.length_take] using hj)).2
      change ((build n).tail)[j]'hjrest ∈ S
      rw [getElem_build_tail]
      have hlen : j < rest.idxOf (a (n + 1)) + 1 :=
        lt_of_lt_of_le hj (List.length_take_le _ _)
      exact hS _ (by omega) (by omega)

private lemma all_later_mem_Icc {l t r : ℕ} (hl : 1 ≤ l) (hlt : l ≤ t)
    (hcover : ∀ x ∈ Finset.Icc 1 r, ∃ p, l ≤ p ∧ p ≤ t ∧ a p = x)
    (hprefix : ∀ j, l ≤ j → j ≤ t + 1 → a j ∈ Finset.Icc 1 r) :
    ∀ k, a (t + 1 + k) ∈ Finset.Icc 1 r := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    cases k with
    | zero => exact hprefix _ (by omega) (by omega)
    | succ k =>
      have hcurrent := ih k (by omega)
      obtain ⟨p, hp, hpt, heq⟩ := hcover _ hcurrent
      rw [show t + 1 + (k + 1) = t + 1 + k + 1 by omega]
      have hcard : (Finset.Icc 1 r).card = r := by simp
      rw [← hcard]
      apply next_mem_Icc_of_repeat hl hp (show p < t + 1 + k by omega) heq
      intro j hj hj'
      by_cases hjt : j ≤ t + 1
      · exact hprefix j hj hjt
      · have hjk : j - (t + 1) < k + 1 := by omega
        simpa only [show t + 1 + (j - (t + 1)) = j by omega] using
          ih (j - (t + 1)) hjk

/-- Assuming the sequence is unbounded on every tail, a block using at most r labels
has length at most 2^(r+1)-2. -/
theorem block_length_le_pow_of_unbounded
    (hunbounded : ∀ i r : ℕ, ∃ j, i ≤ j ∧ r < a j)
    (r : ℕ) {l n : ℕ} (hl : 1 ≤ l) (S : Finset ℕ) (hcard : S.card = r)
    (hblock : ∀ j, l ≤ j → j < l + n → a j ∈ S) :
    n ≤ 2 ^ (r + 1) - 2 := by
  induction r using Nat.strong_induction_on generalizing l n S with
  | h r ih =>
    by_cases hn : n = 0
    · simp [hn]
    have hr : 0 < r := by
      rw [← hcard]
      exact Finset.card_pos.mpr ⟨a l, hblock l le_rfl (by omega)⟩
    have hpow : 2 ≤ 2 ^ r := by
      simpa only [pow_one] using (Nat.pow_le_pow_right (by decide : 0 < 2) hr)
    let Covered (t : ℕ) := l ≤ t ∧ t < l + n ∧
      ∀ x ∈ S, ∃ p : ℕ, l ≤ p ∧ p ≤ t ∧ a p = x
    classical
    by_cases hcov : ∃ t, Covered t
    · let t := Nat.find hcov
      have ht : Covered t := Nat.find_spec hcov
      obtain ⟨hlt, htn, hseen⟩ := ht
      have hprefix : t - l ≤ 2 ^ r - 2 := by
        by_cases hlt' : l < t
        · have hnot : ¬ Covered (t - 1) := Nat.find_min hcov (by
            change t - 1 < t
            omega)
          have hex : ∃ x ∈ S, ∀ p : ℕ, l ≤ p → p < t → a p ≠ x := by
            by_contra! h
            apply hnot
            exact ⟨by omega, by omega, fun x hx => by
              obtain ⟨p, hp, hpt, hpx⟩ := h x hx
              exact ⟨p, hp, by omega, hpx⟩⟩
          obtain ⟨x, hx, hx'⟩ := hex
          have herase : (S.erase x).card = r - 1 := by
            simpa only [hcard] using Finset.card_erase_of_mem hx
          have hsmall := ih (r - 1) (by omega) hl (S.erase x) herase
            (n := t - l) (fun j hj hj' => Finset.mem_erase.mpr
              ⟨hx' j hj (by omega), hblock j hj (by omega)⟩)
          simpa only [show r - 1 + 1 = r by omega] using hsmall
        · omega
      by_cases hlast : l + n ≤ t + 1
      · rw [pow_succ]
        omega
      by_cases hS : S = Finset.Icc 1 r
      · exfalso
        subst S
        obtain ⟨j, hj, hjr⟩ := hunbounded (t + 1) r
        have hmem := all_later_mem_Icc hl hlt hseen
          (fun k hk hk' => hblock k hk (by omega)) (j - (t + 1))
        rw [show t + 1 + (j - (t + 1)) = j by omega] at hmem
        exact (not_le_of_gt hjr) (Finset.mem_Icc.mp hmem).2
      · let T := S ∩ Finset.Icc 1 r
        have hT : T.card < r := by
          have hsub : T ⊆ S := Finset.inter_subset_left
          rw [← hcard]
          refine lt_of_le_of_ne (Finset.card_le_card hsub) ?_
          intro heq
          have hTS := Finset.eq_of_subset_of_card_le hsub heq.ge
          apply hS
          apply Finset.eq_of_subset_of_card_le (s := S) (t := Finset.Icc 1 r)
          · rw [← hTS]
            exact Finset.inter_subset_right
          · simp [hcard]
        have hsuffix := ih T.card hT (l := t + 2) (n := l + n - (t + 2))
          (by omega) T rfl (fun j hj hj' => by
            have ha := hblock (j - 1) (by omega) (by omega)
            obtain ⟨p, hp, hpt, hpj⟩ := hseen _ ha
            have hnext := next_mem_Icc_of_repeat hl hp (show p < j - 1 by omega)
              hpj (fun k hk hk' => hblock k hk (by omega))
            rw [hcard, show j - 1 + 1 = j by omega] at hnext
            exact Finset.mem_inter.mpr ⟨hblock j (by omega) (by omega), hnext⟩)
        have hpow' : 2 ^ (T.card + 1) ≤ 2 ^ r :=
          Nat.pow_le_pow_right (by decide) (by omega)
        rw [pow_succ]
        omega
    · have hnot : ¬ Covered (l + n - 1) := fun h => hcov ⟨_, h⟩
      have hex : ∃ x ∈ S, ∀ p : ℕ, l ≤ p → p < l + n → a p ≠ x := by
        by_contra! h
        apply hnot
        exact ⟨by omega, by omega, fun x hx => by
          obtain ⟨p, hp, hp', hpx⟩ := h x hx
          exact ⟨p, hp, by omega, hpx⟩⟩
      obtain ⟨x, hx, hx'⟩ := hex
      have herase : (S.erase x).card = r - 1 := by
        simpa only [hcard] using Finset.card_erase_of_mem hx
      have hsmall := ih (r - 1) (by omega) hl (S.erase x) herase
        (fun j hj hj' => Finset.mem_erase.mpr ⟨hx' j hj hj', hblock j hj hj'⟩)
      rw [show r - 1 + 1 = r by omega] at hsmall
      rw [pow_succ]
      omega

/-- If every natural number occurs, an interval containing at most r distinct labels
has length at most 2^(r+1)-2. -/
theorem block_length_le_pow_of_surjective (hsurj : Function.Surjective a)
    {r l n : ℕ} (hl : 1 ≤ l) (hcard : ((Finset.Ico l (l + n)).image a).card ≤ r) :
    n ≤ 2 ^ (r + 1) - 2 := by
  have hunbounded (i r : ℕ) : ∃ j, i ≤ j ∧ r < a j := by
    let B := (Finset.range i).sup a
    obtain ⟨j, hj⟩ := hsurj (max r B + 1)
    refine ⟨j, ?_, by rw [hj]; omega⟩
    by_contra! hji
    have hle : a j ≤ B := Finset.le_sup (f := a) (Finset.mem_range.mpr hji)
    omega
  let S := (Finset.Ico l (l + n)).image a
  exact (block_length_le_pow_of_unbounded hunbounded S.card hl S rfl
    (fun j hj hj' => Finset.mem_image_of_mem a (Finset.mem_Ico.mpr ⟨hj, hj'⟩))).trans
      (Nat.sub_le_sub_right (Nat.pow_le_pow_right (by decide)
        (Nat.add_le_add_right hcard 1)) 2)

lemma avoidance (a : ℕ → ℕ)
    (small : ∀ F : Finset ℕ, ∃ M : ℕ, ∀ s : ℕ, 1 ≤ s →
      ∃ i : ℕ, s ≤ i ∧ i < s + M ∧ a i ∉ F)
    (repeatBound : ∀ i j : ℕ, 1 ≤ i → i < j → a i = a j → a (j+1) ≤ j-i)
    (L : ℕ) (F : Finset ℕ) :
    ∃ N : ℕ, ∀ s : ℕ, 1 ≤ s → ∃ u : ℕ, s ≤ u ∧ u ≤ s + N ∧
      ∀ i : ℕ, u ≤ i → i < u + L → a i ∉ F := by
  classical
  induction L generalizing F with
  | zero =>
    exact ⟨0, fun s _ => ⟨s, le_rfl, by simp, fun i hsi hi => by omega⟩⟩
  | succ L shorter =>
    by_cases hL : L = 0
    · subst L
      obtain ⟨M, hM⟩ := small F
      refine ⟨M, fun s hs => ?_⟩
      obtain ⟨u, hsu, hu, havoid⟩ := hM s hs
      refine ⟨u, hsu, hu.le, fun i hui hi => ?_⟩
      have : i = u := by omega
      simpa only [this] using havoid
    · suffices bounded : ∀ r (G : Finset ℕ), G.card ≤ r →
          ∃ N : ℕ, ∀ s : ℕ, 1 ≤ s → ∃ u : ℕ, s ≤ u ∧ u ≤ s + N ∧
            ∀ i : ℕ, u ≤ i → i < u + L.succ → a i ∉ G by
        exact bounded F.card F le_rfl
      intro r
      induction r with
      | zero =>
        intro G hG
        have hEmpty : G = ∅ := Finset.card_eq_zero.mp (Nat.eq_zero_of_le_zero hG)
        subst G
        exact ⟨0, fun s _ => ⟨s, le_rfl, by simp, by simp⟩⟩
      | succ r fewer =>
        intro G hG
        have eraseBounds (x : ℕ) : ∃ N : ℕ, x ∈ G →
            ∀ s : ℕ, 1 ≤ s → ∃ u : ℕ, s ≤ u ∧ u ≤ s + N ∧
              ∀ i : ℕ, u ≤ i → i < u + L.succ → a i ∉ G.erase x := by
          by_cases hx : x ∈ G
          · have hcard := Finset.card_erase_lt_of_mem hx
            obtain ⟨N, hN⟩ := fewer (G.erase x) (by omega)
            exact ⟨N, fun _ => hN⟩
          · exact ⟨0, fun h => (hx h).elim⟩
        choose b hb using eraseBounds
        let d := G.sup b + L.succ
        obtain ⟨M, hM⟩ := shorter (G ∪ Finset.range (d + 1))
        refine ⟨d + 1 + M, fun s hs => ?_⟩
        by_contra hnone
        have hits (w : ℕ) (hsw : s ≤ w) (hw : w ≤ s + (d + 1 + M)) :
            ∃ i : ℕ, w ≤ i ∧ i < w + L.succ ∧ a i ∈ G := by
          by_contra h
          apply hnone
          refine ⟨w, hsw, hw, fun i hwi hi himem => ?_⟩
          exact h ⟨i, hwi, hi, himem⟩
        obtain ⟨u, hsu, hu, havoid⟩ := hM (s + d + 1) (by omega)
        let j := u - 1
        have hj : j + 1 = u := by dsimp [j]; omega
        obtain ⟨k, hjk, hk, hkG⟩ := hits j (by omega) (by omega)
        have hkj : k = j := by
          by_contra h
          have hku : u ≤ k := by omega
          have hk' : k < u + L := by omega
          exact havoid k hku hk' (Finset.mem_union.mpr (Or.inl hkG))
        have hx : a j ∈ G := hkj ▸ hkG
        have hb_le : b (a j) ≤ G.sup b := Finset.le_sup (f := b) hx
        have hsj : s ≤ j - d := by omega
        obtain ⟨w, hjw, hw, havoidErase⟩ := hb (a j) hx (j - d) (by omega)
        obtain ⟨i, hwi, hi, hiG⟩ := hits w (by omega) (by
          dsimp [d] at *
          omega)
        have hi_eq : a i = a j := by
          by_contra h
          exact havoidErase i hwi hi (Finset.mem_erase.mpr ⟨h, hiG⟩)
        have hij : i < j := by dsimp [d] at *; omega
        have hrepeat := repeatBound i j (by omega) hij hi_eq
        have hval : a u < d + 1 := by rw [← hj]; omega
        exact havoid u le_rfl (by omega)
          (Finset.mem_union.mpr (Or.inr (Finset.mem_range.mpr hval)))

private lemma repeatBound (i j : ℕ) (hi : 1 ≤ i) (hij : i < j)
    (heq : a i = a j) : a (j + 1) ≤ j - i := by
  let S := (Finset.Ico i j).image a
  have hmem : a (j + 1) ∈ Finset.Icc 1 S.card :=
    next_mem_Icc_of_repeat hi le_rfl hij heq (fun k hik hkj => by
      by_cases hk : k = j
      · rw [hk, ← heq]
        exact Finset.mem_image_of_mem a (Finset.mem_Ico.mpr ⟨le_rfl, hij⟩)
      · exact Finset.mem_image_of_mem a (Finset.mem_Ico.mpr
          ⟨hik, lt_of_le_of_ne hkj hk⟩))
  have hcard : S.card ≤ j - i := by
    simpa only [Nat.card_Ico] using (Finset.card_image_le : S.card ≤ (Finset.Ico i j).card)
  exact (Finset.mem_Icc.mp hmem).2.trans hcard

private lemma smallAlphabet
    (recurs : ∀ x T : ℕ, ∃ i : ℕ, T < i ∧ a i = x) (F : Finset ℕ) :
    ∃ M : ℕ, ∀ s : ℕ, 1 ≤ s → ∃ i : ℕ, s ≤ i ∧ i < s + M ∧ a i ∉ F := by
  have unbounded (i r : ℕ) : ∃ j, i ≤ j ∧ r < a j := by
    obtain ⟨j, hj, hjr⟩ := recurs (r + 1) i
    exact ⟨j, hj.le, by rw [hjr]; omega⟩
  refine ⟨2 ^ (F.card + 1) - 2 + 1, fun s hs => ?_⟩
  by_contra! h
  have hbound := block_length_le_pow_of_unbounded unbounded F.card hs F rfl h
  omega

private lemma card_le_follower_of_gap {u v i p : ℕ}
    (hu : 1 ≤ u) (hv : v ≤ i) (hp : 1 ≤ p) (hpi : p < i) (hprev : a p = a i)
    (hgap : ∀ j, u ≤ j → j < i → a j ≠ a i) :
    ((Finset.Ico u v).image a).card ≤ a (i + 1) := by
  obtain ⟨n, rfl⟩ : ∃ n, i = n + 1 := ⟨i - 1, by omega⟩
  let rest := (build n).tail
  have hlength : rest.length = n := by simp [rest]
  have hindex : n - p < rest.length := by omega
  have hget : rest[n - p] = a (n + 1) := by
    change ((build n).tail)[n - p] = a (n + 1)
    rw [getElem_build_tail, show n - (n - p) = p by omega, hprev]
  have hrepeat : a (n + 1) ∈ rest := hget ▸ List.getElem_mem hindex
  have hskip : n + 1 - u ≤ rest.idxOf (a (n + 1)) := by
    by_contra! hidx
    have hbefore : rest.idxOf (a (n + 1)) < rest.length :=
      List.idxOf_lt_length_of_mem hrepeat
    have heq : rest[rest.idxOf (a (n + 1))] = a (n + 1) :=
      List.getElem_idxOf hbefore
    change ((build n).tail)[rest.idxOf (a (n + 1))] = _ at heq
    rw [getElem_build_tail] at heq
    exact hgap _ (by omega) (by omega) heq
  rw [a_succ_succ, ← a_cons_build_tail n]
  change ((Finset.Ico u v).image a).card ≤
    (if a (n + 1) ∈ rest then
      (a (n + 1) :: rest.take (rest.idxOf (a (n + 1)) + 1)).toFinset.card else 0)
  rw [if_pos hrepeat]
  apply Finset.card_le_card
  intro x hx
  obtain ⟨j, hj, rfl⟩ := Finset.mem_image.mp hx
  have ⟨huj, hjv⟩ := Finset.mem_Ico.mp hj
  have htake : n - j < (rest.take (rest.idxOf (a (n + 1)) + 1)).length := by
    simp only [List.length_take]
    omega
  have hread :
      (rest.take (rest.idxOf (a (n + 1)) + 1))[n - j] = a j := by
    rw [List.getElem_take]
    change ((build n).tail)[n - j] = a j
    rw [getElem_build_tail, show n - (n - j) = j by omega]
  exact List.mem_toFinset.mpr (List.mem_cons_of_mem _ (hread ▸ List.getElem_mem htake))

/-- If every label recurs, each label has arbitrarily large followers. -/
lemma highFollowers
    (recurs : ∀ x T : ℕ, ∃ i : ℕ, T < i ∧ a i = x) (x K : ℕ) :
    ∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ K < a (i + 1) := by
  let L : ℕ := 2 ^ (K + 1) - 2 + 1
  obtain ⟨p, hp, hpx⟩ := recurs x 0
  obtain ⟨_, havoid⟩ := avoidance a (smallAlphabet recurs) repeatBound L {x}
  obtain ⟨u, hpu, _, hwindow⟩ := havoid (p + 1) (by omega)
  have hu : 1 ≤ u := by omega
  have hreturn : ∃ i, u ≤ i ∧ a i = x := by
    obtain ⟨i, hui, hix⟩ := recurs x u
    exact ⟨i, hui.le, hix⟩
  let i := Nat.find hreturn
  have ⟨hui, hix⟩ : u ≤ i ∧ a i = x := Nat.find_spec hreturn
  have huv : u + L ≤ i := by
    by_contra! h
    exact hwindow i hui h (Finset.mem_singleton.mpr hix)
  have hgap (j : ℕ) (huj : u ≤ j) (hji : j < i) : a j ≠ a i := by
    rw [hix]
    intro hjx
    exact Nat.find_min hreturn hji ⟨huj, hjx⟩
  have hlower := card_le_follower_of_gap hu huv (by omega) (by omega)
    (hpx.trans hix.symm) hgap
  have hsurj : Function.Surjective a := fun y => by
    obtain ⟨j, _, hj⟩ := recurs y 0
    exact ⟨j, hj⟩
  refine ⟨i, by omega, hix, ?_⟩
  by_contra! h
  have hupper := block_length_le_pow_of_surjective hsurj hu (hlower.trans h)
  exact (Nat.not_succ_le_self _) hupper

private lemma a_succ_eq_zero_of_first {i : ℕ} (hi : 1 ≤ i)
    (hfirst : ∀ j, 1 ≤ j → j < i → a j ≠ a i) :
    a (i + 1) = 0 := by
  obtain ⟨n, rfl⟩ : ∃ n, i = n + 1 := ⟨i - 1, by omega⟩
  rw [a_succ_succ, ← a_cons_build_tail n]
  apply if_neg
  intro hmem
  obtain ⟨j, hj, hj'⟩ := List.mem_iff_getElem.mp hmem
  rw [getElem_build_tail] at hj'
  have hjn : j < n := by simpa using hj
  exact hfirst (n - j) (by omega) (by omega) hj'

private lemma a_succ_succ_eq_one_of_adjacent {i : ℕ} (hi : 1 ≤ i)
    (heq : a i = a (i + 1)) : a (i + 1 + 1) = 1 := by
  obtain ⟨n, rfl⟩ : ∃ n, i = n + 1 := ⟨i - 1, by omega⟩
  rw [a_succ_succ (n + 1)]
  change next (a (n + 1 + 1) :: build n) = 1
  rw [← heq, ← a_cons_build_tail n]
  simp [next]

private lemma exists_pair_of_ge_two (h₂ : H2)
    (hfollowers : ∀ x Y : ℕ, ∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ Y < a (i + 1))
    (x y : ℕ) (hy : 2 ≤ y) :
    ∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ a (i + 1) = y := by
  have hdown (d : ℕ) :
      (∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ a (i + 1) = y + d) →
        ∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ a (i + 1) = y := by
    induction d with
    | zero => exact id
    | succ d ih =>
      intro h
      exact ih (h₂ x (y + d) (by omega) h)
  obtain ⟨i, hi, hix, hiy⟩ := hfollowers x y
  exact hdown (a (i + 1) - y) ⟨i, hi, hix, by omega⟩

lemma assembly (h₁ : H1) (h₂ : H2)
    (hfollowers : ∀ x Y : ℕ, ∃ i : ℕ, 1 ≤ i ∧ a i = x ∧ Y < a (i + 1)) :
    type_of% @OMA.S_oeis_a268755.main := by
  intro x y hxy
  by_cases hy : 2 ≤ y
  · exact exists_pair_of_ge_two h₂ hfollowers x y hy
  have hy01 : y = 0 ∨ y = 1 := by omega
  rcases hy01 with rfl | rfl
  · classical
    have hex : ∃ i, 1 ≤ i ∧ a i = x := by
      obtain ⟨i, hi, hix⟩ := h₁ x 0
      exact ⟨i, by omega, hix⟩
    obtain ⟨hi, hix⟩ := Nat.find_spec hex
    refine ⟨Nat.find hex, hi, hix, a_succ_eq_zero_of_first hi ?_⟩
    intro j hj hj' hjeq
    have hle := Nat.find_min' hex ⟨hj, hjeq.trans hix⟩
    exact (not_le_of_gt hj') hle
  · have hx : x ≠ 1 := fun h => hxy (by simp [h])
    have hex : ∃ i, 1 ≤ i ∧ a i = x ∧ a (i + 1) = x := by
      by_cases hx0 : x = 0
      · subst x
        exact ⟨1, by decide, rfl, rfl⟩
      · exact exists_pair_of_ge_two h₂ hfollowers x x (by omega)
    obtain ⟨i, hi, hix, hix'⟩ := hex
    exact ⟨i + 1, by omega, hix', a_succ_succ_eq_one_of_adjacent hi (hix.trans hix'.symm)⟩

theorem main : H1 → H2 → type_of% @OMA.S_oeis_a268755.main := by
  intro h₁ h₂
  exact assembly h₁ h₂ (highFollowers h₁)

end OMA.R_oeis_a268755_R1
