import Std

/-! The circuit-to-slot assignment and its compatibility relation are
premises. The counting argument allows arbitrary reuse across outputs. -/

namespace Sharing

variable {S : Type} {N : Nat}

def total (xs : List S) (price : S → Nat) := (xs.map price).sum

private theorem distribute (xs : List S) (p q : S → Nat) :
    total xs (fun s => p s + q s) = total xs p + total xs q := by
  induction xs with
  | nil => rfl
  | cons s xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    omega

private theorem cap (xs : List S) (p : S → Nat) (b : Nat)
    (h : ∀ s ∈ xs, p s ≤ b) : total xs p ≤ xs.length * b := by
  induction xs with
  | nil => simp [total]
  | cons s xs ih =>
    have hu := ih (fun u hu => h u (by simp [hu]))
    have hs := h s (by simp)
    simp only [total, List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul] at *
    omega

private theorem one_bin (xs : List S) (price : S → Nat) (scale : Nat)
    (h : ∀ s ∈ xs, price s * xs.length ≤ scale) : total xs price ≤ scale := by
  have hp : ∀ ys, total ys (fun s => price s * xs.length) = total ys price * xs.length := by
    intro ys
    induction ys with
    | nil => simp [total]
    | cons s ys ih =>
      simp only [total, List.map_cons, List.sum_cons, Nat.add_mul] at *
      rw [ih]
  have hc := cap xs _ _ h
  rw [hp, Nat.mul_comm (total xs price)] at hc
  cases xs with
  | nil => exact Nat.zero_le _
  | cons => exact Nat.le_of_mul_le_mul_left hc (by simp)

private theorem singleton_sum {A : Type} [DecidableEq A] (ls : List A) (a : A) (p : Nat)
    (uniq : ls.Nodup) :
    total ls (fun x => if a = x then p else 0) = if a ∈ ls then p else 0 := by
  induction ls with
  | nil => simp [total]
  | cons x xs ih =>
    obtain ⟨hx, hd⟩ := List.nodup_cons.mp uniq
    change (if a = x then p else 0) + total xs (fun y => if a = y then p else 0) = _
    rw [ih hd]
    by_cases h : a = x
    · subst x; simp [hx]
    · simp [h]

def uses (xs : List S) (gate : S → Fin N) (g : Fin N) :=
  xs.filter (fun s => decide (gate s = g))

private theorem group_sum (xs : List S) (gate : S → Fin N) (price : S → Nat) :
    total (List.finRange N) (fun g => total (uses xs gate g) price) = total xs price := by
  induction xs with
  | nil =>
    have h := cap (List.finRange N) (fun g => total (uses [] gate g) price) 0
      (fun _ _ => Nat.zero_le 0)
    change _ = 0
    simpa only [Nat.mul_zero, Nat.le_zero] using h
  | cons s xs ih =>
    have step : (fun g => total (uses (s :: xs) gate g) price) =
        fun g => (if gate s = g then price s else 0) + total (uses xs gate g) price := by
      funext g
      by_cases h : gate s = g <;> simp [total, uses, h]
    rw [step, distribute, singleton_sum _ _ _ (List.nodup_finRange _), ih]
    simp [total]

/-- Each slot consumes part of the cost of one gate. A slot whose
gate is used at most c times may claim at most scale / c. -/
theorem weighted_bound (xs : List S) (gate : S → Fin N) (price limit : S → Nat) (scale : Nat)
    (reuse : ∀ s ∈ xs, (uses xs gate (gate s)).length ≤ limit s)
    (valid : ∀ s ∈ xs, price s * limit s ≤ scale) :
    total xs price ≤ N * scale := by
  rw [← group_sum xs gate price]
  have h : ∀ g, total (uses xs gate g) price ≤ scale := by
    intro g
    apply one_bin
    intro s hs
    obtain ⟨hs, h⟩ := List.mem_filter.mp hs
    have e : gate s = g := of_decide_eq_true h
    rw [← e]
    exact Nat.le_trans (Nat.mul_le_mul_left _ (reuse s hs)) (valid s hs)
  simpa only [List.length_finRange] using cap (List.finRange N) _ scale (fun g _ => h g)

/-- Each output uses any particular gate at most once. For every slot,
the label admits all outputs that can use the same gate as that slot. -/
theorem label_bound {O L : Type} (xs : List S) (gate : S → Fin N) (owner : S → O)
    (label : S → L) (possible : L → List O) (price : S → Nat) (scale : Nat)
    (unique : ∀ g, ((uses xs gate g).map owner).Nodup)
    (compatible : ∀ s ∈ xs, ∀ t ∈ xs, gate t = gate s → owner t ∈ possible (label s))
    (valid : ∀ s ∈ xs, price s * (possible (label s)).length ≤ scale) :
    total xs price ≤ N * scale := by
  refine weighted_bound xs gate price (fun s => (possible (label s)).length) scale ?_ valid
  intro s hs
  have sub : (uses xs gate (gate s)).map owner ⊆ possible (label s) := by
    intro o ho
    obtain ⟨t, ht, rfl⟩ := List.mem_map.mp ho
    obtain ⟨ht, ht'⟩ := List.mem_filter.mp ht
    exact compatible s hs t ht (of_decide_eq_true ht')
  simpa only [List.length_map] using (unique _).length_le_of_subset sub

/-- If the label is a property of the gate itself, count it once. -/
theorem distinct_labels {L : Type} (needed : List L) (label : Fin N → L)
    (distinct : needed.Nodup) (realized : ∀ x ∈ needed, ∃ g, label g = x) :
    needed.length ≤ N := by
  have sub : needed ⊆ (List.finRange N).map label := by
    intro x hx
    obtain ⟨g, hg⟩ := realized x hx
    exact List.mem_map.mpr ⟨g, List.mem_finRange g, hg⟩
  simpa only [List.length_map, List.length_finRange] using distinct.length_le_of_subset sub

/-- A price schedule in common integer units. Price zero is never charged. -/
def dropAt (p : Nat → Nat) (j : Nat) := p j - p (j + 1)

def atMost (qs : List Nat) (j : Nat) := (qs.filter (fun q => decide (q ≤ j))).length

theorem telescope (p : Nat → Nat) (down : ∀ j, 0 < j → p (j + 1) ≤ p j)
    (q n : Nat) (pos : 0 < q) (hi : q ≤ n) :
    p q = p n + total (List.range n) (fun j => if q ≤ j then dropAt p j else 0) := by
  have h : p (min q n) = p n + total (List.range n) (fun j => if q ≤ j then dropAt p j else 0) := by
    clear hi
    induction n with
    | zero => simp [total]
    | succ n ih =>
      simp only [total, List.range_succ, List.map_append, List.sum_append, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero] at *
      by_cases hqn : q ≤ n
      · have hp := down n (by omega)
        rw [ite_eq_left hqn, Nat.min_eq_left (by omega), dropAt]
        rw [Nat.min_eq_left hqn] at ih
        omega
      · rw [ite_eq_right hqn, Nat.min_eq_right (by omega)]
        rw [Nat.min_eq_right (by omega)] at ih
        omega
  rwa [Nat.min_eq_left hi] at h

theorem price_sum (p : Nat → Nat) (down : ∀ j, 0 < j → p (j + 1) ≤ p j)
    (qs : List Nat) (n : Nat) (bounds : ∀ q ∈ qs, 0 < q ∧ q ≤ n) :
    total qs p = qs.length * p n +
      total (List.range n) (fun j => atMost qs j * dropAt p j) := by
  induction qs with
  | nil =>
    have h := cap (List.range n) (fun j => atMost [] j * dropAt p j) 0
      (by simp [atMost])
    simp only [Nat.mul_zero, Nat.le_zero] at h
    rw [h]
    simp [total]
  | cons q qs ih =>
    have step : (fun j => atMost (q :: qs) j * dropAt p j) =
        fun j => (if q ≤ j then dropAt p j else 0) + atMost qs j * dropAt p j := by
      funext j
      by_cases h : q ≤ j
      · simp [atMost, h, Nat.add_mul, Nat.add_comm]
      · simp [atMost, h]
    obtain ⟨pos, hi⟩ := bounds q (by simp)
    change p q + total qs p = _
    rw [step, distribute, ih (fun t ht => bounds t (by simp [ht])),
      List.length_cons, Nat.succ_mul, telescope p down q n pos hi]
    omega

private theorem mono (xs : List S) (p q : S → Nat)
    (h : ∀ s ∈ xs, p s ≤ q s) : total xs p ≤ total xs q := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons s xs ih =>
    exact Nat.add_le_add (h s (by simp)) (ih fun t ht => h t (by simp [ht]))

/-- A certified minimum number of slots at each reuse threshold suffices.
The term for threshold zero vanishes since all multiplicities are positive. -/
theorem threshold_bound (xs : List S) (gate : S → Fin N) (limit : S → Nat)
    (p lower : Nat → Nat) (scale n : Nat)
    (down : ∀ j, 0 < j → p (j + 1) ≤ p j)
    (reuse : ∀ s ∈ xs, (uses xs gate (gate s)).length ≤ limit s)
    (bounds : ∀ s ∈ xs, 0 < limit s ∧ limit s ≤ n)
    (valid : ∀ j, 0 < j → j ≤ n → p j * j ≤ scale)
    (counts : ∀ j < n, lower j ≤ atMost (xs.map limit) j) :
    xs.length * p n + total (List.range n) (fun j => lower j * dropAt p j) ≤ N * scale := by
  have hprice := weighted_bound xs gate (p ∘ limit) limit scale reuse (fun s hs =>
    valid (limit s) (bounds s hs).1 (bounds s hs).2)
  have eq : total xs (p ∘ limit) = total (xs.map limit) p := by simp [total]
  have honest : ∀ q ∈ xs.map limit, 0 < q ∧ q ≤ n := by
    intro q hq
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hq
    exact bounds s hs
  rw [eq, price_sum p down _ n honest, List.length_map] at hprice
  apply Nat.le_trans _ hprice
  apply Nat.add_le_add_left
  apply mono
  intro j hj
  exact Nat.mul_le_mul_right _ (counts j (List.mem_range.mp hj))

/-- Floor reciprocal prices are valid at any scale, and exact when the
scale is divisible by each positive multiplicity up to n. -/
theorem reciprocal_bound (xs : List S) (gate : S → Fin N) (limit : S → Nat)
    (lower : Nat → Nat) (scale n : Nat)
    (reuse : ∀ s ∈ xs, (uses xs gate (gate s)).length ≤ limit s)
    (bounds : ∀ s ∈ xs, 0 < limit s ∧ limit s ≤ n)
    (counts : ∀ j < n, lower j ≤ atMost (xs.map limit) j) :
    xs.length * (scale / n) +
      total (List.range n) (fun j => lower j * (scale / j - scale / (j + 1))) ≤ N * scale :=
  threshold_bound xs gate limit (fun j => scale / j) lower scale n
    (fun j hj => Nat.div_le_div_left (Nat.le_succ j) hj)
    reuse bounds (fun j _ _ => Nat.div_mul_le_self scale j) counts

/-- A full ordered binary tree labels each internal occurrence by a gate.
No assumption about duplicate gate names is built into the tree. -/
inductive Tree (G : Type) where
  | leaf
  | join (left : Tree G) (gate : G) (right : Tree G)

namespace Tree

variable {G : Type}

def leaves : Tree G → Nat
  | .leaf => 1
  | .join l _ r => l.leaves + r.leaves

theorem positive (t : Tree G) : 0 < t.leaves := by
  induction t with
  | leaf => exact Nat.zero_lt_one
  | join l g r hl hr => simp only [leaves]; omega

/-- From leaf offset o, each join is labeled by the index of the last
leaf of its left child. The first right leaf has the next index. -/
def boundaries : Tree G → Nat → List (Nat × G)
  | .leaf, _ => []
  | .join l g r, o =>
    l.boundaries o ++ [(o + (l.leaves - 1), g)] ++ r.boundaries (o + l.leaves)

/-- The list of boundaries is the complete consecutive range in order. -/
theorem consecutive (t : Tree G) (o : Nat) :
    (t.boundaries o).map Prod.fst = List.range' o (t.leaves - 1) := by
  induction t generalizing o with
  | leaf => rfl
  | join l g r hl hr =>
    have h := l.positive
    have q := r.positive
    simp only [boundaries, List.map_append, List.map_cons, List.map_nil, hl, hr, leaves]
    rw [← List.range'_1_concat, Nat.sub_add_cancel h]
    have joined := List.range'_append (s := o) (m := l.leaves) (n := r.leaves - 1) (step := 1)
    rw [Nat.one_mul] at joined
    rw [joined, show l.leaves + (r.leaves - 1) = l.leaves + r.leaves - 1 by omega]

theorem unique_boundaries (t : Tree G) (o : Nat) :
    ((t.boundaries o).map Prod.fst).Nodup := by
  rw [consecutive]
  exact List.nodup_range'

theorem join_count (t : Tree G) (o : Nat) :
    (t.boundaries o).length = t.leaves - 1 := by
  simpa using congrArg List.length (t.consecutive o)

end Tree

namespace UnionGraph

abbrev Support (I : Type) := I → Prop

variable {I : Type}

def Small (s : Support I) : Prop := ∀ i j, s i → s j → i = j

def join (s t : Support I) : Support I := fun i => s i ∨ t i

/-- In topological order each step adds an empty or singleton support
at no cost, or a union containing at least two colors at cost one.
Earlier nodes stay available for reuse. Children need not be disjoint. -/
inductive Graph (I : Type) : List (Support I) → Nat → Prop where
  | empty : Graph I [] 0
  | small {xs n s} : Graph I xs n → Small s → Graph I (s :: xs) n
  | merge {xs n s t} : Graph I xs n → s ∈ xs → t ∈ xs → ¬ Small (join s t) →
      Graph I (join s t :: xs) (n + 1)

private theorem small_cover (needed : List (Support I))
    (h : ∀ s ∈ needed, Small s) :
    ∃ colors : List I, colors.length ≤ needed.length ∧ ∀ s ∈ needed, ∀ i, s i → i ∈ colors := by
  induction needed with
  | nil => exact ⟨[], by simp⟩
  | cons x xs ih =>
    obtain ⟨colors, len, cover⟩ := ih (fun s hs => h s (by simp [hs]))
    by_cases hx : ∃ i, x i
    · obtain ⟨i, hi⟩ := hx
      refine ⟨i :: colors, by simpa, ?_⟩
      intro s hs j hj
      rcases List.mem_cons.mp hs with rfl | hs
      · exact List.mem_cons.mpr (Or.inl (h s (by simp) j i hj hi))
      · exact List.mem_cons.mpr (Or.inr (cover s hs j hj))
    · refine ⟨colors, by simp; omega, ?_⟩
      intro s hs j hj
      rcases List.mem_cons.mp hs with rfl | hs
      · exact False.elim (hx ⟨j, hj⟩)
      · exact cover s hs j hj

/-- Backwards substitution of a shared gate replaces all of its occurrences
in the frontier at once. At most one additional wire is needed. -/
theorem cover {xs : List (Support I)} {n : Nat} (graph : Graph I xs n)
    (needed : List (Support I)) (available : ∀ s ∈ needed, s ∈ xs ∨ Small s) :
    ∃ colors : List I, colors.length ≤ needed.length + n ∧
      ∀ s ∈ needed, ∀ i, s i → i ∈ colors := by
  classical
  induction graph generalizing needed with
  | empty =>
    simpa using small_cover needed (fun s hs => (available s hs).resolve_left (by simp))
  | small _ hs ih =>
    apply ih needed
    intro s h
    rcases available s h with h | h
    · rcases List.mem_cons.mp h with rfl | h
      · exact Or.inr hs
      · exact Or.inl h
    · exact Or.inr h
  | @merge xs n s t _ hs ht _ ih =>
    by_cases present : join s t ∈ needed
    · let rest := needed.filter (fun u => decide (u ≠ join s t))
      have fewer : rest.length < needed.length :=
        List.length_filter_lt_length_iff_exists.mpr ⟨join s t, present, by simp⟩
      have old : ∀ u ∈ s :: t :: rest, u ∈ xs ∨ Small u := by
        intro u hu
        rcases List.mem_cons.mp hu with rfl | hu
        · exact Or.inl hs
        rcases List.mem_cons.mp hu with rfl | hu
        · exact Or.inl ht
        obtain ⟨hu, ne⟩ := List.mem_filter.mp hu
        rcases available u hu with h | h
        · exact Or.inl ((List.mem_cons.mp h).resolve_left (of_decide_eq_true ne))
        · exact Or.inr h
      obtain ⟨colors, len, covers⟩ := ih _ old
      simp only [List.length_cons] at len
      refine ⟨colors, by omega, ?_⟩
      intro u hu i hi
      by_cases hit : u = join s t
      · subst u
        rcases hi with hi | hi
        · exact covers s (by simp) i hi
        · exact covers t (by simp) i hi
      · exact covers u (by simp [rest, hu, hit]) i hi
    · have old : ∀ u ∈ needed, u ∈ xs ∨ Small u := by
        intro u hu
        rcases available u hu with h | h
        · rcases List.mem_cons.mp h with rfl | h
          · exact False.elim (present hu)
          · exact Or.inl h
        · exact Or.inr h
      obtain ⟨colors, len, covers⟩ := ih _ old
      exact ⟨colors, by omega, covers⟩

/-- A root containing every chosen color needs d−1 distinct charged
union steps, regardless of how their results are shared. -/
theorem many_merges {d n : Nat} {xs : List (Support (Fin d))} {root : Support (Fin d)}
    (graph : Graph (Fin d) xs n) (present : root ∈ xs) (all : ∀ i, root i) :
    d - 1 ≤ n := by
  obtain ⟨colors, len, covers⟩ := cover graph [root] (by simp [present])
  have sub : List.finRange d ⊆ colors := fun i _ => covers root (by simp) i (all i)
  have hd := (List.nodup_finRange _).length_le_of_subset sub
  rw [List.length_finRange] at hd
  simp only [List.length_cons, List.length_nil] at len
  omega

end UnionGraph

end Sharing
