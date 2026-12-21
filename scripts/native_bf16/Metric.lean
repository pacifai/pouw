import Std

/-! A component is represented by its potential values and a path witness for
each terminal. The caller assigns edges to components without double charging.
Lengths and potential values can be scaled to common integer units. -/

namespace BF16Metric

def delta (x y : Nat) := (x - y) + (y - x)

/-- A path from z to x with potential range [lo, hi] and length d.
Each added edge has length at least its absolute potential change. -/
inductive Path (z : Nat) : Nat → Nat → Nat → Nat → Prop
  | root : Path z z z z 0
  | edge {x lo hi d y w} (prev : Path z x lo hi d) (step : delta x y ≤ w) :
      Path z y (min lo y) (max hi y) (d + w)

theorem path_range {z x lo hi d : Nat} (p : Path z x lo hi d) :
    lo ≤ z ∧ z ≤ hi ∧ lo ≤ x ∧ x ≤ hi ∧ 2 * (hi - lo) ≤ d + delta z x := by
  induction p with
  | root => simp [delta]
  | edge _ step ih =>
    unfold delta at *
    omega

/-- Extend the path by attaching edges in outward order. Each starts at
some potential in the range already covered. -/
inductive Attach (lo hi d : Nat) : Nat → Nat → Nat → Prop
  | start : Attach lo hi d lo hi d
  | edge {a c e x y w} (prev : Attach lo hi d a c e)
      (fromRange : a ≤ x ∧ x ≤ c) (step : delta x y ≤ w) :
      Attach lo hi d (min a y) (max c y) (e + w)

/-- Relative to a terminal path, each off-path edge can increase the
potential range by at most its length. -/
theorem detour {z x lo hi d a c e : Nat} (p : Path z x lo hi d)
    (rest : Attach lo hi d a c e) :
    a ≤ z ∧ z ≤ c ∧ a ≤ x ∧ x ≤ c ∧
    2 * (c - a) + d ≤ 2 * e + delta z x := by
  induction rest with
  | start =>
    have := path_range p
    omega
  | edge _ _ step ih =>
    unfold delta at step
    omega

private theorem spread {b c : Nat} (x : Nat) (xs : List Nat)
    (apart : (x :: xs).Pairwise fun v w => v + b ≤ w)
    (cap : ∀ v ∈ x :: xs, v ≤ c) : x + xs.length * b ≤ c := by
  induction xs generalizing x with
  | nil => simpa using cap x (by simp)
  | cons y ys ih =>
    obtain ⟨first, tail⟩ := List.pairwise_cons.mp apart
    have := first y (by simp)
    have := ih y tail (fun v hv => cap v (List.mem_cons_of_mem _ hv))
    rw [List.length_cons, Nat.succ_mul ys.length b]
    omega

/-- The excess of the full range over the mandatory terminal spacing
pays for wider gaps and for a root beyond either end. -/
theorem near {b a c z : Nat} (x : Nat) (xs : List Nat)
    (apart : (x :: xs).Pairwise fun v w => v + b ≤ w)
    (range : ∀ v ∈ x :: xs, a ≤ v ∧ v ≤ c)
    (root : a ≤ z ∧ z ≤ c) :
    ∃ v ∈ x :: xs, 2 * delta z v + 2 * (xs.length * b) ≤ b + 2 * (c - a) := by
  induction xs generalizing x a with
  | nil =>
    have := range x (by simp)
    exact ⟨x, by simp, by simp only [List.length_nil, Nat.zero_mul, delta]; omega⟩
  | cons y ys ih =>
    have hx := range x (by simp)
    obtain ⟨first, tail⟩ := List.pairwise_cons.mp apart
    have hxy := first y (by simp)
    have hy := spread y ys tail (fun v hv => (range v (List.mem_cons_of_mem _ hv)).2)
    rw [List.length_cons, Nat.succ_mul ys.length b]
    by_cases h : y ≤ z
    · have cover : ∀ v ∈ y :: ys, x + b ≤ v ∧ v ≤ c :=
        fun v hv => ⟨first v hv, (range v (List.mem_cons_of_mem _ hv)).2⟩
      obtain ⟨v, hv, close⟩ := ih y tail cover ⟨by omega, root.2⟩
      exact ⟨v, List.mem_cons_of_mem _ hv, by omega⟩
    · by_cases side : 2 * z ≤ x + y
      · exact ⟨x, by simp, by unfold delta; omega⟩
      · exact ⟨y, by simp, by unfold delta; omega⟩

/-- A long path, including the other edges that complete its component. -/
def LongTail (b z x a c e : Nat) : Prop :=
  ∃ lo hi d, Path z x lo hi d ∧ Attach lo hi d a c e ∧ 5 * b ≤ 2 * d

theorem component {b z a c e : Nat} (xs : List Nat)
    (apart : xs.Pairwise fun v w => v + b ≤ w)
    (paths : ∀ v ∈ xs, LongTail b z v a c e) : xs.length * b ≤ e := by
  cases xs with
  | nil => simp
  | cons x xs =>
    have cover : ∀ v ∈ x :: xs, a ≤ v ∧ v ≤ c := by
      intro v hv
      obtain ⟨_, _, _, p, rest, _⟩ := paths v hv
      obtain ⟨_, _, low, high, _⟩ := detour p rest
      exact ⟨low, high⟩
    obtain ⟨_, _, _, p, rest, _⟩ := paths x (by simp)
    obtain ⟨low, high, _⟩ := detour p rest
    obtain ⟨v, hv, close⟩ := near x xs apart cover ⟨low, high⟩
    obtain ⟨_, _, _, q, others, radius⟩ := paths v hv
    have long := detour q others
    have wide := spread x xs apart (fun w hw => (cover w hw).2)
    have start := cover x (by simp)
    rw [List.length_cons, Nat.succ_mul]
    omega

/-- Two adjacent terminals bracket the root's projection in the ideal
spacing. d is extra trunk length and w is all off-trunk length. -/
theorem adjacent {b u d w a m n x y z : Nat}
    (slot : u ≤ x ∧ x ≤ u + b)
    (left : u ≤ y + m ∧ y ≤ u + d + m)
    (right : u + b ≤ z + n ∧ z ≤ u + b + d + n)
    (separate : a + m + n ≤ w) :
    a + m + delta y x + (a + n + delta z x) ≤ b + 2 * d + 2 * w := by
  unfold delta
  omega

/-- A component of q+1 terminals. The trunk joins the extreme terminals
and has length q*b+d. The root has trunk coordinate x and height a.
Terminals have trunk coordinates t and heights h. When two projections
coincide their distance is bounded by w. Distinct projections use
disjoint off-trunk paths. -/
theorem trunk_count {b q d w a x : Nat} (t h : Nat → Nat)
    (root : x ≤ q * b + d ∧ a ≤ w)
    (last : t q = q * b + d ∧ h q = 0)
    (slot : ∀ i ≤ q, i * b ≤ t i + h i ∧ t i ≤ i * b + d + h i)
    (far : ∀ i ≤ q, 3 * b ≤ 2 * (a + h i + delta (t i) x))
    (rootMeet : ∀ i ≤ q, t i = x → 3 * b ≤ 2 * w)
    (pairMeet : ∀ i < q, t i = t (i + 1) → b ≤ w)
    (separate : ∀ i < q, t i ≠ x → t (i + 1) ≠ x → t i ≠ t (i + 1) →
      a + h i + h (i + 1) ≤ w) :
    (q + 1) * b ≤ q * b + d + w := by
  rw [Nat.succ_mul]
  apply Decidable.byContradiction
  intro small
  have pos : 0 < b := by omega
  have inside : x < q * b := by
    have := far q (Nat.le_refl _)
    unfold delta at this
    omega
  let i := x / b
  have hi : i < q := (Nat.div_lt_iff_lt_mul pos).mpr inside
  have lo : i * b ≤ x := Nat.div_mul_le_self x b
  have up : x < (i + 1) * b := (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self i)
  have sep := separate i hi (fun eq => by have := rootMeet i (by omega) eq; omega)
    (fun eq => by have := rootMeet (i+1) hi eq; omega)
    (fun eq => by have := pairMeet i hi eq; omega)
  have right := slot (i+1) hi
  rw [Nat.succ_mul] at up right
  have := adjacent ⟨lo, Nat.le_of_lt up⟩ (slot i (by omega)) right sep
  have := far i (by omega)
  have := far (i+1) hi
  omega

/-- An edge of length g costs at most the baseline a plus (g-a)₊.
Each arithmetic gate supplies one edge, including zero-length edges. -/
theorem aggregate (b a : Nat) (cs : List (Nat × Nat)) (gates : List Nat)
    (bounds : ∀ c ∈ cs, c.1 * b ≤ c.2)
    (unique : (cs.map Prod.snd).sum ≤ gates.sum) :
    (cs.map Prod.fst).sum * b ≤ gates.length * a + (gates.map (· - a)).sum := by
  have count : (cs.map Prod.fst).sum * b ≤ (cs.map Prod.snd).sum := by
    clear unique
    induction cs with
    | nil => simp
    | cons c cs ih =>
      have := bounds c (by simp)
      have := ih (fun x hx => bounds x (List.mem_cons_of_mem _ hx))
      simp only [List.map_cons, List.sum_cons, Nat.add_mul]
      omega
  apply Nat.le_trans (Nat.le_trans count unique)
  clear unique
  induction gates with
  | nil => simp
  | cons g gates ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    omega

end BF16Metric
