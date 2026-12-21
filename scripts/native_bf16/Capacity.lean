import Std

/-! Finite counting for a fixed dataflow graph. The caller supplies the graph cut
and the fact that the target answers distinguish the chosen weight matrices. -/

namespace Capacity

private theorem finBound {a b : Nat} (f : Fin a → Fin b) (h : Function.Injective f) :
    a ≤ b := by
  have nodup : ((List.finRange a).map f).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange a).imp fun hne eq => hne (h eq))
  have sub : (List.finRange a).map f ⊆ List.finRange b :=
    fun _ _ => List.mem_finRange _
  simpa using nodup.length_le_of_subset sub

private def pair {a b : Nat} (x : Fin (2^a)) (y : Fin (2^b)) : Fin (2^(a+b)) :=
  ⟨2^a * y.val + x.val, by
    rw [Nat.pow_add]
    have m := Nat.mul_le_mul_left (2^a) y.isLt
    rw [Nat.mul_succ] at m
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left x.isLt _) m⟩

private theorem pair_eq {a b : Nat} {x x' : Fin (2^a)} {y y' : Fin (2^b)}
    (eq : pair x y = pair x' y') : x = x' ∧ y = y' := by
  have h : 2^a * y.val + x.val = 2^a * y'.val + x'.val := congrArg Fin.val eq
  have p : 2^a > 0 := Nat.pow_pos (by decide)
  constructor
  · apply Fin.ext
    have hmod := congrArg (· % (2^a)) h
    rw [Nat.mul_add_mod, Nat.mul_add_mod,
        Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt x'.isLt] at hmod
    exact hmod
  · apply Fin.ext
    have hdiv := congrArg (· / (2^a)) h
    rw [Nat.mul_add_div p, Nat.mul_add_div p,
        Nat.div_eq_of_lt x.isLt, Nat.div_eq_of_lt x'.isLt] at hdiv
    exact hdiv

/-- A row slice takes a probe and evaluates a fixed sequence of scalar gates.
Each gate gets all earlier results, plus its budget of weight-only bits. -/
inductive Slice (W Q V : Type) : Nat → Type where
  | empty : Slice W Q V 0
  | step {b : Nat} (prev : Slice W Q V b) (width : Nat)
      (incoming : W → Fin (2^width))
      (op : Q → List V → Fin (2^width) → V) : Slice W Q V (b + width)

variable {W Q V : Type} {b : Nat}

def Slice.eval {b : Nat} : Slice W Q V b → W → Q → List V
  | .empty, _, _ => []
  | .step prev _ incoming op, w, q =>
    let vs := prev.eval w q
    op q vs (incoming w) :: vs

def Slice.code {b : Nat} : Slice W Q V b → W → Fin (2^b)
  | .empty, _ => ⟨0, by decide⟩
  | .step prev _ incoming _, w => pair (prev.code w) (incoming w)

theorem Slice.equal_on_probes (s : Slice W Q V b) (w w' : W)
    (h : s.code w = s.code w') : s.eval w = s.eval w' := by
  induction s with
  | empty => funext q; rfl
  | step prev _ incoming op ih =>
    obtain ⟨hprev, hhere⟩ := pair_eq (x := prev.code w) (x' := prev.code w')
      (y := incoming w) (y' := incoming w') h
    funext q
    simp only [Slice.eval, ih hprev, hhere]

/-- The answer may depend on the query and on computed values, with no further
access to the weights. Each weight label must give a distinct response function. -/
theorem row_capacity {d : Nat} {Answer : Type} (s : Slice (Fin (2^d)) Q V b)
    (read : Q → List V → Answer) (target : Fin (2^d) → Q → Answer)
    (correct : ∀ w q, read q (s.eval w q) = target w q)
    (separates : Function.Injective target) : d ≤ b := by
  apply (Nat.pow_le_pow_iff_right (a := 2) (by decide)).mp
  apply finBound s.code
  intro w w' hw
  apply separates
  funext q
  rw [← correct, ← correct, s.equal_on_probes _ _ hw]

/-- Distinct required responses that each have a computed scalar producer
require at least as many gates, even if those values are immediately discarded. -/
theorem distinct_outputs {needed gates : Nat} {Response : Type}
    (target : Fin needed → Response) (distinct : Function.Injective target)
    (produced : Fin gates → Response) (present : ∀ i, ∃ g, produced g = target i) :
    needed ≤ gates := by
  let f := fun i => Classical.choose (present i)
  have hf : ∀ i, produced (f i) = target i := fun i => Classical.choose_spec (present i)
  apply finBound f
  intro i j hij
  exact distinct (by rw [← hf, ← hf, hij])

def total {I : Type} (indices : List I) (f : I → Nat) : Nat :=
  (indices.map f).sum

private theorem upper {I : Type} (indices : List I) (f : I → Nat) (c : Nat)
    (h : ∀ i, f i ≤ c) : total indices f ≤ indices.length * c := by
  induction indices with
  | nil => simp [total]
  | cons i is ih =>
    simp only [total, List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul] at *
    exact Nat.add_comm (f i) _ ▸ Nat.add_le_add ih (h i)

private theorem lower {I : Type} (indices : List I) (f : I → Nat) (c : Nat)
    (h : ∀ i, c ≤ f i) : indices.length * c ≤ total indices f := by
  induction indices with
  | nil => simp [total]
  | cons i is ih =>
    simp only [total, List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul] at *
    rw [Nat.add_comm _ c]
    exact Nat.add_le_add (h i) ih

private theorem swap {I J : Type} (rows : List I) (gates : List J) (f : I → J → Nat) :
    total rows (fun i => total gates (f i)) = total gates (fun j => total rows (fun i => f i j)) := by
  induction rows with
  | nil =>
    induction gates with
    | nil => rfl
    | cons j js ih => simp [total] at *
                      exact ih
  | cons i is ih =>
    change total gates (f i) + total is (fun r => total gates (f r)) = _
    rw [ih]
    clear ih
    induction gates with
    | nil => rfl
    | cons j js ht =>
      simp only [total, List.map_cons, List.sum_cons] at *
      omega

/-- Charge each bit entering a row slice to its consuming scalar gate.
The last premise caps how many such bits a single gate can account for
across all row slices. The sliced circuit need not itself be monotone. -/
theorem session_bound {rows gates d budget : Nat} {Answer : Type}
    (bits : Fin rows → Fin gates → Nat)
    (program : ∀ i, Slice (Fin (2^d)) Q V (total (List.finRange gates) (bits i)))
    (read : Fin rows → Q → List V → Answer)
    (target : Fin rows → Fin (2^d) → Q → Answer)
    (correct : ∀ i w q, read i q ((program i).eval w q) = target i w q)
    (separates : ∀ i, Function.Injective (target i))
    (cap : ∀ j, total (List.finRange rows) (fun i => bits i j) ≤ budget) :
    rows * d ≤ gates * budget := by
  have perRow := fun i => row_capacity (program i) (read i) (target i) (correct i) (separates i)
  have h := lower (List.finRange rows) _ d perRow
  rw [swap _ _ bits] at h
  simpa only [List.length_finRange] using Nat.le_trans h (upper (List.finRange gates) _ budget cap)

def digit (base x j : Nat) := (x / base^j) % base

private theorem digits_unique {base : Nat} (hb : 0 < base) (n : Nat) {x y : Nat}
    (hx : x < base^n) (hy : y < base^n)
    (h : ∀ j < n, digit base x j = digit base y j) : x = y := by
  induction n generalizing x y with
  | zero => simp at hx hy; omega
  | succ n ih =>
    have first : x % base = y % base := by simpa [digit] using h 0 (by omega)
    rw [Nat.pow_succ] at hx hy
    have rest : x / base = y / base := by
      apply ih ((Nat.div_lt_iff_lt_mul hb).mpr hx) ((Nat.div_lt_iff_lt_mul hb).mpr hy)
      intro j hj
      simpa only [digit, Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm base (base^j)]
        using h (j+1) (Nat.succ_lt_succ hj)
    calc
      x = x % base + base * (x / base) := (Nat.mod_add_div x base).symm
      _ = y % base + base * (y / base) := by rw [first, rest]
      _ = y := Nat.mod_add_div y base

/-- Each coordinate query reads one distinguishable alphabet entry.
It suffices to label any 2^d of the available matrices in radix order. -/
theorem impulse_separates {alphabet entries d : Nat} (hb : 0 < alphabet)
    (space : 2^d ≤ alphabet^entries) :
    Function.Injective (fun w : Fin (2^d) => fun j : Fin entries => digit alphabet w.val j.val) := by
  intro x y h
  apply Fin.ext
  exact digits_unique hb entries (Nat.lt_of_lt_of_le x.isLt space)
    (Nat.lt_of_lt_of_le y.isLt space) (fun j hj => congrFun h ⟨j, hj⟩)

/-- An impulse reads a weight digit. For example, 15 bits per weight fit a
subset of normal BF16 values. The operation budget is measured in bits. -/
theorem impulse_bound {rows gates d budget alphabet entries : Nat}
    (hb : 0 < alphabet) (space : 2^d ≤ alphabet^entries)
    (bits : Fin rows → Fin gates → Nat)
    (program : ∀ i, Slice (Fin (2^d)) (Fin entries) V (total (List.finRange gates) (bits i)))
    (read : Fin rows → Fin entries → List V → Nat)
    (correct : ∀ i w q, read i q ((program i).eval w q) = digit alphabet w.val q.val)
    (cap : ∀ j, total (List.finRange rows) (fun i => bits i j) ≤ budget) :
    rows * d ≤ gates * budget :=
  session_bound bits program read
    (fun _ w q => digit alphabet w.val q.val) correct (fun _ => impulse_separates hb space) cap

/-! A separate argument for one fixed weight matrix. Each final output has
an ancestor graph (cone). A gate outside that cone may occupy a dummy slot
listing just itself. The dummy contributes no excess degree. -/

structure Cone (gates : Nat) where
  inputs : Nat
  roots : List (Fin (inputs + gates))
  pred : Fin gates → List (Fin (inputs + gates))
  covered : ∀ v, v ∈ roots ∨ ∃ j, v ∈ pred j

variable {gates : Nat}

def Cone.excess (c : Cone gates) (g : Fin gates) : Nat := (c.pred g).length - 1

private theorem total_mono {I : Type} (is : List I) (f g : I → Nat)
    (h : ∀ i, f i ≤ g i) : total is f ≤ total is g := by
  induction is with
  | nil => exact Nat.le_refl _
  | cons i is ih => exact Nat.add_le_add (h i) ih

private theorem add_ones {I : Type} (is : List I) (f : I → Nat) :
    total is (fun i => f i + 1) = total is f + is.length := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    simp only [total, List.map_cons, List.sum_cons, List.length_cons] at *
    omega

theorem Cone.cover_bound (c : Cone gates) :
    c.inputs ≤ c.roots.length + total (List.finRange gates) c.excess := by
  have cover : List.finRange (c.inputs + gates) ⊆
      c.roots ++ (List.finRange gates).flatMap c.pred := by
    intro v _
    rcases c.covered v with hv | ⟨j, hj⟩
    · exact List.mem_append.mpr (Or.inl hv)
    · exact List.mem_append.mpr (Or.inr (List.mem_flatMap.mpr ⟨j, List.mem_finRange j, hj⟩))
  have h := (List.nodup_finRange _).length_le_of_subset cover
  rw [List.length_finRange, List.length_append, List.length_flatMap] at h
  have degrees := total_mono (List.finRange gates) (fun j => (c.pred j).length)
    (fun j => c.excess j + 1) (by intro j; unfold Cone.excess; omega)
  rw [add_ones, List.length_finRange] at degrees
  change c.inputs + gates ≤ c.roots.length + total (List.finRange gates)
    (fun j => (c.pred j).length) at h
  omega

/-- The roots include both scalar results and decisions. A global bound
on sharing is unnecessary for this inequality. -/
theorem union_bound {q outputs required budget : Nat} (c : Cone gates)
    (roots : c.roots.length ≤ outputs + q)
    (inputs : required ≤ c.inputs)
    (cap : ∀ g, c.excess g ≤ budget) :
    required ≤ outputs + q + gates * budget := by
  have u := upper (List.finRange gates) c.excess budget cap
  rw [List.length_finRange] at u
  exact Nat.le_trans inputs (Nat.le_trans c.cover_bound (Nat.add_le_add roots u))

theorem Cone.requires_merges (c : Cone gates) (one : c.roots.length ≤ 1) :
    c.inputs - 1 ≤ total (List.finRange gates) c.excess := by
  have := c.cover_bound
  omega

/-- Charge a gate's excess degree once for each final output that uses it.
A bound on the total charge to one gate allows sharing across outputs. -/
theorem fixed_weight_bound {outputs budget : Nat}
    (cones : Fin outputs → Cone gates)
    (roots : ∀ i, (cones i).roots.length ≤ 1)
    (required : Fin outputs → Nat) (inputs : ∀ i, required i ≤ (cones i).inputs)
    (cap : ∀ g, total (List.finRange outputs) (fun i => (cones i).excess g) ≤ budget) :
    total (List.finRange outputs) (fun i => required i - 1) ≤ gates * budget := by
  have h := total_mono (List.finRange outputs) (fun i => required i - 1)
    (fun i => total (List.finRange gates) (cones i).excess)
    (fun i => Nat.le_trans (Nat.sub_le_sub_right (inputs i) 1) ((cones i).requires_merges (roots i)))
  rw [swap _ _ (fun i => (cones i).excess)] at h
  simpa only [List.length_finRange] using Nat.le_trans h (upper (List.finRange gates) _ budget cap)

end Capacity
