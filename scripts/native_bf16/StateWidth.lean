import Std

/-! State width for exactly representable partial sums. One integer unit is
2^(-126). This models numerical values, merging the two signs of zero.
No behavior of a particular floating-point instruction is asserted. -/

namespace BF16StateWidth

/-- A sufficient condition for an integer number of units to be BF16. -/
def BF (x : Int) : Prop :=
  x = 0 ∨ ∃ m e : Nat, 128 ≤ m ∧ m ≤ 255 ∧ e ≤ 253 ∧ x.natAbs * 128 = m * 2^e

/-- Normal FP32 values with unbiased exponent -103 through 127, or zero. -/
def FP (x : Int) : Prop :=
  x = 0 ∨ ∃ m j : Nat, 2^23 ≤ m ∧ m < 2^24 ∧ j ≤ 230 ∧ x.natAbs = m * 2^j

/-- Three BF16 terms added to zero in order, with FP32-representable prefixes. -/
def Three (x : Int) : Prop :=
  ∃ a b c : Int, BF a ∧ BF b ∧ BF c ∧ FP a ∧ FP (a + b) ∧ FP x ∧ a + b + c = x

private theorem normalize {d : Nat} (hi : d ≤ 255) (h : Nat)
    (reach : 128 ≤ d * 2^h) : ∃ i ≤ h, 128 ≤ d * 2^i ∧ d * 2^i ≤ 255 := by
  induction h with
  | zero => exact ⟨0, Nat.le_refl _, reach, by simpa using hi⟩
  | succ h ih =>
    by_cases prior : 128 ≤ d * 2^h
    · obtain ⟨i, bound, ok⟩ := ih prior
      exact ⟨i, by omega, ok⟩
    · refine ⟨h+1, Nat.le_refl _, reach, ?_⟩
      rw [Nat.pow_succ, ← Nat.mul_assoc]
      omega

private theorem chunk {d e : Nat} (digit : d ≤ 255) (exp : e ≤ 246) :
    BF (↑(d * 2^e)) := by
  by_cases z : d = 0
  · left; simp [z]
  obtain ⟨i, bound, lo, hi⟩ := normalize digit 7 (by omega)
  right
  refine ⟨d * 2^i, e+7-i, lo, hi, by omega, ?_⟩
  change d * 2^e * 2^7 = d * 2^i * 2^(e+7-i)
  rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add,
    show i + (e+7-i) = e+7 by omega]

theorem chunks {m j : Nat} (lo : 2^23 ≤ m) (hi : m < 2^24) (exp : j ≤ 230) :
    Three (↑(m * 2^j)) := by
  let a := m / 65536
  let b := (m % 65536) / 256
  let c := m % 256
  have ha : 128 ≤ a ∧ a ≤ 255 := by unfold a; omega
  have hb : b ≤ 255 := by unfold b; omega
  have hc : c ≤ 255 := by unfold c; omega
  have split : a * 65536 + b * 256 + c = m := by unfold a b c; omega
  have A : a * 2^(j+16) = (a * 65536) * 2^j := by
    rw [Nat.pow_add, ← Nat.mul_assoc, Nat.mul_right_comm]
  have B : b * 2^(j+8) = (b * 256) * 2^j := by
    rw [Nat.pow_add, ← Nat.mul_assoc, Nat.mul_right_comm]
  refine ⟨↑(a * 2^(j+16)), ↑(b * 2^(j+8)), ↑(c * 2^j),
    chunk ha.2 (by omega), chunk hb (by omega), chunk hc (by omega), ?_, ?_, ?_, ?_⟩
  · exact Or.inr ⟨a*65536, j, by omega, by omega, exp, A⟩
  · rw [← Int.natCast_add, A, B, ← Nat.add_mul]
    exact Or.inr ⟨a*65536+b*256, j, by omega, by omega, exp, rfl⟩
  · exact Or.inr ⟨m, j, lo, hi, exp, rfl⟩
  · rw [← Int.natCast_add, ← Int.natCast_add, A, B, ← Nat.add_mul, ← Nat.add_mul, split]

private theorem negate {x : Int} (hx : Three x) : Three (-x) := by
  obtain ⟨a, b, c, ha, hb, hc, first, second, final, eq⟩ := hx
  refine ⟨-a, -b, -c, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simpa [BF] using ha
  · simpa [BF] using hb
  · simpa [BF] using hc
  · simpa [FP] using first
  · rw [← Int.neg_add]; simpa [FP] using second
  · simpa [FP] using final
  · rw [← Int.neg_add, ← Int.neg_add, eq]

def N : Nat := 231 * 2^24 + 1

theorem sizes : N = 3875536897 ∧ 2^31 < N ∧ N ≤ 2^32 ∧
    2 * N - 2^32 = 3456106498 := by decide

private def exponent (i : Fin N) := i.val / 2^24
private def fraction (i : Fin N) := i.val % 2^23 + 2^23
private def magnitude (i : Fin N) := fraction i * 2^(exponent i)

def value (i : Fin N) : Int :=
  if i.val = 231 * 2^24 then 0 else
  if i.val % 2^24 < 2^23 then ↑(magnitude i) else -↑(magnitude i)

theorem representable (i : Fin N) : Three (value i) := by
  unfold value
  split
  · exact ⟨0,0,0,Or.inl rfl,Or.inl rfl,Or.inl rfl,
      Or.inl rfl,Or.inl rfl,Or.inl rfl,rfl⟩
  · have hi := i.isLt
    unfold N at hi
    have h : Three (↑(magnitude i)) := chunks (by unfold fraction; omega)
      (by unfold fraction; omega) (by unfold exponent; omega)
    split
    · exact h
    · exact negate h

private theorem positive (i : Fin N) : 0 < magnitude i :=
  Nat.mul_pos (by unfold fraction; omega) (Nat.pow_pos (by decide))

private theorem ordered {i j : Fin N} (lt : exponent i < exponent j) :
    magnitude i < magnitude j := by
  calc
    magnitude i < 2^24 * 2^(exponent i) :=
      Nat.mul_lt_mul_of_pos_right (by unfold fraction; omega) (Nat.pow_pos (by decide))
    _ = 2^23 * 2^(exponent i + 1) := by
      rw [Nat.pow_succ 2 (exponent i), ← Nat.mul_assoc, Nat.mul_right_comm]
    _ ≤ magnitude j :=
      Nat.mul_le_mul (by unfold fraction; omega) (Nat.pow_le_pow_right (by decide) lt)

private theorem parts {i j : Fin N} (eq : magnitude i = magnitude j) :
    i.val / 2^24 = j.val / 2^24 ∧ i.val % 2^23 = j.val % 2^23 := by
  have same : exponent i = exponent j := by
    rcases Nat.lt_trichotomy (exponent i) (exponent j) with lt | e | gt
    · exact False.elim ((Nat.ne_of_lt (ordered lt)) eq)
    · exact e
    · exact False.elim ((Nat.ne_of_lt (ordered gt)) eq.symm)
  unfold magnitude at eq
  rw [same] at eq
  have f := Nat.eq_of_mul_eq_mul_right (Nat.pow_pos (by decide)) eq
  unfold fraction at f
  exact ⟨same, by omega⟩

theorem distinct : Function.Injective value := by
  intro i j eq
  have positiveI := positive i
  have positiveJ := positive j
  have same := @parts i j
  apply Fin.ext
  unfold value at eq
  split at eq <;> split at eq <;> try omega
  all_goals
    have := same (by omega)
    omega

private theorem capacity {n m : Nat} (g : Fin n → Fin m)
    (inj : Function.Injective g) : n ≤ m := by
  have unique : ((List.finRange n).map g).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange n).imp fun ne eq => ne (inj eq))
  have sub : (List.finRange n).map g ⊆ List.finRange m := fun _ _ => List.mem_finRange _
  simpa using unique.length_le_of_subset sub

/-- With one decoder fixed, every possible state can carry any of q labels.
Both state and label are recovered from the single word. -/
theorem label_bound {m q : Nat} (enc : Int → Fin q → Fin m)
    (dec : Fin m → Int × Nat)
    (recover : ∀ x, Three x → ∀ l, dec (enc x l) = (x, l.val)) : N * q ≤ m := by
  by_cases zero : q = 0
  · simp [zero]
  have pos : 0 < q := Nat.pos_of_ne_zero zero
  let s (i : Fin (N*q)) : Fin N := ⟨i.val/q, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩
  let t (i : Fin (N*q)) : Fin q := ⟨i.val%q, Nat.mod_lt _ pos⟩
  apply capacity (fun i => enc (value (s i)) (t i))
  intro i j eq
  have pair := congrArg dec eq
  change dec (enc (value (s i)) (t i)) = dec (enc (value (s j)) (t j)) at pair
  rw [recover _ (representable _), recover _ (representable _)] at pair
  have h := Prod.mk.inj pair
  have div : i.val/q = j.val/q := congrArg Fin.val (distinct h.1)
  have rem : i.val%q = j.val%q := h.2
  apply Fin.ext
  calc
    i.val = q * (i.val/q) + i.val%q := (Nat.div_add_mod _ _).symm
    _ = q * (j.val/q) + j.val%q := by rw [div, rem]
    _ = j.val := Nat.div_add_mod _ _

theorem bits {w b : Nat} (enc : Int → Fin (2^b) → Fin (2^w))
    (dec : Fin (2^w) → Int × Nat)
    (recover : ∀ x, Three x → ∀ l, dec (enc x l) = (x, l.val)) : 32 + b ≤ w := by
  apply Classical.byContradiction
  intro short
  have hi : 2^w ≤ 2^(31+b) := Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.pow_add] at hi
  exact (Nat.not_lt_of_ge (Nat.le_trans (label_bound enc dec recover) hi))
    (Nat.mul_lt_mul_of_pos_right sizes.2.1 (Nat.pow_pos (by decide)))

/-- The codewords at a fixed decoder that recover one numerical state. -/
def fiber {m : Nat} (dec : Fin m → Int) (i : Fin N) : List (Fin m) :=
  (List.finRange m).filter (fun word => decide (dec word = value i))

private theorem separate {m : Nat} (dec : Fin m → Int) (is : List (Fin N))
    (nd : is.Nodup) : (is.flatMap (fiber dec)).Nodup := by
  induction is with
  | nil => simp
  | cons i is ih =>
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp nd
    rw [List.flatMap_cons, List.nodup_append]
    refine ⟨List.Pairwise.filter _ (List.nodup_finRange m), ih rest, ?_⟩
    intro u hu v hv eq
    obtain ⟨j, hj, ok⟩ := List.mem_flatMap.mp hv
    have du : dec u = value i := of_decide_eq_true (List.mem_filter.mp hu).2
    have dv : dec v = value j := of_decide_eq_true (List.mem_filter.mp ok).2
    have same := distinct (du.symm.trans ((congrArg dec eq).trans dv))
    exact absent (same.symm ▸ hj)

private theorem count_fibers {m : Nat} (dec : Fin m → Int) (is : List (Fin N))
    (full : ∀ i, 0 < (fiber dec i).length) :
    2 * is.length ≤ (is.flatMap (fiber dec)).length +
      is.countP (fun i => decide ((fiber dec i).length = 1)) := by
  induction is with
  | nil => simp
  | cons i is ih =>
    have h := full i
    simp only [List.flatMap_cons, List.length_append, List.countP_cons, List.length_cons,
      decide_eq_true_eq]
    split <;> omega

theorem singletons {m : Nat} (dec : Fin m → Int)
    (full : ∀ x, Three x → ∃ word, dec word = x) :
    2 * N - m ≤ (List.finRange N).countP (fun i => decide ((fiber dec i).length = 1)) := by
  have pos : ∀ i, 0 < (fiber dec i).length := by
    intro i
    obtain ⟨w, hw⟩ := full _ (representable i)
    have mem : w ∈ fiber dec i := List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true hw⟩
    exact List.length_pos_of_mem mem
  have sub : (List.finRange N).flatMap (fiber dec) ⊆ List.finRange m :=
    fun _ _ => List.mem_finRange _
  have upper := (separate dec _ (List.nodup_finRange N)).length_le_of_subset sub
  have lower := count_fibers dec (List.finRange N) pos
  simp only [List.length_finRange] at upper lower
  omega

private theorem transpose_counts {A B : Type} (xs : List A) (ys : List B) (p : A → B → Bool) :
    (xs.map fun x => ys.countP (p x)).sum =
      (ys.map fun y => xs.countP (fun x => p x y)).sum := by
  induction xs with
  | nil => simp [List.map_const', List.sum_replicate_nat]
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    clear ih
    induction ys with
    | nil => simp
    | cons y ys step =>
      simp only [List.countP_cons, List.map_cons, List.sum_cons] at step ⊢
      omega

private theorem sum_mono {A : Type} (xs : List A) (f g : A → Nat)
    (le : ∀ x ∈ xs, f x ≤ g x) : (xs.map f).sum ≤ (xs.map g).sum := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (le x (by simp)) (ih fun y hy => le y (List.mem_cons_of_mem _ hy))

private theorem largest {A : Type} (xs : List A) (f : A → Nat) (a : A) (ha : a ∈ xs) :
    ∃ x, ∀ y ∈ xs, f y ≤ f x := by
  cases eq : (xs.map f).max? with
  | none =>
    have mem := List.mem_map_of_mem (f := f) ha
    rw [List.max?_eq_none_iff.mp eq] at mem
    contradiction
  | some v =>
    obtain ⟨mem, top⟩ := List.max?_eq_some_iff.mp eq
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp mem
    exact ⟨x, fun y hy => top _ (List.mem_map_of_mem hy)⟩

/-- One fixed numerical state has a unique encoding for at least (2N − m)/N of
the challenges. The challenge list counts repetitions, and each decoder may
depend on its challenge. The unique word itself need not be the same across challenges. -/
theorem common_state {Seed : Type} {m : Nat} (rs : List Seed) (dec : Seed → Fin m → Int)
    (full : ∀ r ∈ rs, ∀ x, Three x → ∃ w, dec r w = x) :
    ∃ i : Fin N, rs.length * (2 * N - m) ≤
      N * rs.countP (fun r => decide ((fiber (dec r) i).length = 1)) := by
  let good (r : Seed) (i : Fin N) := decide ((fiber (dec r) i).length = 1)
  let perSeed (r : Seed) := (List.finRange N).countP (good r)
  let perState (i : Fin N) := rs.countP (fun r => good r i)
  obtain ⟨i, top⟩ := largest (List.finRange N) perState ⟨0, by decide⟩ (List.mem_finRange _)
  refine ⟨i, ?_⟩
  calc
    rs.length * (2 * N - m) = (rs.map (fun _ => 2 * N - m)).sum := by
      rw [List.map_const', List.sum_replicate_nat]
    _ ≤ (rs.map perSeed).sum := sum_mono _ _ _ fun r hr => singletons (dec r) (full r hr)
    _ = ((List.finRange N).map perState).sum := transpose_counts rs (List.finRange N) good
    _ ≤ ((List.finRange N).map (fun _ => perState i)).sum := sum_mono _ _ _ top
    _ = N * perState i := by rw [List.map_const', List.sum_replicate_nat, List.length_finRange]

end BF16StateWidth
