import Std

/- The local error bound remains a premise. All quantities are integer
   numerators on a common scale, with D representing the real number one. -/

namespace BF16Probe

theorem invariant (E : Nat → Nat) (A g : Nat) (init : E 0 = 0)
    (step : ∀ j < g, 2^20 * E (j + 1) ≤ (2^20 + 1) * E j + A)
    (i : Nat) (hi : i ≤ g) : (2^20 - i) * E i ≤ i * A := by
  induction i with
  | zero => simp [init]
  | succ j ih =>
    let b := 2^20 - (j + 1)
    have hb : b * (2^20 + 1) ≤ 2^20 * (2^20 - j) := by
      unfold b
      omega
    have hb' : b ≤ 2^20 := Nat.sub_le _ _
    apply Nat.le_of_mul_le_mul_left _ (by decide : 0 < 2^20)
    calc
      2^20 * (b * E (j + 1)) = b * (2^20 * E (j + 1)) := Nat.mul_left_comm _ _ _
      _ ≤ b * ((2^20 + 1) * E j + A) := Nat.mul_le_mul_left _ (step j hi)
      _ = b * (2^20 + 1) * E j + b * A := by rw [Nat.mul_add, Nat.mul_assoc]
      _ ≤ 2^20 * (2^20 - j) * E j + 2^20 * A :=
        Nat.add_le_add (Nat.mul_le_mul_right _ hb) (Nat.mul_le_mul_right _ hb')
      _ ≤ 2^20 * (j * A) + 2^20 * A := by
        rw [Nat.mul_assoc (2^20) (2^20 - j)]
        exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (ih (by omega))) _
      _ = 2^20 * ((j + 1) * A) := by rw [Nat.succ_mul j A, Nat.mul_add]

theorem error_bound (E : Nat → Nat) (A g : Nat) (init : E 0 = 0)
    (step : ∀ j < g, 2^20 * E (j + 1) ≤ (2^20 + 1) * E j + A)
    (groups : g ≤ 1024) : 1023 * E g ≤ A := by
  apply Nat.le_of_mul_le_mul_left _ (by decide : 0 < 1024)
  calc
    1024 * (1023 * E g) = (1024 * 1023) * E g := (Nat.mul_assoc _ _ _).symm
    _ ≤ (2^20 - g) * E g := Nat.mul_le_mul_right _ (by omega)
    _ ≤ g * A := invariant E A g init step g (Nat.le_refl _)
    _ ≤ 1024 * A := Nat.mul_le_mul_right _ groups

theorem baseline {D E : Nat} {S : Int} (unit : 1 ≤ D)
    (sum : S.natAbs ≤ 2^24 * D + E) (err : 1023 * E ≤ (2^24 + 1) * D) :
    S.natAbs < 2^25 * D := by
  omega

theorem margin {D E P : Nat} {S : Int} (_unit : 1 ≤ D)
    (base : S.natAbs < 2^25 * D) (term : 2^47 * D ≤ P)
    (err : 1023 * E ≤ P + (2^24 + 1) * D) :
    512 * (2^24 * D + E + S.natAbs) < P := by
  omega

/-- S and U denote the original and changed accumulators, T the signed term. -/
theorem present {D E : Nat} {S U T : Int} (unit : 1 ≤ D)
    (base : S.natAbs < 2^25 * D) (term : 2^47 * D ≤ T.natAbs)
    (err : 1023 * E ≤ T.natAbs + (2^24 + 1) * D)
    (changed : (U - T).natAbs ≤ 2^24 * D + E) :
    512 * (U - S - T).natAbs < T.natAbs ∧ 2^46 * D < (U - S).natAbs := by
  have h := margin unit base term err
  omega

theorem absent {D : Nat} {S U : Int} (_unit : 1 ≤ D)
    (base : S.natAbs < 2^25 * D) (changed : U.natAbs < 2^25 * D) :
    (U - S).natAbs < 2^46 * D := by
  omega

/-- q is a common scale for the lowest exponent. Normal BF16 significands
    include the leading one. Exponents are measured from that lowest exponent. -/
def Label (q : Nat) (v : Int) : Prop :=
  ∃ m e : Nat, 128 ≤ m ∧ m ≤ 255 ∧ v.natAbs = m * (2^e * q)

private theorem spacing {q : Nat} {x y : Int} (hx : Label q x) (hy : Label q y)
    (lt : x.natAbs < y.natAbs) : 256 * x.natAbs ≤ 255 * y.natAbs := by
  obtain ⟨m, e, lo, hi, eq⟩ := hx
  obtain ⟨n, f, lo', hi', eq'⟩ := hy
  rcases Nat.lt_trichotomy e f with h | h | h
  · have dbl : 2 * (2^e * q) ≤ 2^f * q := by
      rw [← Nat.mul_assoc, Nat.mul_comm 2, ← Nat.pow_succ]
      exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) h)
    have a := Nat.mul_le_mul_right (2^e * q) hi
    have b := Nat.mul_le_mul_right (2^f * q) lo'
    omega
  · subst f
    have mn : m < n := by
      by_cases h' : n ≤ m
      · have := Nat.mul_le_mul_right (2^e * q) h'
        omega
      · omega
    rw [eq, eq', ← Nat.mul_assoc 256 m, ← Nat.mul_assoc 255 n]
    exact Nat.mul_le_mul_right _ (by omega)
  · have dbl : 2 * (2^f * q) ≤ 2^e * q := by
      rw [← Nat.mul_assoc, Nat.mul_comm 2, ← Nat.pow_succ]
      exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) h)
    have a := Nat.mul_le_mul_right (2^f * q) hi'
    have b := Nat.mul_le_mul_right (2^e * q) lo
    omega

theorem relative_gap {q : Nat} {T V : Int} (ht : Label q T) (hv : Label q V)
    (ne : T ≠ V) : T.natAbs ≤ 256 * (T - V).natAbs := by
  rcases Nat.lt_trichotomy T.natAbs V.natAbs with h | h | h
  · have := spacing ht hv h
    omega
  · omega
  · have := spacing hv ht h
    omega

/-- An observation inside the strict relative margin uniquely identifies its label. -/
theorem nearest {q : Nat} {X T V : Int} (ht : Label q T) (hv : Label q V)
    (ne : T ≠ V) (margin : 512 * (X - T).natAbs < T.natAbs) :
    (X - T).natAbs < (X - V).natAbs := by
  have := relative_gap ht hv ne
  omega

end BF16Probe
