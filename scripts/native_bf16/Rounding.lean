import Std

/- All values use the same positive dyadic unit. The per-group error
   inequality is a hypothesis on the arithmetic under study. -/

namespace BF16Rounding

/-- A is fixed over the whole dot product. E counts absolute error after each group. -/
theorem invariant (E : Nat → Nat) (A g : Nat) (init : E 0 = 0)
    (step : ∀ j < g, 16384 * E (j + 1) ≤ 16385 * E j + A)
    (i : Nat) (hi : i ≤ g) : (16384 - i) * E i ≤ i * A := by
  induction i with
  | zero => simp [init]
  | succ j ih =>
    let b := 16384 - (j + 1)
    have hb : b * 16385 ≤ 16384 * (16384 - j) := by
      unfold b
      omega
    have hb' : b ≤ 16384 := Nat.sub_le _ _
    apply Nat.le_of_mul_le_mul_left _ (by decide : 0 < 16384)
    calc
      16384 * (b * E (j + 1)) = b * (16384 * E (j + 1)) := Nat.mul_left_comm _ _ _
      _ ≤ b * (16385 * E j + A) := Nat.mul_le_mul_left _ (step j hi)
      _ = b * 16385 * E j + b * A := by rw [Nat.mul_add, Nat.mul_assoc]
      _ ≤ 16384 * (16384 - j) * E j + 16384 * A :=
        Nat.add_le_add (Nat.mul_le_mul_right _ hb) (Nat.mul_le_mul_right _ hb')
      _ ≤ 16384 * (j * A) + 16384 * A := by
        rw [Nat.mul_assoc 16384 (16384 - j)]
        exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (ih (by omega))) _
      _ = 16384 * ((j + 1) * A) := by rw [Nat.succ_mul j A, Nat.mul_add]

theorem error_bound (E : Nat → Nat) (A g : Nat) (init : E 0 = 0)
    (step : ∀ j < g, 16384 * E (j + 1) ≤ 16385 * E j + A)
    (groups : g ≤ 1024) : 15 * E g ≤ A := by
  apply Nat.le_of_mul_le_mul_left _ (by decide : 0 < 1024)
  calc
    1024 * (15 * E g) = 15360 * E g := (Nat.mul_assoc 1024 15 _).symm
    _ ≤ (16384 - g) * E g := Nat.mul_le_mul_right _ (by omega)
    _ ≤ g * A := invariant E A g init step g (Nat.le_refl _)
    _ ≤ 1024 * A := Nat.mul_le_mul_right _ groups

/-- D is the numerator representing one. S is a signed accumulator numerator. -/
theorem small {D E : Nat} {S : Int} (unit : 1 ≤ D)
    (sum : S.natAbs ≤ 2^24 * D + E) (err : 15 * E ≤ (2^24 + 1) * D) :
    S.natAbs < 2^25 * D := by
  omega

theorem large {D E P : Nat} {S : Int} (unit : 1 ≤ D)
    (sum : P ≤ S.natAbs + 2^24 * D + E) (term : 2^31 * D ≤ P)
    (err : 15 * E ≤ P + (2^24 + 1) * D) :
    2^25 * D < S.natAbs := by
  omega

end BF16Rounding
