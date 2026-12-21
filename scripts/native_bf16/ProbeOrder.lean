import Std

/- All values are integer numerators on a common scale with D representing one.
   The suffix error starts from the actual incoming accumulator. -/

namespace BF16ProbeOrder

/-- The incoming accumulator S and the sum R of other suffix terms fit the
    allowance, where U is the observed result and T the signed probe term. -/
theorem suffix_error {D E : Nat} {U S R T : Int} (start : S.natAbs < 2^25 * D)
    (rest : R.natAbs ≤ 2^24 * D) (err : (U - (S + R + T)).natAbs ≤ E) :
    (U - T).natAbs ≤ 2^26 * D + E := by
  omega

/-- The bound is BF16Probe.invariant at i = g with A = |T| + (2^26 + 1) D. -/
theorem relative_margin {D E g : Nat} {U T : Int} (unit : 1 ≤ D)
    (term : 2^55 * D ≤ T.natAbs) (groups : g ≤ 5)
    (bound : (2^20 - g) * E ≤ g * (T.natAbs + (2^26 + 1) * D))
    (err : (U - T).natAbs ≤ 2^26 * D + E) :
    200000 * (U - T).natAbs < T.natAbs := by
  have worst : (2^20 - 5) * E ≤ 5 * (T.natAbs + (2^26 + 1) * D) :=
    Nat.le_trans (Nat.mul_le_mul_right _ (by omega))
      (Nat.le_trans bound (Nat.mul_le_mul_right _ groups))
  omega

theorem strict_order {U V X Y : Int} (positive : 0 < X)
    (gap : X + Y ≤ 130051 * (Y - X))
    (left : 200000 * (U - X).natAbs < X.natAbs)
    (right : 200000 * (V - Y).natAbs < Y.natAbs) :
    0 < U ∧ U < V := by
  omega

/-- q is a shared unit for the lowest dyadic exponent. The product of two
    8-bit significands has integer coefficient at most 255². -/
def ProductLabel (q x : Nat) : Prop :=
  ∃ m e : Nat, 1 ≤ m ∧ m ≤ 65025 ∧ x = m * (2^e * q)

theorem product_label {a b : Nat} (ha : 1 ≤ a) (hb : 1 ≤ b)
    (ha' : a ≤ 255) (hb' : b ≤ 255) (e q : Nat) :
    ProductLabel q (a * b * (2^e * q)) :=
  ⟨a * b, e, Nat.mul_le_mul ha hb, Nat.mul_le_mul ha' hb', rfl⟩

/-- The smaller power-of-two unit divides both values and their difference. -/
theorem product_gap {q x y : Nat} (hx : ProductLabel q x) (hy : ProductLabel q y)
    (lt : x < y) : x + y ≤ 130051 * (y - x) := by
  obtain ⟨m, e, _, hi, ex⟩ := hx
  obtain ⟨n, f, _, hi', ey⟩ := hy
  have divx : 2^e * q ∣ x := ex.symm ▸ Nat.dvd_mul_left _ m
  have divy : 2^f * q ∣ y := ey.symm ▸ Nat.dvd_mul_left _ n
  rcases Nat.le_total e f with h | h
  · have d := Nat.mul_dvd_mul_right (Nat.pow_dvd_pow 2 h) q
    have sub := Nat.dvd_sub (Nat.dvd_trans d divy) divx
    have width := Nat.le_of_dvd (by omega : 0 < y - x) sub
    have := Nat.mul_le_mul_right (2^e * q) hi
    omega
  · have d := Nat.mul_dvd_mul_right (Nat.pow_dvd_pow 2 h) q
    have sub := Nat.dvd_sub divy (Nat.dvd_trans d divx)
    have width := Nat.le_of_dvd (by omega : 0 < y - x) sub
    have := Nat.mul_le_mul_right (2^f * q) hi'
    omega

theorem observed_order {q : Nat} {U V X Y : Int} (positive : 0 < X)
    (lt : X < Y) (hx : ProductLabel q X.natAbs) (hy : ProductLabel q Y.natAbs)
    (left : 200000 * (U - X).natAbs < X.natAbs)
    (right : 200000 * (V - Y).natAbs < Y.natAbs) :
    0 < U ∧ U < V := by
  have := product_gap hx hy (by omega)
  exact strict_order positive (by omega) left right

end BF16ProbeOrder
