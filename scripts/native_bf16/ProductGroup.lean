import Std

/-! Rigidity of decoding an exact sum of two products on a fixed BF16 slice.

The variables are *encoded* positive normal significands at one exponent.
Functions f and g recover the original significands in one position. The clean
contribution from the other position may be any function of its two arguments.
Only the encoded sum is available to recover the clean sum. All computations
here are on integers in a common scale. No hardware rounding rule is assumed. -/

namespace BF16ProductGroup

def Grid (x : Int) : Prop := 128 ≤ x ∧ x ≤ 255

instance (x : Int) : Decidable (Grid x) := by unfold Grid; infer_instance

def Preserves (f : Int → Int) : Prop := ∀ x, Grid x → Grid (f x)

/-- Necessary condition for the clean sum to be a function of the encoded sum
alone. The functions are fixed across all choices of the two input pairs. -/
def Decodable (f g : Int → Int) (other : Int → Int → Int) : Prop :=
  ∀ a b x y a' b' x' y' : Int, Grid a → Grid b → Grid x → Grid y →
    Grid a' → Grid b' → Grid x' → Grid y' →
    a * b + x * y = a' * b' + x' * y' →
    other a b + f x * g y = other a' b' + f x' * g y'

variable {f g : Int → Int} {other : Int → Int → Int}

private theorem swap (h : Decodable f g other) : Decodable g f other := by
  intro a b x y u v z w ha hb hx hy hu hv hz hw eq
  rw [Int.mul_comm (g x), Int.mul_comm (g z)]
  exact h a b y x u v w z ha hb hy hx hu hv hw hz
    (by rw [Int.mul_comm y, Int.mul_comm w]; exact eq)

/-- Holding the other position fixed also preserves equal products. -/
private theorem equal_products (h : Decodable f g other) (x y z w : Int)
    (hx : Grid x) (hy : Grid y) (hz : Grid z) (hw : Grid w) (eq : x * y = z * w) :
    f x * g y = f z * g w := by
  exact Int.add_left_cancel (h 128 128 x y 128 128 z w (by decide) (by decide) hx hy
    (by decide) (by decide) hz hw (by rw [eq]))

/-- Increasing the first factor by one adds 128 to the encoded sum at y = 128.
The same change in the other position gives a fixed clean difference. -/
private theorem constant_step (h : Decodable f g other) (hg : Preserves g)
    (x : Int) (lo : 128 ≤ x) (hi : x < 255) :
    f (x+1) - f x = f 129 - f 128 := by
  have shift (u : Int) (hu : Grid u) (hv : Grid (u+1)) :=
    h 128 128 (u+1) 128 129 128 u 128 (by decide) (by decide) hv (by decide)
      (by decide) (by decide) hu (by decide) (by omega)
  have left := shift x (by unfold Grid; omega) (by unfold Grid; omega)
  have right := shift 128 (by decide) (by decide)
  change other 128 128 + f 129 * g 128 = other 129 128 + f 128 * g 128 at right
  have pos := (hg 128 (by decide)).1
  apply Int.eq_of_mul_eq_mul_right (show g 128 ≠ 0 by omega)
  rw [Int.sub_mul, Int.sub_mul]
  omega

private theorem affine (h : Decodable f g other) (hg : Preserves g)
    (x : Int) (hx : Grid x) : f x = f 128 + (x - 128) * (f 129 - f 128) := by
  have steps (n : Nat) (bound : n ≤ 127) :
      f (128 + n) = f 128 + (n : Int) * (f 129 - f 128) := by
    induction n with
    | zero => simp
    | succ n ih =>
      have prev := ih (by omega)
      have next := constant_step h hg (128 + n) (by omega) (by omega)
      rw [Int.natCast_succ, ← Int.add_assoc, Int.add_mul, Int.one_mul]
      omega
  unfold Grid at hx
  have eq := steps (x-128).toNat (by omega)
  rw [Int.toNat_of_nonneg (by omega), show 128 + (x-128) = x by omega] at eq
  exact eq

/-- The two endpoints force a nonconstant integer slope to be +1 or −1.
The negative slope fails to preserve 128·195 = 192·130 together with swaps. -/
private theorem first_identity (h : Decodable f g other) (hf : Preserves f) (hg : Preserves g)
    (ne : f 128 ≠ f 129) : ∀ x, Grid x → f x = x := by
  have left := hf 128 (by decide)
  have right := hf 255 (by decide)
  have span := affine h hg 255 (by decide)
  change f 255 = f 128 + 127 * (f 129 - f 128) at span
  unfold Grid at left right
  have slope : f 129 - f 128 = 1 ∨ f 129 - f 128 = -1 := by omega
  rcases slope with up | down
  · intro x hx
    rw [affine h hg x hx, up, Int.mul_one]
    omega
  · have reflect (x : Int) (hx : Grid x) : f x = 383 - x := by
      rw [affine h hg x hx, down, Int.mul_neg, Int.mul_one]
      omega
    have prod := equal_products h 128 195 192 130 (by decide) (by decide)
      (by decide) (by decide) (by decide)
    have swap195 := equal_products h 195 128 128 195 (by decide) (by decide)
      (by decide) (by decide) (by decide)
    have swap130 := equal_products h 130 128 128 130 (by decide) (by decide)
      (by decide) (by decide) (by decide)
    simp only [reflect 128 (by decide), reflect 195 (by decide), reflect 192 (by decide),
      reflect 130 (by decide)] at prod swap195 swap130
    have pos := (hg 128 (by decide)).1
    exfalso
    omega

/-- On the shared positive significand grid, separate inverse maps in the
selected position must be the identity. A bijection of the grid satisfies
the range and adjacent-value hypotheses, but full bijectivity is unnecessary. -/
theorem rigidity (h : Decodable f g other) (hf : Preserves f) (hg : Preserves g)
    (nf : f 128 ≠ f 129) (ng : g 128 ≠ g 129) :
    (∀ x, Grid x → f x = x) ∧ (∀ y, Grid y → g y = y) :=
  ⟨first_identity h hf hg nf, first_identity (swap h) hg hf ng⟩

end BF16ProductGroup
