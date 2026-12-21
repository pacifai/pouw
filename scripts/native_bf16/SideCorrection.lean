import Std

/-! Exact arithmetic on two output tables in common integer units.
The lists used for the sums need not be without repetitions. Any fixed
scale on the encoded result is included in N. -/

namespace BF16SideCorrection

variable {X Y U V : Type}

def Separated (M N : X → Y → Int) (A : X → Int) (B : Y → Int) : Prop :=
  ∀ x y, M x y = N x y + A x + B y

def Balanced (M : X → Y → Int) (xs : List X) (ys : List Y) : Prop :=
  (∀ x, (ys.map (M x)).sum = 0) ∧
  (∀ y, (xs.map (fun x => M x y)).sum = 0)

variable {M N : X → Y → Int} {A : X → Int} {B : Y → Int}

private theorem sum_diff (xs : List X) (f g : X → Int) :
    (xs.map (fun x => f x - g x)).sum = (xs.map f).sum - (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

private theorem constant_zero (xs : List X) (ne : xs ≠ [])
    (f : X → Int) (c : Int) (eq : ∀ x ∈ xs, f x = c)
    (zero : (xs.map f).sum = 0) : c = 0 := by
  have times : ∀ zs : List X, (∀ x ∈ zs, f x = c) → (zs.map f).sum = (zs.length : Int) * c := by
    intro zs
    induction zs with
    | nil => simp
    | cons x zs ih =>
      intro h
      have step := ih fun z hz => h z (List.mem_cons_of_mem _ hz)
      simp only [List.map_cons, List.sum_cons, step, h x (by simp), List.length_cons,
        Int.natCast_succ, Int.add_mul, Int.one_mul]
      omega
  rw [times xs eq] at zero
  have pos : (xs.length : Int) ≠ 0 := by
    cases xs with
    | nil => exact False.elim (ne rfl)
    | cons _ _ => simp <;> omega
  exact (Int.mul_eq_zero.mp zero).resolve_left pos

/-- Equal row sums force the first correction to be constant across
any two rows on which both sums vanish. -/
theorem row_constant (h : Separated M N A B) {ys : List Y} (ne : ys ≠ [])
    {x x' : X} (mx : (ys.map (M x)).sum = 0) (nx : (ys.map (N x)).sum = 0)
    (mx' : (ys.map (M x')).sum = 0) (nx' : (ys.map (N x')).sum = 0) : A x = A x' := by
  let f := fun x y => M x y - N x y
  have eq : ∀ y ∈ ys, f x y - f x' y = A x - A x' := by
    intro y _
    unfold f
    rw [h x y, h x' y]
    omega
  have zero : (ys.map (fun y => f x y - f x' y)).sum = 0 := by
    rw [sum_diff]
    unfold f
    rw [sum_diff, sum_diff, mx, nx, mx', nx']
    omega
  have := constant_zero ys ne _ _ eq zero
  omega

/-- Only the indicated rows and column are needed for this entry. -/
theorem correction_at (h : Separated M N A B) {xs : List X} {ys : List Y}
    (hx : xs ≠ []) (hy : ys ≠ []) (x : X) (y : Y)
    (mx : (ys.map (M x)).sum = 0) (nx : (ys.map (N x)).sum = 0)
    (rows : ∀ u ∈ xs, (ys.map (M u)).sum = 0 ∧ (ys.map (N u)).sum = 0)
    (my : (xs.map (fun u => M u y)).sum = 0)
    (ny : (xs.map (fun u => N u y)).sum = 0) : A x + B y = 0 := by
  apply constant_zero xs hx (fun u => M u y - N u y)
  · intro u hu
    have := row_constant h hy mx nx (rows u hu).1 (rows u hu).2
    rw [h u y]
    omega
  · rw [sum_diff, my, ny]
    omega

/-- The total correction vanishes even though its summands can be
opposite constants. -/
theorem correction_zero (h : Separated M N A B) {xs : List X} {ys : List Y}
    (hx : xs ≠ []) (hy : ys ≠ []) (m : Balanced M xs ys) (n : Balanced N xs ys) :
    ∀ x y, A x + B y = 0 := by
  intro x y
  exact correction_at h hx hy x y (m.1 x) (n.1 x)
    (fun u _ => ⟨m.1 u, n.1 u⟩) (m.2 y) (n.2 y)

theorem tables_equal (h : Separated M N A B) {xs : List X} {ys : List Y}
    (hx : xs ≠ []) (hy : ys ≠ []) (m : Balanced M xs ys) (n : Balanced N xs ys) :
    M = N := by
  funext x y
  rw [h x y, Int.add_assoc, correction_zero h hx hy m n x y, Int.add_zero]

/-- If distinct rows and columns cannot differ by constants, both
operand maps must be injective. This needs no balance hypothesis. -/
theorem maps_injective (h : Separated M N A B)
    (F : X → U) (G : Y → V) (D : U → V → Int)
    (factor : ∀ x y, N x y = D (F x) (G y))
    (rows : ∀ x x' c, (∀ y, M x y - M x' y = c) → x = x')
    (cols : ∀ y y' c, (∀ x, M x y - M x y' = c) → y = y') :
    Function.Injective F ∧ Function.Injective G := by
  constructor
  · intro x x' same
    apply rows x x' (A x - A x')
    intro y
    rw [h x y, h x' y, factor x y, factor x' y, same]
    omega
  · intro y y' same
    apply cols y y' (B y - B y')
    intro x
    rw [h x y, h x y', factor x y, factor x y', same]
    omega

end BF16SideCorrection
