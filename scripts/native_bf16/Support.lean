import Std

/- Conditional support transfer for a single output coordinate.
   The hardware step law and the classical Boolean lower bound are external premises. -/

namespace BF16Support

variable {α : Type}

/-- The two inputs to one dot product, restricted to binary values. -/
def Hit (a b : Nat → Bool) (t : Nat) : Prop :=
  a t = true ∧ b t = true

/-- A condition on the actual trajectory. Each step adds 16 products. -/
def Step (nz : α → Bool) (acc : Nat → α) (a b : Nat → Bool) (g : Nat) : Prop :=
  nz (acc (g + 1)) = true ↔
    nz (acc g) = true ∨ ∃ lane : Fin 16, Hit a b (16 * g + lane.val)

theorem prefix_support (nz : α → Bool) (acc : Nat → α) (a b : Nat → Bool)
    (groups : Nat) (init : nz (acc 0) = false)
    (step : ∀ g < groups, Step nz acc a b g) (j : Nat) (hj : j ≤ groups) :
    nz (acc j) = true ↔ ∃ t < 16 * j, Hit a b t := by
  induction j with
  | zero => simp [init]
  | succ j ih =>
    unfold Step at step
    rw [step j hj, ih (by omega)]
    constructor
    · rintro (⟨t, ht, hit⟩ | ⟨lane, hit⟩)
      · exact ⟨t, by omega, hit⟩
      · exact ⟨16 * j + lane.val, by omega, hit⟩
    · rintro ⟨t, ht, hit⟩
      by_cases h : t < 16 * j
      · exact Or.inl ⟨t, h, hit⟩
      · refine Or.inr ⟨⟨t - 16 * j, by omega⟩, ?_⟩
        change Hit a b (16 * j + (t - 16 * j))
        rwa [Nat.add_sub_of_le (by omega : 16 * j ≤ t)]

inductive Kind where
  | product
  | sum

/-- An instruction reads two registers and writes one. Registers may be reused. -/
structure Gate where
  kind : Kind
  left : Nat
  right : Nat
  dest : Nat

def boolean (g : Gate) (x y : Bool) : Bool :=
  match g.kind with
  | .product => x && y
  | .sum => x || y

def update (op : Gate → α → α → α) (g : Gate) (s : Nat → α) : Nat → α :=
  fun i => if i = g.dest then op g (s g.left) (s g.right) else s i

def run (op : Gate → α → α → α) : List Gate → (Nat → α) → Nat → α
  | [], s => s
  | g :: gs, s => run op gs (update op g s)

/-- Only the operands encountered at each gate must satisfy the support law. -/
def Preserves (nz : α → Bool) (op : Gate → α → α → α) :
    List Gate → (Nat → α) → Prop
  | [], _ => True
  | g :: gs, s =>
    nz (op g (s g.left) (s g.right)) = boolean g (nz (s g.left)) (nz (s g.right)) ∧
    Preserves nz op gs (update op g s)

/-- Boolean evaluation uses the identical gate list, including every shared register. -/
theorem simulate (nz : α → Bool) (op : Gate → α → α → α) (prog : List Gate)
    (s : Nat → α) (laws : Preserves nz op prog s) :
    nz ∘ run op prog s = run boolean prog (nz ∘ s) := by
  induction prog generalizing s with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨here, rest⟩ := laws
    have one : nz ∘ update op g s = update boolean g (nz ∘ s) := by
      funext i
      by_cases h : i = g.dest <;> simp [update, h, here]
    simp only [run, ih _ rest, one]

theorem output_support (nz : α → Bool) (op : Gate → α → α → α)
    (prog : List Gate) (s : Nat → α) (laws : Preserves nz op prog s)
    (acc : Nat → α) (a b : Nat → Bool) (groups : Nat)
    (init : nz (acc 0) = false) (step : ∀ g < groups, Step nz acc a b g)
    (out : Nat) (correct : run op prog s out = acc groups) :
    run boolean prog (nz ∘ s) out = true ↔ ∃ t < 16 * groups, Hit a b t := by
  rw [← simulate nz op prog s laws, Function.comp_apply, correct]
  exact prefix_support nz acc a b groups init step groups (Nat.le_refl _)

/-- p is shared preprocessing, c per-copy cost, t the target per copy. -/
theorem shared_bound {p c t : Nat}
    (bound : ∀ r : Nat, 0 < r → r * t ≤ p + r * c) : t ≤ c := by
  by_cases ok : t ≤ c
  · exact ok
  have lower := Nat.mul_le_mul_left (p + 1) (by omega : c + 1 ≤ t)
  rw [Nat.mul_add, Nat.mul_one] at lower
  have upper := bound (p + 1) (by omega)
  omega

/-- r row blocks and r column blocks share separate preprocessing across r² copies. -/
theorem grid_bound {pA pB c t : Nat}
    (bound : ∀ r : Nat, 0 < r → r * r * t ≤ r * pA + r * pB + r * r * c) : t ≤ c := by
  apply shared_bound (p := pA + pB)
  intro r hr
  refine Nat.le_of_mul_le_mul_left ?_ hr
  simpa only [Nat.mul_add, Nat.mul_assoc] using bound r hr

end BF16Support
