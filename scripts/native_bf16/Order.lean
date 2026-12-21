import Std

/-! Conditions on probe observations for a gate shared across outputs.
The ordering of probe values, the numerical rank tests and membership
of the candidate pool are supplied by the caller. -/

namespace BF16Order

variable {P U : Type}

/-- Both orientations permit ties. -/
def WeakOrder (f : Int → Int) : Prop :=
  (∀ x y, x ≤ y → f x ≤ f y) ∨ (∀ x y, x ≤ y → f y ≤ f x)

def Factors (g f : P → Int) : Prop :=
  ∃ post : Int → Int, WeakOrder post ∧ ∀ p, f p = post (g p)

def Aligned (f h : P → Int) : Prop :=
  ∃ a b, f a < f b ∧ h a < h b

def Compatible (f h : P → Int) : Prop :=
  ∀ p q, f p < f q → h p ≤ h q

/-- Strict agreement on one pair fixes the common orientation.
The two post-maps need only be weakly monotone or antitone. -/
theorem no_conflict {g f h : P → Int} (hf : Factors g f) (hh : Factors g h)
    (align : Aligned f h) : Compatible f h := by
  obtain ⟨a, b, fa, ha⟩ := align
  obtain ⟨F, Fdir, hF⟩ := hf
  obtain ⟨H, Hdir, hH⟩ := hh
  intro p q fp
  simp only [hF, hH] at fa ha fp ⊢
  rcases Fdir with upF | downF <;> rcases Hdir with upH | downH
  · have ord : g p ≤ g q := by
      apply Decidable.byContradiction
      intro h
      have := upF (g q) (g p) (by omega)
      omega
    exact upH _ _ ord
  · by_cases h : g a ≤ g b
    · have := downH _ _ h
      omega
    · have := upF (g b) (g a) (by omega)
      omega
  · by_cases h : g a ≤ g b
    · have := downF _ _ h
      omega
    · have := upH (g b) (g a) (by omega)
      omega
  · have ord : g q ≤ g p := by
      apply Decidable.byContradiction
      intro h
      have := downF (g p) (g q) (by omega)
      omega
    exact downH _ _ ord

theorem versus_zero {f h : P → Int} (agree : Compatible f h) (z : P)
    (fz : f z = 0) (hz : h z = 0) (p : P) :
    (0 < f p → 0 ≤ h p) ∧ (f p < 0 → h p ≤ 0) := by
  constructor
  · intro hp
    have := agree z p (by omega)
    omega
  · intro hp
    have := agree p z (by omega)
    omega

/-- A test at rank d. There is no condition at equality. -/
def Separates (f : P → Int) (x d : Nat) (a b : P) : Prop :=
  (x < d → f a < f b) ∧ (d < x → f b < f a)

/-- Only tests strictly between the two ranks are required. -/
def Tests (f h : P → Int) (x y : Nat) : Prop :=
  ∀ d, (x < d ∧ d < y) ∨ (y < d ∧ d < x) →
    ∃ a b, Separates f x d a b ∧ Separates h y d a b

def Adjacent (x y : Nat) : Prop := x ≤ y + 1 ∧ y ≤ x + 1

theorem close_ranks {f h : P → Int} {x y : Nat} (agree : Compatible f h)
    (tests : Tests f h x y) : Adjacent x y := by
  constructor
  · apply Decidable.byContradiction
    intro far
    obtain ⟨a, b, hx, hy⟩ := tests (y + 1) (Or.inr (by omega))
    have fx := agree b a (hx.2 (by omega))
    have fy := hy.1 (by omega)
    omega
  · apply Decidable.byContradiction
    intro far
    obtain ⟨a, b, hx, hy⟩ := tests (x + 1) (Or.inl (by omega))
    have fx := agree a b (hx.1 (by omega))
    have fy := hy.2 (by omega)
    omega

def twoBins (pool : List U) (rank : U → Nat) (k : Nat) :=
  pool.filter fun u => decide (rank u = k ∨ rank u = k + 1)

/-- Pairwise closeness places the whole group in the same two bins. -/
theorem same_bins (users : List U) (rank : U → Nat)
    (near : ∀ u ∈ users, ∀ v ∈ users, Adjacent (rank u) (rank v)) :
    ∃ k, ∀ u ∈ users, rank u = k ∨ rank u = k + 1 := by
  match users with
  | [] => exact ⟨0, by simp⟩
  | a :: us =>
    have first := near a (by simp)
    by_cases low : ∃ u ∈ a :: us, rank u < rank a
    · obtain ⟨u, hu, lt⟩ := low
      refine ⟨rank u, ?_⟩
      intro v hv
      have lower := (first v hv).1
      have upper := (near u hu v hv).2
      omega
    · refine ⟨rank a, ?_⟩
      intro v hv
      have lower : ¬ rank v < rank a := fun h => low ⟨v, hv, h⟩
      have upper := (first v hv).2
      omega

/-- A chosen member may use just the adjacent bin pairs that contain it. -/
theorem member_bound (users pool : List U) (rank : U → Nat) (limit : Nat)
    (unique : users.Nodup) (eligible : users ⊆ pool)
    (near : ∀ u ∈ users, ∀ v ∈ users, Adjacent (rank u) (rank v))
    (u : U) (member : u ∈ users)
    (cap : ∀ k, rank u = k ∨ rank u = k + 1 → (twoBins pool rank k).length ≤ limit) :
    users.length ≤ limit := by
  obtain ⟨k, hk⟩ := same_bins users rank near
  have sub : users ⊆ twoBins pool rank k := by
    intro v hv
    exact List.mem_filter.mpr ⟨eligible hv, decide_eq_true (hk v hv)⟩
  exact Nat.le_trans (unique.length_le_of_subset sub) (cap k (hk u member))

theorem bucket_bound (users pool : List U) (rank : U → Nat) (limit : Nat)
    (unique : users.Nodup) (eligible : users ⊆ pool)
    (near : ∀ u ∈ users, ∀ v ∈ users, Adjacent (rank u) (rank v))
    (cap : ∀ k, (twoBins pool rank k).length ≤ limit) :
    users.length ≤ limit := by
  cases users with
  | nil => exact Nat.zero_le _
  | cons u us =>
    exact member_bound (u :: us) pool rank limit unique eligible near u (by simp) (fun k _ => cap k)

/-- For a fixed signature class, including the chosen sign convention,
every user is in the pool and appears at most once. -/
theorem sharing_bound (users pool : List U) (rank : U → Nat) (limit : Nat)
    (gate : P → Int) (endpoint : U → P → Int)
    (unique : users.Nodup) (eligible : users ⊆ pool)
    (factors : ∀ u ∈ users, Factors gate (endpoint u))
    (anchors : ∀ u ∈ users, ∀ v ∈ users, Aligned (endpoint u) (endpoint v))
    (tests : ∀ u ∈ users, ∀ v ∈ users, Tests (endpoint u) (endpoint v) (rank u) (rank v))
    (cap : ∀ k, (twoBins pool rank k).length ≤ limit) :
    users.length ≤ limit := by
  refine bucket_bound users pool rank limit unique eligible ?_ cap
  intro u hu v hv
  exact close_ranks (no_conflict (factors u hu) (factors v hv) (anchors u hu v hv))
    (tests u hu v hv)

/-- No anchor is needed when the other endpoint ties at both extremes. -/
theorem sandwich {g f h : P → Int} (hf : Factors g f) (hh : Factors g h)
    {p q r : P} (left : f p < f q) (right : f q < f r)
    (tie : h p = h r) : h q = h p := by
  by_cases high : h p < h q
  · have := no_conflict hf hh ⟨p, q, left, high⟩ q r right
    omega
  by_cases low : h q < h r
  · have := no_conflict hf hh ⟨q, r, right, low⟩ p q left
    omega
  omega

def exponents : List Int := [-18, -17, -15, -12, -5, 2, 9, 13, 17, 18]

private theorem all_offsets : (List.range 73).all (fun i =>
    exponents.any fun a => exponents.any fun b => decide (a - b = (i : Int) - 36)) = true := by
  decide

/-- All integer differences in the stated range have a pair of representatives. -/
theorem exponent_difference (d : Int) (lo : -36 ≤ d) (hi : d ≤ 36) :
    ∃ a ∈ exponents, ∃ b ∈ exponents, a - b = d := by
  have h := List.all_eq_true.mp all_offsets (d + 36).toNat (List.mem_range.mpr (by omega))
  rw [List.any_eq_true] at h
  obtain ⟨a, ha, h⟩ := h
  obtain ⟨b, hb, h⟩ := List.any_eq_true.mp h
  have := of_decide_eq_true h
  exact ⟨a, ha, b, hb, by omega⟩

end BF16Order
