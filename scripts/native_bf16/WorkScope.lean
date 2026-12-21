import Std

/-! Finite counts for a verifier using fresh coins. A seed can contain a
whole sequence of coins, including those for attempts that stop early.
All maps and correctness premises are supplied by the caller. -/

namespace BF16WorkScope

variable {Seed View Obj Claim Event Index : Type}

/-- No independence assumption is needed for the two events. -/
private theorem count_or (seeds : List Seed) (p q : Seed → Bool) :
    seeds.countP (fun s => p s || q s) ≤ seeds.countP p + seeds.countP q := by
  induction seeds with
  | nil => simp
  | cons s ss ih =>
    simp only [List.countP_cons]
    cases hp : p s <;> cases hq : q s <;> simp <;> omega

/-- A simultaneous bound for any finite list of events on the same coin space. -/
theorem finite_union (seeds : List Seed) (tests : List Index)
    (bad : Index → Seed → Bool) (budget : Index → Nat)
    (bounds : ∀ i ∈ tests, seeds.countP (bad i) ≤ budget i) :
    seeds.countP (fun s => tests.any (fun i => bad i s)) ≤ (tests.map budget).sum := by
  induction tests with
  | nil => simp
  | cons i is ih =>
    have first := bounds i (by simp)
    have rest := ih (fun j hj => bounds j (List.mem_cons_of_mem _ hj))
    simp only [List.any_cons, List.map_cons, List.sum_cons]
    exact Nat.le_trans (count_or seeds (bad i) (fun s => is.any (fun j => bad j s)))
      (Nat.add_le_add first rest)

/-- The two views share a coin space. The verifier's Boolean decision
can include testing whether the award reaches a fixed positive floor. -/
theorem separation [DecidableEq View] (seeds : List Seed) (left right : Seed → View)
    (accept : Seed → View → Bool) {A B : Nat}
    (miss : seeds.countP (fun s => !(accept s (left s))) ≤ A)
    (hit : seeds.countP (fun s => accept s (right s)) ≤ B) :
    seeds.length ≤ seeds.countP (fun s => decide (left s ≠ right s)) + A + B := by
  let diff := fun s => decide (left s ≠ right s)
  let reject := fun s => !(accept s (left s))
  let grant := fun s => accept s (right s)
  have full : seeds.countP (fun s => (diff s || reject s) || grant s) = seeds.length := by
    apply List.countP_eq_length.mpr
    intro s _
    by_cases h : left s = right s
    · simp [diff, reject, grant, h]
    · simp [diff, h]
  calc
    seeds.length = _ := full.symm
    _ ≤ _ := count_or seeds (fun s => diff s || reject s) grant
    _ ≤ _ := Nat.add_le_add
      (Nat.le_trans (count_or seeds diff reject) (Nat.add_le_add_left miss _)) hit

/-- Evidence generated solely from equal semantic objects and common coins
has no view difference. The objects may themselves depend on the coins. -/
theorem semantic_view (seeds : List Seed) (x y : Seed → Obj)
    (evidence : Seed → Obj → View) (accept : Seed → View → Bool)
    (same : ∀ s ∈ seeds, x s = y s) {A B : Nat}
    (miss : seeds.countP (fun s => !(accept s (evidence s (x s)))) ≤ A)
    (hit : seeds.countP (fun s => accept s (evidence s (y s))) ≤ B) :
    seeds.length ≤ A + B := by
  classical
  have empty : seeds.countP (fun s => decide (evidence s (x s) ≠ evidence s (y s))) = 0 := by
    apply List.countP_eq_zero.mpr
    intro s hs
    simp [same s hs]
  have gap := separation seeds (fun s => evidence s (x s)) (fun s => evidence s (y s))
    accept miss hit
  rwa [empty, Nat.zero_add] at gap

/-- Claims are paid from distinct actual events, one unit per event.
Event identity and membership refer to actual execution, not a reported log. -/
theorem credit_bound (claims : List Claim) (credit : Claim → Nat)
    (witness : Claim → List Event) (actual : List Event)
    (enough : ∀ c ∈ claims, credit c ≤ (witness c).length)
    (unique : (claims.flatMap witness).Nodup)
    (included : claims.flatMap witness ⊆ actual) :
    (claims.map credit).sum ≤ actual.length := by
  apply Nat.le_trans _ (unique.length_le_of_subset included)
  clear unique included
  induction claims with
  | nil => simp
  | cons c cs ih =>
    have first := enough c (by simp)
    have rest := ih (fun j hj => enough j (List.mem_cons_of_mem _ hj))
    simpa only [List.map_cons, List.sum_cons, List.flatMap_cons, List.length_append] using
      Nat.add_le_add first rest

/-- If real event witnesses exist outside a list of exceptional events,
the number of coins yielding excess total credit is at most the sum of
the exception budgets. Claims and costs may vary with the whole run. -/
theorem resource_soundness (seeds : List Seed) (tests : List Index)
    (bad : Index → Seed → Bool) (budget : Index → Nat)
    (claims : Seed → List Claim) (credit : Seed → Claim → Nat) (actual : Seed → List Event)
    (bounds : ∀ i ∈ tests, seeds.countP (bad i) ≤ budget i)
    (certified : ∀ s ∈ seeds, (∀ i ∈ tests, bad i s = false) →
      ∃ witness : Claim → List Event,
        (∀ c ∈ claims s, credit s c ≤ (witness c).length) ∧
        ((claims s).flatMap witness).Nodup ∧ (claims s).flatMap witness ⊆ actual s) :
    seeds.countP (fun s => decide ((actual s).length < ((claims s).map (credit s)).sum))
      ≤ (tests.map budget).sum := by
  let excess := fun s => decide ((actual s).length < ((claims s).map (credit s)).sum)
  let fail := fun s => tests.any (fun i => bad i s)
  have cover : ∀ s ∈ seeds, fail s = false → excess s = false := by
    intro s hs ok
    have clean : ∀ i ∈ tests, bad i s = false := by
      intro i hi
      cases h : bad i s with
      | false => rfl
      | true =>
        have : fail s = true := List.any_eq_true.mpr ⟨i, hi, h⟩
        simp [ok] at this
    obtain ⟨w, size, unique, incl⟩ := certified s hs clean
    exact decide_eq_false (Nat.not_lt.mpr (credit_bound (claims s) (credit s) w
      (actual s) size unique incl))
  apply Nat.le_trans _ (finite_union seeds tests bad budget bounds)
  change seeds.countP excess ≤ seeds.countP fail
  clear certified bounds
  induction seeds with
  | nil => simp
  | cons s ss ih =>
    have rest := ih (fun j hj => cover j (List.mem_cons_of_mem _ hj))
    simp only [List.countP_cons]
    cases h : fail s with
    | false => simp [cover s (by simp) h, rest]
    | true => cases h' : excess s <;> simp <;> omega

end BF16WorkScope
