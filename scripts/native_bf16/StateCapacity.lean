import Std

/-! Finite-state separation of overlapping tails. The graph-to-state map,
validity of the numerical error bounds and distinguishability on the probe
domain are supplied by the caller. -/

namespace BF16StateCapacity

private def M : Rat := 251 / 128
private def Z : Rat := 62 / 2^15

theorem scale_gap : (1 : Rat) / 128 ≤ 1 - M / 2 := by decide +kernel

/-- Distinct features or rows. Each separation exceeds two error radii. -/
theorem joint_margins :
    (4 * ((9/4)*M + (129/64)*9/2^14 + 1/2^10) / (2^20 - 4) < 17/10^6) ∧
    (2 * 17/10^6 : Rat) < (3/8)/128 - (129/64)*18/2^14 ∧
    (2 * 17/10^6 : Rat) < (5/8)/2^14 := by
  decide +kernel

/-- Earlier checkpoint of an ordered pair of distinct endpoints. -/
theorem early_margins :
    (2 * ((3/2)*(M+Z) + 1) / (2^20 - 2) < 8/10^6) ∧
    (2 * 8/10^6 : Rat) < (3/4)/128 - 3*Z ∧
    (2 * 8/10^6 : Rat) < (3/4)/2^15 := by
  decide +kernel

/-- Later checkpoint including the absolute contribution of the earlier terms. -/
theorem late_margins :
    (3/2)*(M+Z)/2^13 < 3/2^13 ∧
    3/2^13 + 3*((3/2)*M + 3/2^13 + 1/2^71)/(2^20 - 3) < 4/10^4 ∧
    (2 * 4/10^4 : Rat) < (3/4)/128 := by
  decide +kernel

/-- Observations in common integer units, e.g. on one separating coordinate. -/
theorem separated {x y u v : Int} {r : Nat} (left : (u - x).natAbs ≤ r)
    (right : (v - y).natAbs ≤ r) (gap : 2*r < (x-y).natAbs) : u ≠ v := by
  omega

def joint := 72 * (503^2 - 255^2) * 19^2
def early := 26 * 248 * 124
def late := 23 * 248

theorem sizes : joint = 4886080128 ∧ 2^32 < joint ∧
    early * late = 4560644608 ∧ 2^32 < early * late := by
  decide

theorem pigeonhole {n cap : Nat} (large : cap < n) (code : Fin n → Fin cap)
    (identifies : Function.Injective code) : False := by
  have unique : ((List.finRange n).map code).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange n).imp fun ne eq => ne (identifies eq))
  have sub : (List.finRange n).map code ⊆ List.finRange cap :=
    fun _ _ => List.mem_finRange _
  have bound : n ≤ cap := by simpa using unique.length_le_of_subset sub
  exact Nat.not_le_of_lt large bound

/-- The later observation identifies y. After fixing y, the earlier
observation must identify x, even if it reads y separately. -/
def Triangular {m n cap : Nat} (code : Fin m → Fin n → Fin cap) : Prop :=
  (∀ x y x' y', code x y = code x' y' → y = y') ∧
  (∀ x x' y, code x y = code x' y → x = x')

theorem triangular {m n cap : Nat} (large : cap < m*n)
    (code : Fin m → Fin n → Fin cap) (identifies : Triangular code) : False := by
  have pos : 0 < n := Nat.pos_of_ne_zero (fun h => by simp [h] at large)
  let x (i : Fin (m*n)) : Fin m := ⟨i.val / n, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩
  let y (i : Fin (m*n)) : Fin n := ⟨i.val % n, Nat.mod_lt _ pos⟩
  apply pigeonhole large (fun i => code (x i) (y i))
  intro i j h
  change code (x i) (y i) = code (x j) (y j) at h
  have eqy := identifies.1 _ _ _ _ h
  rw [eqy] at h
  have eqx := identifies.2 _ _ _ h
  have div : i.val / n = j.val / n := congrArg Fin.val eqx
  have rem : i.val % n = j.val % n := congrArg Fin.val eqy
  apply Fin.ext
  calc
    i.val = n * (i.val / n) + i.val % n := (Nat.div_add_mod _ _).symm
    _ = n * (j.val / n) + j.val % n := by rw [div, rem]
    _ = j.val := Nat.div_add_mod _ _

/-- The numerical argument assigns one of these two encodings to any
intersection of selected tails. -/
def SharedState : Prop :=
  (∃ s : Fin joint → Fin (2^32), Function.Injective s) ∨
  (∃ s : Fin early → Fin late → Fin (2^32), Triangular s)

theorem no_shared : ¬ SharedState := by
  rintro (⟨s, hs⟩ | ⟨s, hs⟩)
  · exact pigeonhole sizes.2.1 s hs
  · exact triangular sizes.2.2.2 s hs

variable {C : Type} {gates : Nat}

private theorem unique_tails (xs : List C) (tail : C → List (Fin gates))
    (chain : ∀ x ∈ xs, (tail x).Nodup)
    (overlap : xs.Pairwise fun x y => ∀ g ∈ tail x, g ∈ tail y → SharedState) :
    (xs.flatMap tail).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.mp overlap
    have ht := ih (fun y hy => chain y (List.mem_cons_of_mem _ hy)) rest
    rw [List.flatMap_cons, List.nodup_append]
    refine ⟨chain x (by simp), ht, ?_⟩
    intro g hg f hf eq
    obtain ⟨y, hy, hfy⟩ := List.mem_flatMap.mp hf
    exact no_shared (first y hy g hg (eq.symm ▸ hfy))

/-- There is one entry in xs for each selected row, feature and endpoint.
The required tail lengths h may vary from one entry to the next. -/
theorem tail_count (xs : List C) (tail : C → List (Fin gates)) (h : C → Nat)
    (chain : ∀ x ∈ xs, (tail x).Nodup)
    (enough : ∀ x ∈ xs, h x ≤ (tail x).length)
    (overlap : xs.Pairwise fun x y => ∀ g ∈ tail x, g ∈ tail y → SharedState) :
    (xs.map h).sum ≤ gates := by
  have unique := unique_tails xs tail chain overlap
  have sub : xs.flatMap tail ⊆ List.finRange gates := fun _ _ => List.mem_finRange _
  have limit : (xs.flatMap tail).length ≤ gates := by
    simpa using unique.length_le_of_subset sub
  apply Nat.le_trans _ limit
  clear unique limit sub chain overlap
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have here := enough x (by simp)
    have rest := ih (fun y hy => enough y (List.mem_cons_of_mem _ hy))
    simpa only [List.map_cons, List.sum_cons, List.flatMap_cons, List.length_append] using
      Nat.add_le_add here rest

variable {R : Type}

private theorem segment_account (rs : List R) (q a : R → Nat)
    (paid : ∀ g ∈ rs, 0 < q g → 0 < a g) :
    (rs.map (fun g => q g - a g)).sum + (rs.map (fun g => min (q g) (a g))).sum =
      (rs.map q).sum ∧
    (0 < (rs.map q).sum → 0 < (rs.map (fun g => min (q g) (a g))).sum) ∧
    (rs.map (fun g => min (q g) (a g))).sum ≤ (rs.map a).sum := by
  induction rs with
  | nil => simp
  | cons g rs ih =>
    have head := paid g (by simp)
    have rest := ih (fun r hr => paid r (List.mem_cons_of_mem _ hr))
    simp only [List.map_cons, List.sum_cons]
    omega

/-- Each terminal receives its exact demand in clipped charges. A positive
charge has at least one binary operation after free unary steps are skipped.
The cap is for selected segments only. The sum of region costs is counted
with multiplicity here, so using it as a graph cost needs disjoint tails. -/
theorem clipped_cap (xs : List C) (tail : C → List R) (q : C → R → Nat)
    (a : R → Nat) (h : C → Nat)
    (positive : ∀ x ∈ xs, 0 < h x)
    (filled : ∀ x ∈ xs, ((tail x).map (q x)).sum = h x)
    (paid : ∀ x ∈ xs, ∀ g ∈ tail x, 0 < q x g → 0 < a g) :
    let K := (xs.map h).sum
    let D := (xs.map fun x => ((tail x).map fun g => q x g - a g).sum).sum
    let kept := (xs.map fun x => ((tail x).map fun g => min (q x g) (a g)).sum).sum
    D + kept = K ∧ xs.length ≤ kept ∧ kept ≤ ((xs.flatMap tail).map a).sum ∧
      D ≤ K - xs.length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have hp := positive x (by simp)
    have eq := filled x (by simp)
    have first := segment_account (tail x) (q x) a (paid x (by simp))
    have rest := ih (fun y hy => positive y (List.mem_cons_of_mem _ hy))
      (fun y hy => filled y (List.mem_cons_of_mem _ hy))
      (fun y hy => paid y (List.mem_cons_of_mem _ hy))
    simp only [List.map_cons, List.sum_cons, List.length_cons, List.flatMap_cons,
      List.map_append, List.sum_append]
    omega

end BF16StateCapacity
