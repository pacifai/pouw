import Std

/-! A necessary condition for bit-identical, separate, same-domain BF16 input
maps. Inputs are integers in units of 2^-40. Only the specified sparse
dot observations need exact values in units of 2^-73. -/
namespace BF16Exact

abbrev Vec (k : Nat) := Fin k → Int
def one : Int := 1099511627776 -- 2^40
def step : Int := 8589934592 -- 2^33
def Sign (s : Int) := s = 1 ∨ s = -1

variable {k : Nat}
def spike (j : Fin k) (v : Int) : Vec k := fun i => if i = j then v else 0
def pair (x : Vec k) (i j : Fin k) : Vec k :=
  fun t => if t = i ∨ t = j then x t else 0

structure Grid (D : Int → Prop) : Prop where
  zero : D 0
  tiny : D 128
  plus : D one
  minus : D (-one)
  range : ∀ a, D a → a = 0 ∨ (128 ≤ a ∧ a ≤ one) ∨ (-one ≤ a ∧ a ≤ -128)

def Box (D : Int → Prop) (y : Vec k) : Prop := ∀ i, D (y i)

variable {D : Int → Prop} {A : Vec k → Prop} {dot : Vec k → Vec k → Int}

theorem spike_box (grid : Grid D) (j : Fin k) {v : Int} (ok : D v) :
    Box D (spike j v) := by
  intro i
  unfold spike
  split
  · exact ok
  · exact grid.zero

structure Observations (A : Vec k → Prop) (D : Int → Prop)
    (dot : Vec k → Vec k → Int) : Prop where
  zero : ∀ y, Box D y → dot (fun _ => 0) y = 0
  left : ∀ y, Box D y → ∀ j s, Sign s →
    dot (spike j (s * one)) y = step * (s * y j)
  right : ∀ x, A x → ∀ j s, Sign s →
    dot x (spike j (s * one)) = step * (s * x j)
  small : ∀ x, A x → Box D x → ∀ j, dot x (spike j 128) = x j
  two : ∀ x, A x → Box D x → ∀ i j, i ≠ j →
    (x i = one ∨ x i = -one) → (x j = one ∨ x j = -one) →
    dot x (pair x i j) = step * (2 * one)

theorem signed_axis (grid : Grid D) (obs : Observations A D dot) {x : Vec k}
    (valid : A x)
    (image : ∀ z, Box D z → ∃ t, D t ∧ dot x z = step * t)
    (hit : ∃ z, Box D z ∧ dot x z = step * one) :
    ∃ j s, Sign s ∧ x = spike j (s * one) := by
  have bounded : Box D x := by
    intro j
    obtain ⟨u, hu, eq⟩ := image _ (spike_box grid j grid.plus)
    have right := obs.right x valid j 1 (Or.inl rfl)
    simp only [Int.one_mul] at right
    rw [right] at eq
    have hx : x j = u := by unfold step at eq; omega
    exact hx.symm ▸ hu
  have entries : ∀ j, x j ≠ 0 → (x j = one ∨ x j = -one) := by
    intro j h
    obtain ⟨u, hu, eq⟩ := image _ (spike_box grid j grid.tiny)
    rw [obs.small x valid bounded] at eq
    have a := grid.range _ (bounded j)
    have b := grid.range _ hu
    unfold one at a b ⊢
    unfold step at eq
    omega
  have someEntry : ∃ j, x j ≠ 0 := by
    apply Classical.byContradiction
    intro no
    have zx : x = fun _ => 0 :=
      funext fun i => Classical.byContradiction fun ni => no ⟨i, ni⟩
    obtain ⟨z, ok, eq⟩ := hit
    -- Zero as a left row is handled by a separate native observation.
    rw [zx] at eq
    have v := obs.zero z ok
    unfold step one at eq
    omega
  obtain ⟨j, hj⟩ := someEntry
  have unique : ∀ i, i ≠ j → x i = 0 := by
    intro i ne
    apply Classical.byContradiction
    intro hi
    have hp : Box D (pair x i j) := by
      intro t
      unfold pair
      split
      · exact bounded t
      · exact grid.zero
    obtain ⟨u, hu, eq⟩ := image _ hp
    rw [obs.two x valid bounded i j ne (entries i hi) (entries j hj)] at eq
    have a := grid.range _ hu
    unfold one at a eq
    unfold step at eq
    omega
  have repr : x = spike j (x j) := by
    funext i
    by_cases e : i = j
    · simp [e, spike]
    · simp [spike, e, unique i e]
  rcases entries j hj with h | h
  · exact ⟨j, 1, Or.inl rfl, by simpa [h] using repr⟩
  · exact ⟨j, -1, Or.inr rfl, by simpa [h] using repr⟩

private theorem onto {Y : Type} (ys : List Y) (unique : ys.Nodup)
    (cover : ∀ y, y ∈ ys) (g : Y → Y) (inj : Function.Injective g) :
    Function.Surjective g := by
  intro y
  have nd : (ys.map g).Nodup :=
    List.pairwise_map.mpr (unique.imp fun ne eq => ne (inj eq))
  have present : y ∈ ys.map g := by
    apply Classical.byContradiction
    intro absent
    have nd' : (y :: ys.map g).Nodup := List.nodup_cons.mpr ⟨absent,nd⟩
    have sub : y :: ys.map g ⊆ ys := fun v _ => cover v
    have := nd'.length_le_of_subset sub
    simp at this
    omega
  obtain ⟨t, _, eq⟩ := List.mem_map.mp present
  exact ⟨t,eq⟩

/-- The encoders may mix rows. Only the two sides must be encoded separately.
The output at (i,j) is the ordinary same-coordinate dot of their rows. -/
theorem signed_permutation {X Y I J : Type}
    (grid : Grid D) (obs : Observations A D dot)
    (x : X → I → Vec k) (y : Y → J → Vec k)
    (xvalid : ∀ t i, A (x t i)) (yvalid : ∀ t j, Box D (y t j))
    (distinct : ∀ t u, (∀ j r, y t j r = y u j r) → t = u)
    (ys : List Y) (unique : ys.Nodup) (cover : ∀ t, t ∈ ys)
    (i₀ : I) (j₀ : J)
    (xp : ∀ r, ∃ t, x t i₀ = spike r one)
    (yp : ∀ v, Box D v → ∃ t, y t j₀ = v)
    (f : X → X) (g : Y → Y)
    (correct : ∀ t u i j, dot (x (f t) i) (y (g u) j) = dot (x t i) (y u j)) :
    ∃ (p : Fin k → Fin k) (s : Fin k → Int), (Function.Injective p ∧ Function.Surjective p) ∧
      (∀ r, Sign (s r)) ∧
      (∀ u j r, y (g u) j (p r) = s r * y u j r) ∧
      (∀ t i r, x (f t) i (p r) = s r * x t i r) := by
  have unitdot : ∀ v, Box D v → ∀ r, dot (spike r one) v = step * v r := by
    intro v hv r
    simpa only [Int.one_mul] using obs.left v hv r 1 (Or.inl rfl)
  have inj : Function.Injective g := by
    intro u v same
    apply distinct
    intro j r
    obtain ⟨t, ht⟩ := xp r
    have h := correct t u i₀ j
    rw [same, correct, ht, unitdot _ (yvalid v j), unitdot _ (yvalid u j)] at h
    unfold step at h
    omega
  have full := onto ys unique cover g inj
  have axis : ∀ r, ∃ l s, Sign s ∧ ∀ u j, y (g u) j l = s * y u j r := by
    intro r
    obtain ⟨t, ht⟩ := xp r
    have eq : ∀ u j, dot (x (f t) i₀) (y (g u) j) = step * y u j r := by
      intro u j
      rw [correct, ht, unitdot _ (yvalid u j)]
    have image : ∀ z, Box D z → ∃ w, D w ∧ dot (x (f t) i₀) z = step * w := by
      intro z hz
      obtain ⟨u, hu⟩ := yp z hz
      obtain ⟨v, hv⟩ := full u
      exact ⟨y v j₀ r, yvalid v j₀ r, by rw [← hu, ← hv, eq]⟩
    have hit : ∃ z, Box D z ∧ dot (x (f t) i₀) z = step * one := by
      obtain ⟨u, hu⟩ := yp _ (spike_box grid r grid.plus)
      exact ⟨y (g u) j₀, yvalid _ _, by simp [eq, hu, spike]⟩
    obtain ⟨l, s, hs, repr⟩ := signed_axis grid obs (xvalid _ _) image hit
    refine ⟨l, s, hs, ?_⟩
    intro u j
    have h := eq u j
    rw [repr, obs.left _ (yvalid _ _) l s hs] at h
    rcases hs with e | e <;> subst s <;> simp [step] at h ⊢ <;> omega
  let p := fun r => Classical.choose (axis r)
  let s := fun r => Classical.choose (Classical.choose_spec (axis r))
  have hsign : ∀ r, Sign (s r) :=
    fun r => (Classical.choose_spec (Classical.choose_spec (axis r))).1
  have rel : ∀ u j r, y (g u) j (p r) = s r * y u j r :=
    fun u j r => (Classical.choose_spec (Classical.choose_spec (axis r))).2 u j
  have pinj : Function.Injective p := by
    intro r l h
    apply Classical.byContradiction
    intro ne
    obtain ⟨u, hu⟩ := yp _ (spike_box grid r grid.plus)
    have eq := rel u j₀ r
    rw [h, rel, hu] at eq
    rcases hsign r with er | er <;> simp [spike, Ne.symm ne, er, one] at eq
  have surj := onto (List.finRange k) (List.nodup_finRange k) List.mem_finRange p pinj
  refine ⟨p,s,⟨pinj,surj⟩,hsign,rel,?_⟩
  intro t i r
  obtain ⟨u, hu⟩ := yp _ (spike_box grid r grid.plus)
  have gy : y (g u) j₀ = spike (p r) (s r * one) := by
    funext l
    obtain ⟨a, rfl⟩ := surj l
    rw [rel,hu]
    by_cases e : a = r
    · simp [e,spike]
    · have ne : p a ≠ p r := fun h => e (pinj h)
      simp [spike, e, ne]
  have h := correct t u i j₀
  have unith := obs.right (x t i) (xvalid _ _) r 1 (Or.inl rfl)
  simp only [Int.one_mul] at unith
  rw [gy, hu, obs.right _ (xvalid _ _) _ _ (hsign r), unith] at h
  rcases hsign r with e | e <;> simp [e,step] at h ⊢ <;> omega

/-- A perfect matching of source and destination groups induces a permutation p.
For any three groups the last contributor stays last by the sparse rounding
observation. Earlier members need not retain their mutual order. -/
def Last {d : Nat} (p : Fin d → Fin d) : Prop :=
  ∀ i j l, i ≠ j → i < l → j < l → p i < p l ∧ p j < p l

private theorem before {d : Nat} {p : Fin d → Fin d} (last : Last p)
    (i j : Fin d) (h : i < j) (two : 2 ≤ j.val) : p i < p j := by
  let l : Fin d := ⟨if i.val = 0 then 1 else 0, by split <;> omega⟩
  have ne : i ≠ l := by
    intro e
    have a : i.val = if i.val = 0 then 1 else 0 := congrArg Fin.val e
    split at a <;> omega
  have lt : l < j := by
    change (if i.val = 0 then 1 else 0) < j.val
    split <;> omega
  exact (last i l j ne h lt).1

private theorem lower {d : Nat} {p : Fin d → Fin d}
    (inj : Function.Injective p) (last : Last p)
    (j : Fin d) (two : 2 ≤ j.val) : j.val ≤ (p j).val := by
  obtain ⟨n, hn⟩ := j
  change 2 ≤ n at two
  change n ≤ _
  induction n with
  | zero => omega
  | succ m ih =>
    by_cases eq : m = 1
    · let z : Fin d := ⟨0, by omega⟩
      let o : Fin d := ⟨1, by omega⟩
      have diff : p z ≠ p o := fun h => Nat.zero_ne_one (congrArg Fin.val (inj h))
      have a := before last z ⟨m+1,hn⟩ (by change 0 < m+1; omega) two
      have b := before last o ⟨m+1,hn⟩ (by change 1 < m+1; omega) two
      omega
    · have lt : m < d := by omega
      have a := ih lt (by omega)
      have b := before last ⟨m,lt⟩ ⟨m+1,hn⟩ (Nat.lt_succ_self m) two
      omega

theorem group_fixed {d : Nat} {p : Fin d → Fin d}
    (inj : Function.Injective p) (last : Last p)
    (j : Fin d) (two : 2 ≤ j.val) : p j = j := by
  have lo := lower inj last j two
  have grow : ∀ n : Nat, ∀ hn : j.val + n < d,
      (p j).val + n ≤ (p ⟨j.val + n,hn⟩).val := by
    intro n
    induction n with
    | zero => intro h; simp
    | succ m ih =>
      intro hn
      have lt : j.val + m < d := by omega
      have a := ih lt
      have b := before last ⟨j.val+m,lt⟩ ⟨j.val+(m+1),hn⟩
        (Nat.lt_succ_self _) (by change 2 ≤ j.val + (m+1); omega)
      omega
  have up := grow (d - 1 - j.val) (by omega)
  omega

theorem group_cut {d : Nat} {p : Fin d → Fin d}
    (inj : Function.Injective p) (last : Last p)
    (j : Fin d) (c : Nat) (two : 2 ≤ c) : (p j).val < c ↔ j.val < c := by
  by_cases h : 2 ≤ j.val
  · rw [group_fixed inj last j h]
  by_cases big : c < d
  · let v : Fin d := ⟨c,big⟩
    have a := before last j v (by change j.val < c; omega) two
    rw [group_fixed inj last v two] at a
    change (p j).val < c at a
    omega
  · omega

end BF16Exact
