import Std

/-! State representations at fixed coins and public context. P contains
the admitted computation prefixes at one step. S and Z can be raw bit
patterns of a scalar or an entire register tuple. -/

namespace BF16Reversible

variable {P S Z : Type}

def Recovers (s : P → S) (z : P → Z) (d : Z → S) : Prop :=
  ∀ p, d (z p) = s p

def Canonical (s : P → S) (z : P → Z) : Prop :=
  ∀ p q, s p = s q → z p = z q

def Encodes (s : P → S) (z : P → Z) (e : S → Z) : Prop :=
  ∀ p, e (s p) = z p

variable {s : P → S} {z : P → Z} {d : Z → S} {e : S → Z}

/-- Decodability gives one direction. Canonicality is the converse. -/
theorem recovered_eq (exact : Recovers s z d) {p q : P} (same : z p = z q) :
    s p = s q := by
  rw [← exact p, ← exact q, same]

theorem same_partition (exact : Recovers s z d) (canonical : Canonical s z) (p q : P) :
    z p = z q ↔ s p = s q :=
  ⟨recovered_eq exact, canonical p q⟩

/-- The fallback extends the encoder outside its reachable domain. Choice
establishes existence only, with no assertion of an efficient implementation. -/
theorem canonical_iff_encoder (fallback : Z) :
    Canonical s z ↔ ∃ f, Encodes s z f := by
  classical
  constructor
  · intro canonical
    let f := fun x : S => if h : ∃ p, s p = x then z h.choose else fallback
    refine ⟨f, ?_⟩
    intro p
    have h : ∃ q, s q = s p := ⟨p, rfl⟩
    unfold f
    rw [dite_eq_left h]
    exact canonical _ _ h.choose_spec
  · rintro ⟨f, enc⟩ p q same
    rw [← enc p, ← enc q, same]

/-- The inverse laws and uniqueness apply only on the images of s and z. -/
theorem representation (fallback : Z) (exact : Recovers s z d)
    (canonical : Canonical s z) :
    ∃ f, Encodes s z f ∧
      (∀ p, d (f (s p)) = s p) ∧
      (∀ p, f (d (z p)) = z p) ∧
      (∀ f', Encodes s z f' → ∀ p, f' (s p) = f (s p)) := by
  obtain ⟨f, enc⟩ := (canonical_iff_encoder fallback).mp canonical
  exact ⟨f, enc, fun p => by rw [enc p, exact p],
    fun p => by rw [exact p, enc p], fun _ alt p => (alt p).trans (enc p).symm⟩

variable {Q T W U : Type} {t : Q → T} {w : Q → W} {d' : W → T} {e' : T → W}
variable {edge : P → U → Q → Prop} {h : S → U → T} {k : Z → U → W}

/-- Only reachable edges constrain the transition. U denotes the original
input group, with any fixed local input transformation absorbed into k. -/
def Advances (allowed : P → U → Q → Prop) (src : P → S) (dst : Q → T)
    (step : S → U → T) : Prop :=
  ∀ p u q, allowed p u q → step (src p) u = dst q

theorem decoded_transition (before : Recovers s z d) (after : Recovers t w d')
    (native : Advances edge s t h) (coded : Advances edge z w k)
    {p : P} {u : U} {q : Q} (allowed : edge p u q) :
    d' (k (z p) u) = h (d (z p)) u := by
  rw [coded p u q allowed, after q, before p, native p u q allowed]

/-- Given canonical encodings, commuting with the native step is necessary
and sufficient to produce the required next encoding on every allowed edge. -/
theorem commutes_iff (before : Encodes s z e) (after : Encodes t w e')
    (native : Advances edge s t h) :
    Advances edge z w k ↔
      ∀ p u q, edge p u q → k (e (s p)) u = e' (h (s p) u) := by
  unfold Advances
  constructor <;> intro rule p u q allowed <;>
    simpa only [before p, native p u q allowed, after q] using rule p u q allowed

/-- No inverse of the rounded numerical operation is required. -/
theorem recoded_transition (before : Recovers s z d) (after : Encodes t w e')
    (native : Advances edge s t h) (coded : Advances edge z w k)
    {p : P} {u : U} {q : Q} (allowed : edge p u q) :
    k (z p) u = e' (h (d (z p)) u) := by
  rw [coded p u q allowed, before p, native p u q allowed, after q]

/-- The index may include step, layout and the shared public context.
Equality covers exactly the states specified by the caller. -/
theorem trace_eq {I : Type} {Prefix Native Exposed : I → Type}
    (state : ∀ i, Prefix i → Native i) (out : ∀ i, Prefix i → Exposed i)
    (canonical : ∀ i, Canonical (state i) (out i))
    (p q : ∀ i, Prefix i) (same : ∀ i, state i (p i) = state i (q i)) :
    (fun i => out i (p i)) = (fun i => out i (q i)) :=
  funext fun i => canonical i (p i) (q i) (same i)

/-- A commutation test at two states suffices to fix the initial code
when the native numerical transition satisfies the stated alternative.
Only separation from init on one-step results is needed. -/
theorem fixed_init (H : S → U → S) (init : S) (plus minus : U) (E : S → S)
    (cancel : H (H init plus) minus = init)
    (distinguish : ∀ c, (∃ u, H init u ≠ init ∧ H c u = c) ∨ H (H c plus) minus = init)
    (separates : ∀ u, E (H init u) = E init → H init u = init)
    (first : ∀ u, E (H init u) = H (E init) u)
    (second : E (H (H init plus) minus) = H (E (H init plus)) minus) :
    E init = init := by
  rcases distinguish (E init) with ⟨u, moved, unchanged⟩ | back
  · exact False.elim (moved (separates u ((first u).trans unchanged)))
  · rwa [← first plus, ← second, cancel] at back

/-- One fixed output encoding and an injection chosen before the next
input group. A neutral group determines the injection at each prefix.
The proof uses neither injectivity of E nor invertibility of H. -/
theorem fixed_code (H : S → U → S) (zeroBlock : U) (init : S)
    (E : S → S) (A : List U → S) (limit : Nat)
    (neutral : ∀ v, H v zeroBlock = v) (start : E init = init)
    (step : ∀ p : List U, p.length < limit → ∀ u,
      H (A p) u = E (H (p.foldl H init) u)) :
    (∀ p : List U, p.length ≤ limit → E (p.foldl H init) = p.foldl H init) ∧
    (∀ p : List U, p.length < limit → A p = p.foldl H init) := by
  have code : ∀ p : List U, p.length < limit → A p = E (p.foldl H init) := by
    intro p hp
    simpa only [neutral] using step p hp zeroBlock
  have rev : ∀ q : List U, q.length ≤ limit →
      E (q.reverse.foldl H init) = q.reverse.foldl H init := by
    intro q
    induction q with
    | nil => exact fun _ => start
    | cons u q ih =>
      intro len
      have lt : q.length < limit := len
      have ok : q.reverse.length < limit := by simpa only [List.length_reverse]
      rw [List.reverse_cons, List.foldl_append]
      change E (H (q.reverse.foldl H init) u) = H (q.reverse.foldl H init) u
      rw [← step q.reverse ok u, code q.reverse ok, ih (Nat.le_of_lt lt)]
  have fixed : ∀ p : List U, p.length ≤ limit → E (p.foldl H init) = p.foldl H init := by
    intro p hp
    simpa only [List.reverse_reverse] using rev p.reverse (by simpa only [List.length_reverse])
  exact ⟨fixed, fun p hp => (code p hp).trans (fixed p (Nat.le_of_lt hp))⟩

end BF16Reversible
