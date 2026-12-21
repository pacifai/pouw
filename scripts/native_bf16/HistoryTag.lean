import Std

/-! Exact arithmetic for a streaming weighted sum.
The two histories and all other terms are fixed before varying one coefficient.
This file uses only the stated algebraic identities, without a sampling model. -/

namespace BF16HistoryTag

section Sum

variable {K : Type} [Zero K] [Add K] [Sub K] [Mul K]

/-- These identities hold in any field. -/
structure Laws (K : Type) [Zero K] [Add K] [Sub K] [Mul K] : Prop where
  dropLeft : ∀ a x y : K, (a + x) - (a + y) = x - y
  dropRight : ∀ a x y : K, (x + a) - (y + a) = x - y
  subMul : ∀ r s x : K, r * x - s * x = (r - s) * x
  subZero : ∀ r s : K, r - s = 0 → r = s
  mulCancel : ∀ d x y : K, d ≠ 0 → d * x = d * y → x = y
  zeroMul : ∀ x : K, 0 * x = 0

/-- Each list entry is a coefficient paired with its observed value. -/
def run (state : K) : List (K × K) → K
  | [] => state
  | (r, x) :: rest => run (state + r * x) rest

def tag (terms : List (K × K)) : K := run 0 terms

omit [Zero K] [Sub K] in
theorem run_append (pre post : List (K × K)) (s : K) :
    run s (pre ++ post) = run (run s pre) post := by
  induction pre generalizing s with
  | nil => rfl
  | cons p pre ih =>
    obtain ⟨r, x⟩ := p
    exact ih (s + r * x)

/-- A common suffix preserves the difference of incoming states. -/
theorem suffix_diff (f : Laws K) (post : List (K × K)) (s t : K) :
    run s post - run t post = s - t := by
  induction post generalizing s t with
  | nil => rfl
  | cons p post ih =>
    obtain ⟨r, x⟩ := p
    exact (ih (s + r * x) (t + r * x)).trans (f.dropRight _ _ _)

/-- Change a single coefficient at any point of the stream. -/
theorem coefficient_diff (f : Laws K) (pre post : List (K × K)) (x r s : K) :
    tag (pre ++ (r, x) :: post) - tag (pre ++ (s, x) :: post) = (r - s) * x := by
  unfold tag
  rw [run_append, run_append, run, run, suffix_diff f, f.dropLeft, f.subMul]

/-- Even if other observations differ, at most one coefficient can produce
equal tags. Each history's prefix and suffix must stay fixed across both tests. -/
theorem at_most_one (f : Laws K) (p q u v : List (K × K)) {x y r s : K} (diff : x ≠ y)
    (hr : tag (p ++ (r, x) :: u) = tag (q ++ (r, y) :: v))
    (hs : tag (p ++ (s, x) :: u) = tag (q ++ (s, y) :: v)) : r = s := by
  have common : (r - s) * x = (r - s) * y := by
    rw [← coefficient_diff f p u x, ← coefficient_diff f q v y, hr, hs]
  apply f.subZero
  apply Classical.byContradiction
  exact fun nonzero => diff (f.mulCancel _ _ _ nonzero common)

/-- If the observations differ at exactly one position, every nonzero
coefficient at that position distinguishes the histories. -/
theorem single_change (f : Laws K) (pre post : List (K × K)) {x y r : K}
    (diff : x ≠ y) (nonzero : r ≠ 0) :
    tag (pre ++ (r, x) :: post) ≠ tag (pre ++ (r, y) :: post) := by
  intro equal
  apply nonzero
  apply at_most_one f pre pre post post diff equal
  unfold tag
  rw [run_append, run_append, run, run, f.zeroMul, f.zeroMul]

end Sum

/-- The sign is separate from the nonnegative FP32 magnitude word. -/
def Valid (mag sign : Nat) : Prop :=
  (mag = 0 ∨ (47 * 2^23 ≤ mag ∧ mag < 162 * 2^23)) ∧ sign ≤ 1

/-- Codes 0 and 1 represent the two signs of zero. -/
def encode (mag sign : Nat) : Nat :=
  if mag = 0 then sign else 2 * (mag - 47 * 2^23 + 1) + sign

theorem encode_lt {m s : Nat} (h : Valid m s) : encode m s < 2^31 - 1 := by
  unfold Valid at h
  unfold encode
  split <;> omega

theorem encode_injective {m s n t : Nat} (hm : Valid m s) (hn : Valid n t)
    (eq : encode m s = encode n t) : m = n ∧ s = t := by
  unfold Valid at hm hn
  unfold encode at eq
  split at eq <;> split at eq <;> omega

end BF16HistoryTag
