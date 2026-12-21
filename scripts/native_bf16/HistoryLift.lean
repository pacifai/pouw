import Std

/-! Fix all coins and public parameters. S is the native state, U an input
group, A the auxiliary history and Z the complete live representation.
The history can include a step index. It is updated from the old history
and the next native state. All local hypotheses apply only along the path. -/

namespace BF16History

variable {S U A Z View : Type}

/-- The ordered list of states after each group, excluding the initial state. -/
def post (step : S → U → S) : S → List U → List S
  | _, [] => []
  | s, u :: us => step s u :: post step (step s u) us

/-- Encode each state with the history after incorporating that state. -/
def recode (E : S → A → Z) (F : A → S → A) : A → List S → List Z
  | _, [] => []
  | a, t :: ts => E t (F a t) :: recode E F (F a t) ts

/-- H is native, K is the live update. The representation can feed back
into K. Neither K nor F is required to be linear or invertible. -/
def Path (H : S → U → S) (K : Z → U → Z) (E : S → A → Z)
    (F : A → S → A) (d : Z → S) : S → A → List U → Prop
  | s, a, [] => d (E s a) = s
  | s, a, u :: us =>
      d (E s a) = s ∧
      K (E s a) u = E (H s u) (F a (H s u)) ∧
      Path H K E F d (H s u) (F a (H s u)) us

variable {H : S → U → S} {K : Z → U → Z}
variable {E : S → A → Z} {F : A → S → A} {d : Z → S}
variable {s : S} {a : A} {us : List U}

/-- The final live value is the encoding of the native result and the
auxiliary fold over the native post-step states. Decoding gives the exact
native result even for an empty input sequence. -/
theorem run (valid : Path H K E F d s a us) :
    us.foldl K (E s a) = E (us.foldl H s) ((post H s us).foldl F a) ∧
    d (us.foldl K (E s a)) = us.foldl H s := by
  induction us generalizing s a with
  | nil => exact ⟨rfl, valid⟩
  | cons u rest ih =>
    obtain ⟨_, step, next⟩ := valid
    simp only [List.foldl_cons, post, step]
    exact ih next

/-- Every live post-step state has the prescribed representation. -/
theorem trace (valid : Path H K E F d s a us) :
    post K (E s a) us = recode E F a (post H s us) := by
  induction us generalizing s a with
  | nil => rfl
  | cons u rest ih =>
    obtain ⟨_, step, next⟩ := valid
    rw [post, step, ih next, post, recode]

/-- The whole decoded state sequence agrees, including the initial state. -/
theorem decoded_trace (valid : Path H K E F d s a us) :
    (E s a :: post K (E s a) us).map d = s :: post H s us := by
  induction us generalizing s a with
  | nil => exact congrArg (fun v => [v]) valid
  | cons u rest ih =>
    obtain ⟨init, step, next⟩ := valid
    rw [List.map_cons, init, post, step, ih next, post]

/-- No equality of the two input lists is required. The common initial
state, auxiliary seed, recurrence, and native trace fix the exposed trace. -/
theorem trace_eq {vs : List U} (left : Path H K E F d s a us)
    (right : Path H K E F d s a vs) (same : post H s us = post H s vs) :
    post K (E s a) us = post K (E s a) vs := by
  rw [trace left, trace right, same]

/-- This observation uses only the live trace and fixed public data. -/
theorem evidence_eq {vs : List U} (observe : List Z → View)
    (left : Path H K E F d s a us) (right : Path H K E F d s a vs)
    (same : post H s us = post H s vs) :
    observe (E s a :: post K (E s a) us) = observe (E s a :: post K (E s a) vs) := by
  rw [trace_eq left right same]

end BF16History
