import Std

/-! Query cost of a history summary on a fixed trace. Each tape fixes all coins.
The algorithm can be adaptive. We assume only the locality implication of
coordinate access. Reads on the original trace are counted once per coordinate,
even when queried repeatedly. For a list of distinct coordinates this gives a
lower bound on total queries. Both lists count with multiplicity.

These are conditional bounds on access to an existing trace. They do not imply
a cost to generate it or to evaluate a summary from different inputs. -/

namespace BF16HistoryAccess

variable {R I Answer : Type}

/-- For each i, the caller supplies an admitted neighbor differing only at i.
The same tape is used on both executions. Error budgets apply separately to
the original and to each neighbor. The agreement budget concerns target
summaries, independently of the algorithm's outputs. -/
structure Conditions [DecidableEq Answer] (seeds : List R) (read : R → I → Bool)
    (wanted : R → Answer) (alternate : I → R → Answer)
    (output : R → Answer) (changed : I → R → Answer) (c e : Nat) : Prop where
  locality : ∀ i r, r ∈ seeds → read r i = false → output r = changed i r
  original : seeds.countP (fun r => decide (output r ≠ wanted r)) ≤ e
  neighbor : ∀ i, seeds.countP (fun r => decide (changed i r ≠ alternate i r)) ≤ e
  agree : ∀ i, seeds.countP (fun r => decide (wanted r = alternate i r)) ≤ c

private theorem cover (seeds : List R) (p q t : R → Bool)
    (h : ∀ r ∈ seeds, p r = true ∨ q r = true ∨ t r = true) :
    seeds.length ≤ seeds.countP p + seeds.countP q + seeds.countP t := by
  induction seeds with
  | nil => simp
  | cons r rs ih =>
    have tail := ih fun s hs => h s (List.mem_cons_of_mem _ hs)
    simp only [List.length_cons, List.countP_cons]
    rcases h r (by simp) with hp | hq | ht
    · rw [ite_eq_left hp]; omega
    · rw [ite_eq_left hq]; omega
    · rw [ite_eq_left ht]; omega

private theorem union (seeds : List R) (p q : R → Bool) :
    seeds.countP (fun r => p r || q r) ≤ seeds.countP p + seeds.countP q := by
  induction seeds with
  | nil => simp
  | cons r rs ih =>
    simp only [List.countP_cons]
    cases hp : p r <;> cases hq : q r <;> simp <;> omega

private theorem read_cons (seeds : List R) (read : R → I → Bool) (i : I) (is : List I) :
    (seeds.map fun r => (i :: is).countP (read r)).sum =
      (seeds.map fun r => is.countP (read r)).sum + seeds.countP (fun r => read r i) := by
  induction seeds with
  | nil => simp
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons, List.countP_cons] at ih ⊢
    omega

private theorem aggregate (seeds : List R) (read : R → I → Bool) (coords : List I) (b : Nat)
    (bound : ∀ i, seeds.length ≤ seeds.countP (fun r => read r i) + b) :
    coords.length * seeds.length ≤
      (seeds.map fun r => coords.countP (read r)).sum + coords.length * b := by
  induction coords with
  | nil => simp
  | cons i is ih =>
    have head := bound i
    rw [read_cons, List.length_cons, Nat.succ_mul, Nat.succ_mul]
    omega

/-- A tape missing at least d reads contributes d to the tail count after scaling.
Exceptional tapes can each contribute at most d regardless of their reads. -/
private theorem tail_charge (seeds : List R) (read : R → I → Bool) (coords : List I)
    (bad : R → Bool) (d : Nat) :
    d * seeds.countP (fun r => decide (coords.countP (read r) + d ≤ coords.length)) +
      (seeds.map fun r => coords.countP (fun i => read r i || bad r)).sum ≤
    coords.length * seeds.length + d * seeds.countP bad := by
  induction seeds with
  | nil => simp
  | cons r rs ih =>
    simp only [List.countP_cons, List.map_cons, List.sum_cons, List.length_cons,
      Nat.mul_add, Nat.mul_succ, decide_eq_true_eq]
    cases err : bad r with
    | true =>
      have bound : coords.countP (fun i => read r i || true) ≤ coords.length :=
        List.countP_le_length
      simp only [ite_true, Nat.mul_one]
      split <;> simp only [Nat.mul_one, Nat.mul_zero] <;> omega
    | false =>
      have bound : coords.countP (read r) ≤ coords.length := List.countP_le_length
      rw [show (fun i => read r i || false) = read r by funext i; simp]
      simp only [Bool.false_eq_true, ite_false, Nat.mul_zero]
      split <;> simp only [Nat.mul_one, Nat.mul_zero] <;> omega

variable [DecidableEq Answer] {seeds : List R} {read : R → I → Bool}
  {wanted output : R → Answer} {alternate changed : I → R → Answer} {c e : Nat}
  (h : Conditions seeds read wanted alternate output changed c e)

include h

/-- An unread coordinate on a correct original tape forces target agreement
or an error on the neighbor. Keep the original error separate for the tail bound. -/
private theorem guarded (i : I) :
    seeds.length ≤ seeds.countP (fun r => read r i || decide (output r ≠ wanted r)) +
      (c + e) := by
  have all := cover seeds (fun r => read r i || decide (output r ≠ wanted r))
    (fun r => decide (wanted r = alternate i r))
    (fun r => decide (changed i r ≠ alternate i r)) (by
      intro r hr
      simp only [Bool.or_eq_true, decide_eq_true_eq]
      by_cases qr : read r i = true
      · exact .inl (.inl qr)
      by_cases ok : output r = wanted r
      · right
        rw [← h.locality i r hr (Bool.eq_false_iff.mpr qr), ok]
        exact Decidable.em _
      · exact .inl (.inr ok))
  have agree := h.agree i
  have neighbor := h.neighbor i
  omega

/-- Number of tapes that read a particular coordinate on the original trace. -/
theorem each_coordinate (i : I) :
    seeds.length - c - 2 * e ≤ seeds.countP (fun r => read r i) := by
  have base := h.original
  have together := guarded h i
  have upper := union seeds (fun r => read r i) (fun r => decide (output r ≠ wanted r))
  omega

/-- Sum of coordinate reads over all tapes on the original trace. -/
theorem total_reads (coords : List I) :
    coords.length * (seeds.length - c - 2 * e) ≤
      (seeds.map fun r => coords.countP (read r)).sum := by
  have all := aggregate seeds read coords (c + 2 * e) fun i => by
    have point := each_coordinate h i
    omega
  rw [Nat.sub_sub, Nat.mul_sub]
  omega

/-- For d positive, count tapes missing at least d listed coordinates.
The original error budget is paid once across all coordinates. -/
theorem read_tail (coords : List I) (d : Nat) :
    d * seeds.countP (fun r => decide (coords.countP (read r) + d ≤ coords.length)) ≤
      d * e + coords.length * (c + e) := by
  let bad (r : R) := decide (output r ≠ wanted r)
  have lower := aggregate seeds (fun r i => read r i || bad r) coords (c + e) (guarded h)
  have upper := tail_charge seeds read coords bad d
  have errors : d * seeds.countP bad ≤ d * e := Nat.mul_le_mul_left _ h.original
  omega

end BF16HistoryAccess
