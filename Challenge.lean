import Std

-- Frozen independently of the solution module.
namespace VerifyZimtohrli

section Scores
universe u v w
variable {X : Type u} {D : Type v} {S : Type w}

theorem mutual_zero_substitution [OfNat D 0] [Add D] [LE D] (d : X → X → D)
    (left : ∀ t : D, 0 + t = t) (right : ∀ t : D, t + 0 = t)
    (anti : ∀ x y : D, x ≤ y → y ≤ x → x = y)
    (tri : ∀ x y z, d x z ≤ d x y + d y z)
    (a b c : X) (ab : d a b = 0) (ba : d b a = 0) :
    d a c = d b c ∧ d c a = d c b := by
  constructor
  · apply anti
    · simpa only [ab, left] using tri a b c
    · simpa only [ba, left] using tri b a c
  · apply anti
    · simpa only [ba, right] using tri c b a
    · simpa only [ab, right] using tri c a b

theorem ranking_cycle_obstruction (d : X → X → D) (pref : D → D → Prop) (a b c : X)
    (ha : pref (d a b) (d a c)) (hb : pref (d b c) (d b a)) (hc : pref (d c a) (d c b))
    (s : X → X → S) (sym : ∀ x y, s x y = s y x) (lt : S → S → Prop)
    (irr : ∀ x, ¬ lt x x) (tr : ∀ x y z, lt x y → lt y z → lt x z) :
    ¬ (∀ x y z, pref (d x y) (d x z) → lt (s x y) (s x z)) := by
  intro keep
  have p := keep a b c ha
  have q := keep b c a hb
  have r := keep c a b hc
  rw [sym b a] at q
  rw [sym c a, sym c b] at r
  exact irr _ (tr _ _ _ (tr _ _ _ p r) q)

end Scores

-- The diagonal wins even when one or both other moves have exactly its cost.
inductive Move where
  | diagonal
  | reference
  | estimate
  deriving DecidableEq, Repr

def choose (diagonal reference estimate : Nat) : Move :=
  if reference < diagonal then
    if estimate < reference then .estimate else .reference
  else
    if estimate < diagonal then .estimate else .diagonal

theorem diagonal_priority (d r e : Nat) (hr : d ≤ r) (he : d ≤ e) :
    choose d r e = .diagonal := by
  unfold choose
  rw [if_neg (Nat.not_lt.mpr hr), if_neg (Nat.not_lt.mpr he)]

end VerifyZimtohrli
