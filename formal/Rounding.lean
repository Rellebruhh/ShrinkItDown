import Init

/-!
Uniform scalar quantization in exact fixed-point units.

Represent x and step in the same units, e.g. 1/1000. Lean's integer division
by a positive denominator rounds down. Adding half a step before division
therefore resolves ties toward the larger code, including for negative x.
-/
namespace ShrinkItDown

def nearest (x step : Int) : Int :=
  (2 * x + step) / (2 * step)

def code (x step lo hi : Int) : Int :=
  max lo (min hi (nearest x step))

/-- The signed error belongs to [-step/2, step/2). -/
theorem error_interval (x step : Int) (hs : 0 < step) :
    -step ≤ 2 * (x - step * nearest x step) ∧
    2 * (x - step * nearest x step) < step := by
  have hpos : 0 < 2 * step := by omega
  have hmin := Int.emod_nonneg (2 * x + step) (by omega : 2 * step ≠ 0)
  have hmax := Int.emod_lt_of_pos (2 * x + step) hpos
  have hid := Int.ediv_add_emod (2 * x + step) (2 * step)
  rw [Int.mul_assoc] at hid
  unfold nearest
  omega

/-- If x lies between the reconstruction endpoints, rounding cannot clip. -/
theorem in_range (x step lo hi : Int) (hs : 0 < step)
    (hxlo : step * lo ≤ x) (hxhi : x ≤ step * hi) :
    lo ≤ nearest x step ∧ nearest x step ≤ hi := by
  have he := error_interval x step hs
  constructor
  · apply Classical.byContradiction
    intro h
    have hle : nearest x step + 1 ≤ lo := by omega
    have hb := Int.mul_le_mul_of_nonneg_left hle (by omega : 0 ≤ step)
    rw [Int.mul_add, Int.mul_one] at hb
    omega
  · apply Classical.byContradiction
    intro h
    have hle : hi + 1 ≤ nearest x step := by omega
    have hb := Int.mul_le_mul_of_nonneg_left hle (by omega : 0 ≤ step)
    rw [Int.mul_add, Int.mul_one] at hb
    omega

/-- The unclipped absolute error is at most half a step, even for odd steps. -/
theorem half_step (x step lo hi : Int) (hs : 0 < step)
    (hlo : lo ≤ nearest x step) (hhi : nearest x step ≤ hi) :
    2 * (x - step * code x step lo hi).natAbs ≤ step.toNat := by
  unfold code
  rw [Int.min_eq_right hhi, Int.max_eq_right hlo]
  have he := error_interval x step hs
  omega

theorem half_step_in_range (x step lo hi : Int) (hs : 0 < step)
    (hxlo : step * lo ≤ x) (hxhi : x ≤ step * hi) :
    2 * (x - step * code x step lo hi).natAbs ≤ step.toNat := by
  obtain ⟨hlo, hhi⟩ := in_range x step lo hi hs hxlo hxhi
  exact half_step x step lo hi hs hlo hhi

-- Halfway values and a counterexample to dropping the no-clipping condition.
example : nearest (-3) 2 = -1 := by decide
example : nearest 3 2 = 2 := by decide
example : 2 * (19 - 2 * code 19 2 (-8) 7).natAbs > (2 : Int).toNat := by decide

end ShrinkItDown

#print axioms ShrinkItDown.half_step_in_range
