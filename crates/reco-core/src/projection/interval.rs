//! Conservative scalar bounds for source-map rectangle checks.

use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub fn new(lo: f64, hi: f64) -> Self {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Self {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
        }
        Self {
            lo: lo.next_down(),
            hi: hi.next_up(),
        }
    }

    pub fn point(x: f64) -> Self {
        Self::new(x, x)
    }

    pub fn square(self) -> Self {
        let lo = if self.lo <= 0.0 && self.hi >= 0.0 {
            0.0
        } else {
            self.lo.abs().min(self.hi.abs()).powi(2)
        };
        Self::new(lo, self.lo.abs().max(self.hi.abs()).powi(2))
    }

    pub fn sqrt(self) -> Self {
        Self::new(self.lo.max(0.0).sqrt(), self.hi.sqrt())
    }

    pub fn inside(self, lo: f64, hi: f64) -> bool {
        self.lo >= lo && self.hi <= hi
    }

    pub fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    pub fn scale(self, c: f64) -> Self {
        if !c.is_finite() {
            return Self {
                lo: f64::NEG_INFINITY,
                hi: f64::INFINITY,
            };
        }
        let (a, b) = (self.lo * c, self.hi * c);
        if c >= 0.0 {
            Self::new(a, b)
        } else {
            Self::new(b, a)
        }
    }

    pub fn shift(self, c: f64) -> Self {
        Self::new(self.lo + c, self.hi + c)
    }

    /// Monotone increasing arctangent over a finite interval.
    pub fn atan(self) -> Self {
        if !self.finite() {
            return Self::new(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
        }
        Self::new(self.lo.atan(), self.hi.atan())
    }

    /// Monotone increasing arcsine clamped to `[-1, 1]`, with output clamped to `[-π/2, π/2]`
    /// so pole certification (`lat.inside(-FRAC_PI_2, FRAC_PI_2)`) succeeds at the exact poles.
    pub fn asin(self) -> Self {
        let half_pi = std::f64::consts::FRAC_PI_2;
        let raw = Self::new(
            self.lo.clamp(-1.0, 1.0).asin(),
            self.hi.clamp(-1.0, 1.0).asin(),
        );
        Self {
            lo: raw.lo.max(-half_pi),
            hi: raw.hi.min(half_pi),
        }
    }

    /// Conservative `atan2(y, x)` covering all four quadrants away from `(0, 0)`.
    /// Returns `None` if the box contains the origin or straddles the `-X` branch cut.
    pub fn atan2(y: Self, x: Self) -> Option<Self> {
        if !x.finite() || !y.finite() {
            return None;
        }
        if x.lo > 0.0 {
            return Some((y / x).atan());
        }
        // Reject boxes crossing the negative X axis branch cut (x <= 0 and y spans 0).
        if x.lo <= 0.0 && y.lo <= 0.0 && y.hi >= 0.0 {
            return None;
        }
        let corners = [
            y.lo.atan2(x.lo),
            y.lo.atan2(x.hi),
            y.hi.atan2(x.lo),
            y.hi.atan2(x.hi),
        ];
        let lo = corners.into_iter().fold(f64::INFINITY, f64::min);
        let hi = corners.into_iter().fold(f64::NEG_INFINITY, f64::max);
        Some(Self::new(lo, hi))
    }
}

impl Add for Interval {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.lo + rhs.lo, self.hi + rhs.hi)
    }
}
impl Sub for Interval {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.lo - rhs.hi, self.hi - rhs.lo)
    }
}
impl Mul for Interval {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let products = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        if products.iter().any(|x| !x.is_finite()) {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        Self::new(
            products.into_iter().fold(f64::INFINITY, f64::min),
            products.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }
}
impl Div for Interval {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if rhs.lo <= 0.0 && rhs.hi >= 0.0 {
            return Self::new(f64::NEG_INFINITY, f64::INFINITY);
        }
        self * Self::new(1.0 / rhs.hi, 1.0 / rhs.lo)
    }
}

#[cfg(test)]
pub(crate) fn ndc_rect(
    min: [u32; 2],
    max: [u32; 2],
    width: f64,
    height: f64,
) -> (Interval, Interval) {
    (
        Interval::new(
            (min[0] as f64 + 0.5) / width * 2.0 - 1.0,
            (max[0] as f64 + 0.5) / width * 2.0 - 1.0,
        ),
        Interval::new(
            1.0 - (max[1] as f64 + 0.5) / height * 2.0,
            1.0 - (min[1] as f64 + 0.5) / height * 2.0,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_encloses_interior_scalar_evaluations() {
        let mut seed = 17_u64;
        let mut random = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 32) as u32) as f64 / u32::MAX as f64
        };
        for _ in 0..10000 {
            let a = random() * 20.0 - 10.0;
            let b = a + random() * 10.0;
            let c = random() * 20.0 - 10.0;
            let d = c + random() * 10.0;
            let (x, y) = (Interval::new(a, b), Interval::new(c, d));
            let contains = |i: Interval, value: f64| {
                assert!(i.lo <= value && value <= i.hi, "{i:?} excludes {value}")
            };
            for t in [0.0, random(), 1.0] {
                for s in [0.0, random(), 1.0] {
                    let (p, q) = (a + (b - a) * t, c + (d - c) * s);
                    contains(x + y, p + q);
                    contains(x - y, p - q);
                    contains(x * y, p * q);
                    contains(x.scale(q), p * q);
                    contains(x.shift(q), p + q);
                    if q != 0.0 {
                        contains(x / y, p / q);
                    }
                    contains(x.square(), p * p);
                    contains(x.square().sqrt(), p.abs());
                }
            }
        }
    }

    #[test]
    fn invalid_overflow_and_zero_divisors_widen_instead_of_accepting() {
        for i in [
            Interval::new(2.0, 1.0),
            Interval::point(f64::NAN),
            Interval::point(f64::MAX) * Interval::point(2.0),
            Interval::point(f64::MAX).scale(2.0),
            Interval::point(1.0).scale(f64::NAN),
            Interval::point(f64::MAX).shift(f64::MAX),
            Interval::point(1.0) / Interval::new(-1.0, 1.0),
            Interval::point(-1.0).sqrt(),
        ] {
            assert!(!i.finite());
            assert!(!i.inside(0.0, 1.0));
        }
    }
}
