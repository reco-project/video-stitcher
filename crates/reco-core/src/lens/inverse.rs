//! Central KB4 inversion with bounded root isolation and safeguarded Newton iteration.
#[derive(Default)]
struct Roots {
    values: [f64; 4],
    len: usize,
}

impl Roots {
    fn push(&mut self, value: f64) -> Option<()> {
        if self.len == 0 || (self.values[self.len - 1] - value).abs() > 1e-10 {
            *self.values.get_mut(self.len)? = value;
            self.len += 1;
        }
        Some(())
    }
}

fn polynomial_roots(coefficients: &[f64], lower: f64, upper: f64) -> Option<Roots> {
    let mut degree = coefficients.len() - 1;
    while degree > 0 && coefficients[degree] == 0.0 {
        degree -= 1;
    }
    let mut roots = Roots::default();
    if degree == 0 {
        return Some(roots);
    }
    if degree == 1 {
        let root = -coefficients[0] / coefficients[1];
        if root >= lower && root <= upper {
            roots.push(root)?;
        }
        return Some(roots);
    }
    let value = |x: f64| {
        coefficients[..=degree]
            .iter()
            .rev()
            .fold(0.0, |sum, c| sum * x + c)
    };
    let near_zero = |x: f64, y: f64| {
        let magnitude = coefficients[..=degree]
            .iter()
            .rev()
            .fold(0.0, |sum, c| sum * x.abs() + c.abs());
        // Cover Horner rounding for degree at most four without merging nearby distinct roots.
        y.abs() <= 16.0 * f64::EPSILON * magnitude
    };
    let mut derivative = [0.0; 4];
    for i in 1..=degree {
        derivative[i - 1] = coefficients[i] * i as f64;
    }
    let stationary = polynomial_roots(&derivative[..degree], lower, upper)?;
    let mut lo = lower;
    for hi in stationary.values[..stationary.len]
        .iter()
        .copied()
        .chain(std::iter::once(upper))
    {
        let (left, right) = (value(lo), value(hi));
        let left_zero = near_zero(lo, left);
        let right_zero = near_zero(hi, right);
        if left_zero {
            roots.push(lo)?;
        }
        if !left_zero && !right_zero && left.is_sign_positive() != right.is_sign_positive() {
            let (mut a, mut b) = (lo, hi);
            for _ in 0..48 {
                let mid = (a + b) * 0.5;
                if value(mid).is_sign_positive() == left.is_sign_positive() {
                    a = mid;
                } else {
                    b = mid;
                }
            }
            roots.push((a + b) * 0.5)?;
        }
        lo = hi;
    }
    if near_zero(upper, value(upper)) {
        roots.push(upper)?;
    }
    Some(roots)
}

/// First off-axis angle `θ ∈ [0, max_limit]` where `dθ_d/dθ <= min_deriv`,
/// found algebraically by isolating roots of the quartic radial derivative in `θ²`.
///
/// Returns `None` if coefficients are non-finite or `min_deriv >= 1.0`.
pub(crate) fn first_derivative_cutoff(
    distortion: &[f64; 4],
    correction: f64,
    min_deriv: f64,
    max_limit: f64,
) -> Option<f64> {
    let coefficients = distortion.map(|k| k * correction);
    if !correction.is_finite()
        || !min_deriv.is_finite()
        || !max_limit.is_finite()
        || max_limit <= 0.0
        || min_deriv >= 1.0
        || coefficients.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    if coefficients.iter().all(|&k| k == 0.0) {
        return Some(max_limit);
    }
    let c0 = 1.0 - min_deriv;
    let scale = coefficients
        .iter()
        .map(|v| v.abs())
        .fold(c0.abs().max(1.0), f64::max);
    let roots = polynomial_roots(
        &[
            c0 / scale,
            3.0 * (coefficients[0] / scale),
            5.0 * (coefficients[1] / scale),
            7.0 * (coefficients[2] / scale),
            9.0 * (coefficients[3] / scale),
        ],
        0.0,
        max_limit * max_limit,
    )?;
    Some(if roots.len == 0 {
        max_limit
    } else {
        roots.values[0].sqrt().min(max_limit)
    })
}

/// Solve only the increasing branch connected to the optical axis, before its first stationary point.
#[cfg(test)]
pub(crate) fn theta(radius: f64, distortion: &[f64; 4], correction: f64) -> Option<f64> {
    if radius == 0.0 && distortion.iter().all(|k| (k * correction).is_finite()) {
        return Some(0.0);
    }
    Inverse::new(distortion, correction)?.theta(radius)
}

/// A prepared central branch, reused across source correspondence queries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Inverse {
    coefficients: [f64; 4],
    upper: f64,
    max_radius: f64,
}

impl Inverse {
    #[cfg(test)]
    pub(crate) fn new(distortion: &[f64; 4], correction: f64) -> Option<Self> {
        Self::with_bounds(
            distortion,
            correction,
            0.0,
            std::f64::consts::FRAC_PI_2 - f64::EPSILON,
        )
    }

    /// Build a central-branch KB4 inverse bounded to `[0, upper]` where `dθ_d/dθ > min_deriv`
    /// and `upper <= max_limit`.
    pub(crate) fn with_bounds(
        distortion: &[f64; 4],
        correction: f64,
        min_deriv: f64,
        max_limit: f64,
    ) -> Option<Self> {
        if !min_deriv.is_finite() || min_deriv < 0.0 {
            return None;
        }
        let coefficients = distortion.map(|k| k * correction);
        let upper = first_derivative_cutoff(distortion, correction, min_deriv, max_limit)?;
        let max_radius = super::kb4::theta_d(upper, &coefficients);
        if !max_radius.is_finite() || max_radius <= 0.0 {
            return None;
        }
        Some(Self {
            coefficients,
            upper,
            max_radius,
        })
    }

    pub(crate) fn upper(&self) -> f64 {
        self.upper
    }

    pub(crate) fn theta(&self, radius: f64) -> Option<f64> {
        if !radius.is_finite() || radius < 0.0 || radius > self.max_radius {
            return None;
        }
        if radius == 0.0 || self.coefficients.iter().all(|&k| k == 0.0) {
            return Some(radius);
        }
        let coefficients = self.coefficients;
        let mut upper = self.upper;
        let mut lower = 0.0;
        let mut theta = radius.min(upper * 0.5);
        let res_tol = 1e-13 * radius;
        let bracket_tol = 1e-13 * self.upper;
        let mut prev_abs_err = f64::INFINITY;
        for _ in 0..64 {
            let residual = super::kb4::theta_d(theta, &coefficients) - radius;
            let abs_err = residual.abs();
            if abs_err <= res_tol || (upper - lower) <= bracket_tol {
                return Some(theta);
            }
            if residual < 0.0 {
                lower = theta;
            } else {
                upper = theta;
            }
            let mid = (lower + upper) * 0.5;
            let derivative = super::kb4::theta_d_prime(theta, &coefficients);
            let next = if derivative.is_finite() && derivative > 0.0 && abs_err < 0.5 * prev_abs_err
            {
                theta - residual / derivative
            } else {
                mid
            };
            theta = if next > lower && next < upper {
                next
            } else {
                mid
            };
            prev_abs_err = abs_err;
        }
        Some((lower + upper) * 0.5)
    }
}

pub(super) fn sensor_margin(lens: &crate::calibration::Lens) -> Option<f64> {
    let d = lens.distortion.map(|k| k * f64::from(lens.correction));
    if d.iter().any(|v| !v.is_finite())
        || [lens.fx, lens.fy, lens.cx, lens.cy]
            .iter()
            .any(|v| !v.is_finite())
        || lens.fx <= 0.0
        || lens.fy <= 0.0
        || lens.width == 0
        || lens.height == 0
        || !(0.0..=1.0).contains(&lens.correction)
    {
        return None;
    }
    let end = crate::projection::camera_rig::RIG_MAX_THETA_LIMIT;
    let limit = first_derivative_cutoff(&lens.distortion, f64::from(lens.correction), 0.01, end)?;
    let capacity = super::kb4::theta_d(limit, &d);
    let corner = (lens.cx.max(f64::from(lens.width) - lens.cx) / lens.fx)
        .hypot(lens.cy.max(f64::from(lens.height) - lens.cy) / lens.fy);
    Some(capacity - corner - 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_solver_domains_roots_and_central_branch_round_trip() {
        // Sensor domain margin rejects non-finite or zero-width intrinsics.
        let valid =
            crate::calibration::Lens::fisheye(640, 480, 400.0, 400.0, 320.0, 240.0, [0.0; 4]);
        assert!(super::super::sensor_domain_margin(&valid) > 0.0);
        for i in 0..4 {
            let mut l = valid.clone();
            *[&mut l.fx, &mut l.fy, &mut l.cx, &mut l.cy][i] = f64::NAN;
            assert_eq!(super::super::sensor_domain_margin(&l), f64::NEG_INFINITY);
        }
        let mut zero_w = valid;
        zero_w.width = 0;
        assert_eq!(
            super::super::sensor_domain_margin(&zero_w),
            f64::NEG_INFINITY
        );

        // Central root recovery, non-finite rejection, optical axis preservation, root capacity.
        for (d, r, exp) in [
            ([0.75, 0.0, -0.125, 0.0], 1.625, 1.0),
            ([0.5, 0.0, -0.08, 0.0], 1.42, 1.0),
        ] {
            assert!((theta(r, &d, 1.0).unwrap() - exp).abs() < 1e-9);
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY, std::f64::consts::FRAC_PI_2] {
            assert!(theta(bad, &[0.0; 4], 1.0).is_none());
        }
        assert!(
            theta(0.5, &[f64::NAN, 0.0, 0.0, 0.0], 1.0).is_none()
                && theta(0.5, &[0.1; 4], f64::INFINITY).is_none()
        );
        assert_eq!(theta(0.0, &[1e300; 4], 1.0), Some(0.0));
        assert!(Inverse::with_bounds(&[0.0; 4], 1.0, -0.01, 1.0).is_none());
        let mut roots = Roots::default();
        for i in 0..4 {
            roots.push(i as f64).unwrap();
        }
        assert!(roots.push(4.0).is_none() && roots.len == 4);

        // Wide-angle & tiny-upper convergence.
        let inv = Inverse::with_bounds(
            &[0.0342, 0.0677, -0.0741, 0.0299],
            1.0,
            0.01,
            std::f64::consts::PI - 0.02,
        )
        .unwrap();
        for i in 1..=200 {
            let r = inv.max_radius * (i as f64 / 200.0);
            let th = inv.theta(r).unwrap();
            assert!(
                (super::super::kb4::theta_d(th, &inv.coefficients) - r).abs() <= 1e-10 * r.max(1.0)
            );
        }
        let tiny = Inverse::with_bounds(&[-1e30, 0.0, 0.0, 0.0], 1.0, 0.01, 1.0).unwrap();
        assert!(((tiny.theta(tiny.max_radius).unwrap() - tiny.upper) / tiny.upper).abs() < 1e-10);

        // Close/repeated/endpoint stationary points + randomized central branch round-trip.
        for expected in [
            vec![0.49, 0.5],
            vec![0.5, 0.5],
            vec![0.1, 0.1001, 0.9, 1.9],
            vec![0.01, 0.1, 1.0, 2.46],
            vec![],
        ] {
            let mut poly = vec![1.0];
            for r in &expected {
                let mut prod = vec![0.0; poly.len() + 1];
                for (i, c) in poly.iter().enumerate() {
                    prod[i] += c;
                    prod[i + 1] -= c / r;
                }
                poly = prod;
            }
            let act = polynomial_roots(&poly, 0.0, 2.46).unwrap();
            let mut uniq = expected;
            uniq.dedup();
            assert_eq!(act.len, uniq.len());
            assert!(
                act.values
                    .iter()
                    .zip(uniq)
                    .all(|(&a, b)| (a - b).abs() < 2e-7)
            );
        }
        let mut rng = 271828_u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 11) as f64) / ((1_u64 << 53) as f64)
        };
        for _ in 0..300 {
            let d = std::array::from_fn(|_| next() * 4.0 - 2.0);
            let corr = next();
            let c = d.map(|k| k * corr);
            let st = polynomial_roots(
                &[1.0, 3.0 * c[0], 5.0 * c[1], 7.0 * c[2], 9.0 * c[3]],
                0.0,
                std::f64::consts::FRAC_PI_2.powi(2),
            )
            .unwrap();
            let upper = if st.len == 0 {
                std::f64::consts::FRAC_PI_2
            } else {
                st.values[0].sqrt()
            };
            for i in 0..25 {
                let exp = upper * (i as f64 / 26.0);
                assert!(
                    (theta(crate::lens::kb4::theta_d(exp, &c), &d, corr).unwrap() - exp).abs()
                        < 1e-6
                );
            }
        }
    }
}
