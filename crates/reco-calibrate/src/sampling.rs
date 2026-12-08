//! Select synchronized frames for fitting and verifying calibration.

/// Compute frame indices to sample from a video.
///
/// If `skip_start_secs` or `skip_end_secs` are set (> 0), those durations
/// are skipped. Otherwise falls back to skipping the first/last 5%.
/// Divides the usable range into `num_samples` equal segments and picks
/// the midpoint of each.
///
/// Returns frame indices sorted in ascending order.
pub(crate) fn select_frame_indices(
    total_frames: u64,
    fps: f64,
    num_samples: usize,
    skip_start_secs: f64,
    skip_end_secs: f64,
) -> Vec<u64> {
    if total_frames == 0 || num_samples == 0 || fps <= 0.0 {
        return Vec::new();
    }

    let start = if skip_start_secs > 0.0 {
        ((skip_start_secs * fps) as u64).min(total_frames)
    } else {
        (total_frames as f64 * 0.05) as u64
    };

    let end = if skip_end_secs > 0.0 {
        total_frames.saturating_sub((skip_end_secs * fps) as u64)
    } else {
        (total_frames as f64 * 0.95) as u64
    };

    let usable = end.saturating_sub(start);

    if usable == 0 {
        return if total_frames == 1 && skip_start_secs == 0.0 && skip_end_secs == 0.0 {
            vec![0]
        } else {
            Vec::new()
        };
    }

    let n = num_samples.min(usable as usize);
    let segment_size = usable as f64 / n as f64;

    (0..n)
        .map(|i| {
            let mid = start as f64 + (i as f64 + 0.5) * segment_size;
            (mid as u64).min(end - 1)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_frame_indices_bounds_skips_and_edge_cases() {
        for (total, fps, samples, skip_start, skip_end, min_idx, max_idx, expected_len) in [
            (1000, 30.0, 5, 0.0, 0.0, 50, 950, Some(5)),
            (1000, 30.0, 5, 10.0, 5.0, 300, 850, Some(5)),
            (10, 30.0, 5, 0.0, 0.0, 0, 10, None),
            (1, 30.0, 5, 0.0, 0.0, 0, 1, Some(1)),
        ] {
            let indices = select_frame_indices(total, fps, samples, skip_start, skip_end);
            assert!(!indices.is_empty());
            if let Some(len) = expected_len {
                assert_eq!(indices.len(), len);
            } else {
                assert!(indices.len() <= samples);
            }
            assert!(indices.iter().all(|&i| i >= min_idx && i < max_idx));
            assert!(indices.windows(2).all(|w| w[0] < w[1]));
        }

        for (total, fps, samples) in [(0, 30.0, 5), (100, 30.0, 0), (100, 0.0, 5)] {
            assert!(select_frame_indices(total, fps, samples, 0.0, 0.0).is_empty());
        }
    }
}
