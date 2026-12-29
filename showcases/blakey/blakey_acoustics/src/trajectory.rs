//! Match the 24 Hz camera poses to the 48 kHz sample clock.

use super::{CamFrame, DURATION_S, SAMPLE_RATE_U32, bl_to_ac};

const FPS: usize = 24;
const FRAME_COUNT: usize = (DURATION_S as usize) * FPS;
const SAMPLES_PER_FRAME: usize = SAMPLE_RATE_U32 as usize / FPS;

/// Each row contains position, forward, right and five source positions.
pub fn parse(csv: &str) -> Result<Vec<CamFrame>, String> {
    let mut frames = Vec::with_capacity(FRAME_COUNT);
    for (i, line) in csv.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut values = [0.0f32; 24];
        let mut fields = line.split(',');
        let bad_row = || format!("Expected 24 finite trajectory values on line {}", i + 1);
        for v in &mut values {
            *v = fields
                .next()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|f| f.is_finite())
                .ok_or_else(bad_row)?;
        }
        if fields.next().is_some() {
            return Err(bad_row());
        }
        let vector = |k: usize| bl_to_ac(values[k], values[k + 1], values[k + 2]);
        let fwd = vector(3);
        let right = vector(6);
        if (fwd.length_sq() - 1.0).abs() > 0.001
            || (right.length_sq() - 1.0).abs() > 0.001
            || fwd.dot(right).abs() > 0.001
        {
            return Err(format!("Invalid camera basis on line {}", i + 1));
        }
        frames.push(CamFrame {
            pos: vector(0),
            fwd: fwd.normalize_or_zero(),
            right: right.normalize_or_zero(),
            sources: std::array::from_fn(|j| vector(9 + j * 3)),
        });
    }
    if frames.len() != FRAME_COUNT {
        return Err(format!(
            "Expected {FRAME_COUNT} poses, got {}",
            frames.len()
        ));
    }
    Ok(frames)
}

/// Frame 288 starts at 287/24 seconds and holds until the end of the film.
pub fn sample_window(sample: usize) -> (usize, usize, f32) {
    let a = (sample / SAMPLES_PER_FRAME).min(FRAME_COUNT - 1);
    let b = (a + 1).min(FRAME_COUNT - 1);
    let t = (sample % SAMPLES_PER_FRAME) as f32 / SAMPLES_PER_FRAME as f32;
    (a, b, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn require_every_column_and_pose() {
        const ROW: &str = "0,-3,1,0,1,0,1,0,0,0,0,1,0,0,2,0,0,3,0,0,4,0,0,5\n";
        let csv = ROW.repeat(288);
        assert_eq!(parse(&csv).unwrap().len(), 288);
        for bad in [
            ROW.repeat(287),
            ROW.repeat(289),
            csv.replacen("-3", "NaN", 1),
            csv.replacen("-3", "broken,0", 1),
            csv.replacen("-3", "0,0", 1),
            csv.replacen("0,1,0", "1,0,0", 1),
        ] {
            assert!(parse(&bad).is_err());
        }
    }

    #[test]
    fn sample_clock_never_drifts_behind_camera() {
        for f in 0..288 {
            assert_eq!(sample_window(f * 2000), (f, (f + 1).min(287), 0.0));
        }
        assert_eq!(sample_window(287_000), (143, 144, 0.5));
        assert_eq!(sample_window(575_999).0, 287);
        assert_eq!(sample_window(575_999).1, 287);
    }
}
