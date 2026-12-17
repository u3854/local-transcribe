pub struct LinearResampler {
    in_rate: f64,
    out_rate: f64,
    pos: f64,
    prev_sample: Option<f32>,
}

impl LinearResampler {
    pub fn new(in_rate: u32, out_rate: usize) -> Self {
        Self {
            in_rate: in_rate.max(1) as f64,
            out_rate: out_rate.max(1) as f64,
            pos: 0.0,
            prev_sample: None,
        }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if (self.in_rate - self.out_rate).abs() < 1.0 {
            return input.to_vec();
        }

        let step = self.in_rate / self.out_rate;
        let mut combined = Vec::with_capacity(input.len() + 1);
        let offset = if let Some(prev) = self.prev_sample {
            combined.push(prev);
            1.0
        } else {
            0.0
        };
        combined.extend_from_slice(input);

        let mut p = self.pos + offset;
        let max_idx = (combined.len() - 1) as f64;
        let mut out = Vec::with_capacity(((input.len() as f64) / step).ceil() as usize + 2);

        while p < max_idx {
            let idx = p.floor() as usize;
            let frac = (p - idx as f64) as f32;
            let a = combined[idx];
            let b = combined[idx + 1];
            out.push(a + (b - a) * frac);
            p += step;
        }

        self.prev_sample = combined.last().copied();
        self.pos = p - (combined.len() - 1) as f64;
        if self.pos < 0.0 {
            self.pos = 0.0;
        }
        out
    }
}
