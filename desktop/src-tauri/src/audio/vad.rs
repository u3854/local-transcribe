use std::collections::VecDeque;

/// Independent per-mic gate and speech VAD filter executed before mixing with system audio.
///
/// Each hop is 50 ms at 16 kHz (800 samples).
/// - When `armed == false`: outputs silence (zeros), keeping system audio untouched.
/// - When `armed == true && vad_enabled == false`: passes mic samples directly.
/// - When `armed == true && vad_enabled == true`: uses an RMS + speech-envelope detector
///   with a 250 ms pre-roll and 400 ms hangover tail so word onsets/inter-word pauses stay
///   natural while keyboard clicks and room noise are muted.
pub struct MicSpeechGate {
    armed: bool,
    vad_enabled: bool,
    threshold: f32,
    pre_roll: VecDeque<Vec<f32>>,
    pre_roll_cap: usize,
    active_speech_hops: usize,
    hangover_hops: usize,
    hangover_max: usize,
    in_speech: bool,
}

impl MicSpeechGate {
    pub fn new(armed: bool, vad_enabled: bool, threshold: f32) -> Self {
        Self {
            armed,
            vad_enabled,
            threshold: threshold.max(0.001),
            pre_roll: VecDeque::with_capacity(5),
            pre_roll_cap: 5, // 250 ms at 50 ms hops
            active_speech_hops: 0,
            hangover_hops: 0,
            hangover_max: 8, // 400 ms hangover tail
            in_speech: false,
        }
    }

    pub fn set_armed(&mut self, armed: bool) {
        if self.armed != armed {
            self.armed = armed;
            if !armed {
                self.reset_vad();
            }
        }
    }

    pub fn set_vad(&mut self, enabled: bool, threshold: f32) {
        self.vad_enabled = enabled;
        self.threshold = threshold.max(0.001);
        if !enabled {
            self.reset_vad();
        }
    }

    pub fn is_armed(&self) -> bool {
        self.armed
    }

    fn reset_vad(&mut self) {
        self.pre_roll.clear();
        self.active_speech_hops = 0;
        self.hangover_hops = 0;
        self.in_speech = false;
    }

    pub fn compute_rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
        (sum_sq / samples.len() as f32).sqrt()
    }

    /// Process a single 16 kHz mono hop.
    /// Returns `(gated_samples, raw_rms, is_speech)`.
    pub fn process_hop(&mut self, hop: &[f32]) -> (Vec<f32>, f32, bool) {
        let rms = Self::compute_rms(hop);
        if !self.armed {
            return (vec![0.0; hop.len()], rms, false);
        }

        let above = rms >= self.threshold;
        if !self.vad_enabled {
            return (hop.to_vec(), rms, above);
        }

        if above {
            self.active_speech_hops += 1;
            self.hangover_hops = self.hangover_max;

            if !self.in_speech {
                // Require 2 consecutive above-threshold hops (100 ms) or strong onset
                // to reject brief single-hop keyboard clicks.
                if self.active_speech_hops >= 2 || rms >= self.threshold * 2.2 {
                    self.in_speech = true;
                    // Blend the most recent pre-roll hop smoothly into this hop
                    // without changing total hop length (pre-roll onset boost on attack).
                    if let Some(prev) = self.pre_roll.back() {
                        let mut out = Vec::with_capacity(hop.len());
                        let blend = hop.len().min(prev.len()).min(160);
                        for i in 0..blend {
                            let w = i as f32 / blend as f32;
                            out.push(prev[prev.len() - blend + i] * (1.0 - w) + hop[i] * w);
                        }
                        out.extend_from_slice(&hop[blend..]);
                        self.pre_roll.clear();
                        return (out, rms, true);
                    }
                    self.pre_roll.clear();
                    return (hop.to_vec(), rms, true);
                } else {
                    if self.pre_roll.len() >= self.pre_roll_cap {
                        self.pre_roll.pop_front();
                    }
                    self.pre_roll.push_back(hop.to_vec());
                    return (vec![0.0; hop.len()], rms, false);
                }
            }

            return (hop.to_vec(), rms, true);
        }

        // Below threshold
        self.active_speech_hops = 0;
        if self.in_speech && self.hangover_hops > 0 {
            self.hangover_hops -= 1;
            // Gentle fade on final hangover hop
            if self.hangover_hops == 0 {
                self.in_speech = false;
                let mut faded = hop.to_vec();
                let n = faded.len().max(1) as f32;
                for (i, s) in faded.iter_mut().enumerate() {
                    *s *= 1.0 - (i as f32 / n);
                }
                return (faded, rms, true);
            }
            return (hop.to_vec(), rms, true);
        }

        self.in_speech = false;
        if self.pre_roll.len() >= self.pre_roll_cap {
            self.pre_roll.pop_front();
        }
        self.pre_roll.push_back(hop.to_vec());
        (vec![0.0; hop.len()], rms, false)
    }
}

#[cfg(test)]
mod tests {
    use super::MicSpeechGate;

    #[test]
    fn muted_gate_zeroes_loud_audio() {
        let mut gate = MicSpeechGate::new(false, true, 0.01);
        let loud = vec![0.4f32; 800];
        let (out, rms, speech) = gate.process_hop(&loud);
        assert!(rms > 0.3);
        assert!(!speech);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn armed_vad_rejects_single_click_and_passes_sustained_speech() {
        let mut gate = MicSpeechGate::new(true, true, 0.02);
        let quiet = vec![0.002f32; 800];
        let click = vec![0.03f32; 800];
        let voice = vec![0.12f32; 800];

        // Single mild click followed by silence should stay gated off
        let (out_click, _, speech_click) = gate.process_hop(&click);
        assert!(!speech_click);
        assert!(out_click.iter().all(|&s| s == 0.0));

        let (_, _, speech_quiet) = gate.process_hop(&quiet);
        assert!(!speech_quiet);

        // Sustained speech opens the gate and keeps hangover tail open briefly
        let (out_v1, _, s1) = gate.process_hop(&voice);
        assert!(s1);
        assert!(out_v1.iter().any(|&s| s > 0.05));

        let (_, _, s_tail) = gate.process_hop(&quiet);
        assert!(s_tail);
    }

    #[test]
    fn armed_without_vad_passes_raw_samples() {
        let mut gate = MicSpeechGate::new(true, false, 0.05);
        let low = vec![0.01f32; 800];
        let (out, _, speech) = gate.process_hop(&low);
        assert!(!speech);
        assert_eq!(out, low);
    }
}
