/// Mix gated mic + system 16 kHz mono float32 hops into little-endian PCM16 bytes.
///
/// When `mic_armed == false`, system audio is passed through at unity gain (1.0)
/// so pure system/video playback retains full volume.
/// When `mic_armed == true`, mic and system are balanced (0.55 * mic + 0.65 * sys)
/// matching `ServerAudioCapture._mixer_loop`.
pub fn mix_to_pcm16_le(mic: &[f32], sys: &[f32], mic_armed: bool) -> Vec<u8> {
    let len = mic.len().max(sys.len());
    let mut bytes = Vec::with_capacity(len * 2);

    for i in 0..len {
        let s = sys.get(i).copied().unwrap_or(0.0);
        let mixed = if mic_armed {
            let m = mic.get(i).copied().unwrap_or(0.0);
            (0.55 * m + 0.65 * s).clamp(-1.0, 1.0)
        } else {
            s.clamp(-1.0, 1.0)
        };
        let pcm16 = (mixed * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        bytes.extend_from_slice(&pcm16.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::mix_to_pcm16_le;

    #[test]
    fn system_only_passes_unity_gain_when_mic_disarmed() {
        let mic = vec![0.5f32; 4];
        let sys = vec![0.5f32; 4];
        let bytes = mix_to_pcm16_le(&mic, &sys, false);
        let sample = i16::from_le_bytes([bytes[0], bytes[1]]);
        assert!((sample - 16384).abs() <= 2);
    }

    #[test]
    fn armed_mix_balances_and_clamps() {
        let mic = vec![1.0f32; 2];
        let sys = vec![1.0f32; 2];
        let bytes = mix_to_pcm16_le(&mic, &sys, true);
        let sample = i16::from_le_bytes([bytes[0], bytes[1]]);
        assert_eq!(sample, 32767);
    }
}
