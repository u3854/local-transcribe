class Pcm16DownsampleProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options.processorOptions && options.processorOptions.targetSampleRate) || 16000;
    this.chunkSize = 800; // 50 ms at 16 kHz
    this.outBuffer = new Int16Array(this.chunkSize);
    this.outIndex = 0;
    this.phase = 0;
    this.prevSample = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    // Mix all channels in input[0] down to mono float32
    const channelCount = input.length;
    const frameCount = input[0].length;
    const ratio = sampleRate / this.targetRate;

    if (ratio <= 1.0001 && ratio >= 0.9999) {
      for (let i = 0; i < frameCount; i++) {
        let sum = 0;
        for (let c = 0; c < channelCount; c++) {
          sum += input[c][i];
        }
        const s = Math.max(-1, Math.min(1, sum / channelCount));
        this._pushSample(s);
      }
      return true;
    }

    // Linear interpolation resampler from browser AudioContext rate to 16 kHz
    while (this.phase < frameCount) {
      const idx = Math.floor(this.phase);
      const frac = this.phase - idx;

      let s0 = 0;
      let s1 = 0;
      for (let c = 0; c < channelCount; c++) {
        const ch = input[c];
        s0 += idx === 0 && this.phase < 1 ? this.prevSample : ch[Math.max(0, idx)];
        s1 += ch[Math.min(frameCount - 1, idx + 1)];
      }
      s0 /= channelCount;
      s1 /= channelCount;

      const interp = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
      this._pushSample(interp);
      this.phase += ratio;
    }

    this.phase -= frameCount;
    let last = 0;
    for (let c = 0; c < channelCount; c++) {
      last += input[c][frameCount - 1];
    }
    this.prevSample = last / channelCount;
    return true;
  }

  _pushSample(sample) {
    this.outBuffer[this.outIndex++] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    if (this.outIndex >= this.chunkSize) {
      const copy = this.outBuffer.slice();
      this.port.postMessage(copy.buffer, [copy.buffer]);
      this.outIndex = 0;
    }
  }
}

registerProcessor("pcm16-downsample-processor", Pcm16DownsampleProcessor);
