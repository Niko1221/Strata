// Capture and playout share a 48 kHz clock. Capture keeps running during
// playback and while a cancelled generation is being retired at the server.
class StrataDuplex extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new Int16Array(320);
    this.capture = 0;
    this.ring = new Float32Array(64);
    this.cursor = this.phase = this.total = 0;
    // Low-pass before decimating the browser stream to 16 kHz.
    const taps = Array.from({length: 49}, (_, i) => {
      const a = Math.PI * (i - 24);
      const cutoff = 2 * 7000 / sampleRate;
      return (a === 0 ? cutoff : Math.sin(cutoff * a) / a)
        * (0.54 - 0.46 * Math.cos(Math.PI * i / 24));
    });
    const gain = taps.reduce((a, b) => a + b, 0);
    this.filter = Float32Array.from(taps, t => t / gain);
    this.queue = [];
    this.port.onmessage = ({data}) => {
      switch (data.type) {
      case "start":
        this.live = true;
        break;
      case "play":
        if (this.queue.length >= 4) {
          this.port.postMessage({type: "overflow"});
        } else {
          this.queue.push({...data, done: 0});
        }
        break;
      case "cut": {
        const first = this.queue[0];
        this.queue.length = 0;
        this.port.postMessage({type: "cut", unit: first?.unit,
          samples: first ? Math.floor(first.done / 2) : 0, frame: currentFrame});
        break;
      }
      case "stop":
        this.live = false;
        this.queue.length = 0;
      }
    };
  }

  process(inputs, outputs) {
    if (!this.live) return true;
    const mic = inputs[0]?.[0];
    const out = outputs[0][0];
    for (let i = 0; i < out.length; i++) {
      this.ring[this.cursor++ & 63] = mic?.[i] ?? 0;
      if (++this.phase === 3) {
        this.phase = 0;
        let x = 0;
        for (let j = 0; j < this.filter.length; j++) {
          x += this.filter[j] * this.ring[(this.cursor - j - 1) & 63];
        }
        this.total += x * x;
        this.packet[this.capture++] = Math.max(-32768, Math.min(32767, Math.round(x * 32768)));
        if (this.capture === this.packet.length) {
          this.port.postMessage({type: "mic", pcm: this.packet, rms: Math.sqrt(this.total / 320),
            frame: currentFrame + i + 1});
          this.total = this.capture = 0;
        }
      }

      const item = this.queue[0];
      if (!item) continue;
      if (item.delay > 0) {
        item.delay--;
        continue;
      }
      if (!item.done) {
        this.port.postMessage({type: "playing", unit: item.unit, frame: currentFrame + i});
      }
      const j = item.done >> 1;
      const a = item.pcm[j];
      out[i] = (item.done & 1) ? (a + (item.pcm[j + 1] ?? a)) / 2 : a;
      if (++item.done === 2 * item.pcm.length) {
        this.queue.shift();
        this.port.postMessage({type: "played", unit: item.unit, samples: item.pcm.length,
          tokens: item.tokens, frame: currentFrame + i + 1});
      }
    }
    return true;
  }
}
registerProcessor("strata-duplex", StrataDuplex);
