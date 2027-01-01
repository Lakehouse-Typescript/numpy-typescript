// Run `npm run demo` from the repository root.

import np from "numpy-typescript";

// A one-second measurement with a strong 37 Hz tone and a weaker harmonic.
const sampleRate = 1000;
const t = np.arange(sampleRate).div(sampleRate);
const phase = t.mul(2 * np.pi * 37);
const signal = np.sin(phase).add(np.sin(phase.mul(2)).mul(0.15));
const spectrum = np.fft.rfft(signal);
const bins = np.fft.rfftfreq(signal.size, 1 / sampleRate);
const peak = bins.item(np.abs(spectrum).argmax().item());
const restored = np.fft.irfft(spectrum, signal.size);

console.log(`Peak frequency: ${peak} Hz`);
console.log(`Signal recovered: ${np.allclose(signal, restored)}`);
