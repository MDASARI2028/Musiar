/**
 * Web Audio Karplus-Strong acoustic guitar synthesizer for playing back
 * generated TAB arrangements and Chord Mode voicings in the browser.
 */

import type { ArrangementEvent, ChordEvent, ChordVoicing } from "../types/contracts";

function midiToHz(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/**
 * Render a single plucked acoustic guitar note using Karplus-Strong synthesis
 * into an AudioBuffer so playback is click-free and low-CPU.
 */
function createPluckedStringBuffer(
  ctx: BaseAudioContext,
  freqHz: number,
  durationS: number,
  gainScale = 0.35
): AudioBuffer {
  const sr = ctx.sampleRate;
  const totalSamples = Math.max(1, Math.floor(sr * Math.max(0.25, durationS + 0.35)));
  const buffer = ctx.createBuffer(1, totalSamples, sr);
  const out = buffer.getChannelData(0);

  const period = Math.max(2, Math.round(sr / Math.max(40, freqHz)));
  const ring = new Float32Array(period);
  for (let i = 0; i < period; i++) {
    ring[i] = (Math.random() * 2 - 1) * gainScale;
  }

  // Body-warmth damping factor (higher notes decay slightly faster)
  const decay = Math.min(0.996, Math.max(0.982, 0.994 - (freqHz - 100) * 0.00001));
  let idx = 0;
  let prev = 0;

  for (let n = 0; n < totalSamples; n++) {
    const curr = ring[idx];
    // Simple 2-point low-pass filter for warm acoustic string decay
    const filtered = 0.5 * (curr + prev) * decay;
    ring[idx] = filtered;
    prev = curr;
    idx = (idx + 1) % period;

    // Gentle release envelope near the end
    const env = n > totalSamples - sr * 0.08 ? (totalSamples - n) / (sr * 0.08) : 1.0;
    out[n] = filtered * Math.max(0, env);
  }

  return buffer;
}

export class GuitarCoverPlayer {
  private ctx: AudioContext | null = null;
  private sources: AudioBufferSourceNode[] = [];
  private rafId: number | null = null;
  private startCtxTime = 0;
  private startOffsetS = 0;
  private rate = 1.0;
  private durationS = 0;
  private onTick?: (timeS: number) => void;
  private onEnded?: () => void;

  stop(): void {
    for (const src of this.sources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore already stopped
      }
    }
    this.sources = [];
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
    }
    if (this.ctx.state === "suspended") {
      void this.ctx.resume();
    }
    return this.ctx;
  }

  private startCursorLoop(): void {
    const tick = () => {
      if (!this.ctx) return;
      const elapsed = (this.ctx.currentTime - this.startCtxTime) * this.rate;
      const current = this.startOffsetS + elapsed;
      if (current >= this.durationS) {
        this.stop();
        this.onTick?.(0);
        this.onEnded?.();
        return;
      }
      this.onTick?.(current);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  playTab(
    events: ArrangementEvent[],
    durationS: number,
    options: {
      playbackRate?: number;
      startFromS?: number;
      onTick?: (timeS: number) => void;
      onEnded?: () => void;
    } = {}
  ): void {
    this.stop();
    const ctx = this.ensureContext();
    this.rate = options.playbackRate ?? 1.0;
    this.startOffsetS = options.startFromS ?? 0;
    this.durationS = durationS;
    this.onTick = options.onTick;
    this.onEnded = options.onEnded;
    this.startCtxTime = ctx.currentTime + 0.05;

    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      if (ev.offset_s <= this.startOffsetS) continue;
      const relStart = Math.max(0, (ev.onset_s - this.startOffsetS) / this.rate);
      const nextOnset = i + 1 < events.length ? events[i + 1].onset_s : ev.offset_s + 0.35;
      const ringUntil = Math.min(ev.offset_s + 0.28, nextOnset + 0.08);
      const dur = Math.max(0.22, (ringUntil - ev.onset_s) / this.rate);
      const buf = createPluckedStringBuffer(ctx, midiToHz(ev.pitch_midi), dur, 0.42);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      src.start(this.startCtxTime + relStart);
      this.sources.push(src);
    }

    this.startCursorLoop();
  }

  playChords(
    chords: ChordEvent[],
    voicings: ChordVoicing[],
    durationS: number,
    bpm: number,
    options: {
      playbackRate?: number;
      startFromS?: number;
      onTick?: (timeS: number) => void;
      onEnded?: () => void;
    } = {}
  ): void {
    this.stop();
    const ctx = this.ensureContext();
    this.rate = options.playbackRate ?? 1.0;
    this.startOffsetS = options.startFromS ?? 0;
    this.durationS = durationS;
    this.onTick = options.onTick;
    this.onEnded = options.onEnded;
    this.startCtxTime = ctx.currentTime + 0.05;

    const voicingMap = new Map(voicings.map((v) => [v.chord_event_id, v]));
    const beatDur = 60 / Math.max(40, Math.min(240, bpm));

    for (const chord of chords) {
      if (chord.end_s <= this.startOffsetS) continue;
      const voicing = voicingMap.get(chord.id);
      if (!voicing) continue;

      // Strum on chord onset and each beat inside the chord span
      const strumTimes: number[] = [];
      for (let t = chord.start_s; t < chord.end_s - 0.1; t += beatDur) {
        if (t >= this.startOffsetS - 0.05) {
          strumTimes.push(t);
        }
      }
      if (strumTimes.length === 0) strumTimes.push(chord.start_s);

      for (const strumT of strumTimes) {
        const baseRel = Math.max(0, (strumT - this.startOffsetS) / this.rate);
        let stringOffset = 0;
        for (let s = 0; s < 6; s++) {
          const fret = voicing.frets[s];
          if (fret < 0) continue;
          const midi = voicing.tuning[s] + voicing.capo + fret;
          const buf = createPluckedStringBuffer(ctx, midiToHz(midi), beatDur * 1.15, 0.16);
          const src = ctx.createBufferSource();
          src.buffer = buf;
          src.connect(ctx.destination);
          // 18ms arpeggiated strum stagger across strings
          src.start(this.startCtxTime + baseRel + stringOffset * 0.018);
          this.sources.push(src);
          stringOffset++;
        }
      }
    }

    this.startCursorLoop();
  }
}
