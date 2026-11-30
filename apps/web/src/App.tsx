import { ChangeEvent, useEffect, useRef, useState } from "react";
import { GuitarCoverPlayer } from "./audio/guitarSynth";
import { ChordSheet } from "./components/ChordSheet";
import { TabSheet } from "./components/TabSheet";
import type {
  AnalysisMode,
  AnalysisResult,
  CapabilitiesResponse,
  ChordAlternative,
  Job,
} from "./types/contracts";

export default function App() {
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<AnalysisMode>("chords");
  const [capo, setCapo] = useState<number>(0);
  const [rightsConfirmed, setRightsConfirmed] = useState<boolean>(true);
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [currentTimeS, setCurrentTimeS] = useState<number>(0);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  const [loopRange, setLoopRange] = useState<[number, number] | null>(null);
  const [isPlayingCover, setIsPlayingCover] = useState<boolean>(false);
  const [history, setHistory] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const coverPlayerRef = useRef<GuitarCoverPlayer | null>(null);

  const refreshHistory = () => {
    fetch("/api/v1/jobs?status=completed&limit=50")
      .then((res) => (res.ok ? res.json() : []))
      .then((items: Job[]) => setHistory(items))
      .catch(() => setHistory([]));
  };

  useEffect(() => {
    coverPlayerRef.current = new GuitarCoverPlayer();
    refreshHistory();
    return () => {
      coverPlayerRef.current?.stop();
    };
  }, []);

  useEffect(() => {
    fetch("/api/v1/capabilities")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("Capabilities unavailable"))))
      .then((data: CapabilitiesResponse) => setCapabilities(data))
      .catch(() => setCapabilities(null));
  }, []);

  useEffect(() => {
    if (!job || job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
      return;
    }
    const timer = window.setInterval(async () => {
      const res = await fetch(`/api/v1/jobs/${job.job_id}`);
      if (!res.ok) return;
      const updated: Job = await res.json();
      setJob(updated);
      if (updated.status === "completed") {
        const resData = await fetch(`/api/v1/jobs/${job.job_id}/result`);
        if (resData.ok) {
          setResult(await resData.json());
        }
        refreshHistory();
      }
    }, 800);
    const handleDeleteJob = async (targetJobId?: string) => {
    const idToDelete = targetJobId ?? job?.job_id;
    if (!idToDelete) return;
    if (job?.job_id === idToDelete) {
      coverPlayerRef.current?.stop();
      setIsPlayingCover(false);
    }
    const res = await fetch(`/api/v1/jobs/${idToDelete}`, { method: "DELETE" });
    if (res.ok) {
      if (job?.job_id === idToDelete) {
        setJob(null);
        setResult(null);
        setLoopRange(null);
        setCurrentTimeS(0);
      }
      refreshHistory();
    }
  };

  const handleLoadFromHistory = async (histJob: Job) => {
    coverPlayerRef.current?.stop();
    setIsPlayingCover(false);
    setError(null);
    setLoopRange(null);
    setCurrentTimeS(0);
    setJob(histJob);
    const res = await fetch(`/api/v1/jobs/${histJob.job_id}/result`);
    if (res.ok) {
      setResult(await res.json());
    } else {
      setError("Could not load saved result for this history item.");
    }
  };

  const handleToggleGuitarCover = () => {
    if (!result || !coverPlayerRef.current) return;
    if (isPlayingCover) {
      coverPlayerRef.current.stop();
      setIsPlayingCover(false);
      return;
    }
    // Pause original audio so user hears the synthesized guitar cover clearly
    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }
    const durationS = result.metadata.asset.duration_s;
    const startFromS = loopRange ? loopRange[0] : 0;
    setIsPlayingCover(true);

    if (result.mode === "tab") {
      coverPlayerRef.current.playTab(result.tab_arrangement, durationS, {
        playbackRate,
        startFromS,
        onTick: (t) => setCurrentTimeS(t),
        onEnded: () => setIsPlayingCover(false),
      });
    } else {
      const th = result.metadata.timeline.tempo_hypotheses;
      const bpm = th.length > 0 && typeof th[0].value === "number" ? th[0].value : 110;
      coverPlayerRef.current.playChords(result.chords, result.voicings, durationS, bpm, {
        playbackRate,
        startFromS,
        onTick: (t) => setCurrentTimeS(t),
        onEnded: () => setIsPlayingCover(false),
      });
    }
  };

  return () => window.clearInterval(timer);
  }, [job]);

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    setError(null);
    const selected = e.target.files?.[0] ?? null;
    if (!selected) return;
    if (capabilities && selected.size > capabilities.max_upload_mb * 1024 * 1024) {
      setError(`File exceeds ${capabilities.max_upload_mb} MB limit.`);
      return;
    }
    setFile(selected);
  };

  const handleSubmit = async () => {
    if (!file) return;
    setError(null);
    setResult(null);
    setLoopRange(null);
    setCurrentTimeS(0);
    const form = new FormData();
    form.append("file", file);
    form.append("mode", mode);
    form.append("capo", String(capo));
    form.append("rights_confirmed", String(rightsConfirmed));

    const res = await fetch("/api/v1/jobs", { method: "POST", body: form });
    if (!res.ok) {
      const payload = await res.json().catch(() => ({ detail: "Upload failed" }));
      setError(payload.detail ?? "Upload failed");
      return;
    }
    setJob(await res.json());
  };

  const handleSeek = (timeS: number) => {
    if (!audioRef.current) return;
    audioRef.current.currentTime = timeS;
    setCurrentTimeS(timeS);
  };

  const handleTimeUpdate = (t: number) => {
    setCurrentTimeS(t);
    if (loopRange && audioRef.current && t >= loopRange[1]) {
      audioRef.current.currentTime = loopRange[0];
    }
  };

  const handleApplyCorrection = async (chordId: string, alt: ChordAlternative) => {
    if (!job) return;
    const res = await fetch(`/api/v1/jobs/${job.job_id}/corrections`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chord_id: chordId,
        display_name: alt.display_name,
        root_pc: alt.root_pc,
        quality: alt.quality,
      }),
    });
    if (res.ok) {
      setResult(await res.json());
    }
  };

  const handleApplyTabCorrection = async (sourceNoteId: string, stringNum: number, fretRel: number) => {
    if (!job) return;
    const res = await fetch(`/api/v1/jobs/${job.job_id}/tab-corrections`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source_note_id: sourceNoteId,
        string: stringNum,
        fret_relative_to_capo: fretRel,
      }),
    });
    if (res.ok) {
      setResult(await res.json());
    }
  };

  const handleDeleteJob = async (targetJobId?: string) => {
    const idToDelete = targetJobId ?? job?.job_id;
    if (!idToDelete) return;
    if (job?.job_id === idToDelete) {
      coverPlayerRef.current?.stop();
      setIsPlayingCover(false);
    }
    const res = await fetch(`/api/v1/jobs/${idToDelete}`, { method: "DELETE" });
    if (res.ok) {
      if (job?.job_id === idToDelete) {
        setJob(null);
        setResult(null);
        setLoopRange(null);
        setCurrentTimeS(0);
      }
      refreshHistory();
    }
  };

  const handleLoadFromHistory = async (histJob: Job) => {
    coverPlayerRef.current?.stop();
    setIsPlayingCover(false);
    setError(null);
    setLoopRange(null);
    setCurrentTimeS(0);
    setJob(histJob);
    const res = await fetch(`/api/v1/jobs/${histJob.job_id}/result`);
    if (res.ok) {
      setResult(await res.json());
    } else {
      setError("Could not load saved result for this history item.");
    }
  };

  const handleToggleGuitarCover = () => {
    if (!result || !coverPlayerRef.current) return;
    if (isPlayingCover) {
      coverPlayerRef.current.stop();
      setIsPlayingCover(false);
      return;
    }
    // Pause original audio so user hears the synthesized guitar cover clearly
    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }
    const durationS = result.metadata.asset.duration_s;
    const startFromS = loopRange ? loopRange[0] : 0;
    setIsPlayingCover(true);

    if (result.mode === "tab") {
      coverPlayerRef.current.playTab(result.tab_arrangement, durationS, {
        playbackRate,
        startFromS,
        onTick: (t) => setCurrentTimeS(t),
        onEnded: () => setIsPlayingCover(false),
      });
    } else {
      const th = result.metadata.timeline.tempo_hypotheses;
      const bpm = th.length > 0 && typeof th[0].value === "number" ? th[0].value : 110;
      coverPlayerRef.current.playChords(result.chords, result.voicings, durationS, bpm, {
        playbackRate,
        startFromS,
        onTick: (t) => setCurrentTimeS(t),
        onEnded: () => setIsPlayingCover(false),
      });
    }
  };

  return (
    <main className="container">
      <header className="card">
        <h1>Music-to-Acoustic-Guitar (Musiar)</h1>
        <p className="muted">
          Audio-grounded chord progression sheets and adaptive lead-melody guitar TAB.
        </p>
        {capabilities && (
          <p className="muted">
            Compute: <span className="badge">{capabilities.compute_device}</span> · Formats:{" "}
            {capabilities.supported_formats.join(", ").toUpperCase()} · Max {capabilities.max_upload_mb} MB
          </p>
        )}
      </header>

      <section className="card">
        <h2>1. Upload Audio</h2>
        <input type="file" accept="audio/*" onChange={handleFileChange} />
        {file && <p className="muted">Selected: {file.name}</p>}

        <h2>2. Choose Output Mode</h2>
        <div className="mode-grid">
          <button
            type="button"
            className={`mode-btn ${mode === "chords" ? "active" : ""}`}
            onClick={() => setMode("chords")}
          >
            <strong>Chord Mode</strong>
            <p className="muted">
              Section-based chord progression sheet, guitar chord shapes, capo/tuning &amp; strumming recommendations.
            </p>
          </button>
          <button
            type="button"
            className={`mode-btn ${mode === "tab" ? "active" : ""}`}
            onClick={() => setMode("tab")}
          >
            <strong>Adaptive Lead-Melody TAB Mode</strong>
            <p className="muted">
              Follows lead vocal melody when singing is active, and prominent instrumental melody/fills otherwise.
            </p>
          </button>
        </div>

        <label className="muted" style={{ display: "block", marginBottom: "0.75rem" }}>
          Capo preference (0 = none):{" "}
          <input
            type="number"
            min={0}
            max={12}
            value={capo}
            onChange={(e) => setCapo(Number(e.target.value) || 0)}
            style={{ width: 60, marginLeft: 8 }}
          />
        </label>

        <label className="muted" style={{ display: "block", marginBottom: "0.75rem" }}>
          <input
            type="checkbox"
            checked={rightsConfirmed}
            onChange={(e) => setRightsConfirmed(e.target.checked)}
            style={{ marginRight: 8 }}
          />
          I confirm I have the rights or permission needed to upload and process this audio.
        </label>

        <button type="button" className="primary-btn" disabled={!file || !rightsConfirmed} onClick={handleSubmit}>
          Start Analysis
        </button>
        {error && <p style={{ color: "#f87171" }}>{error}</p>}
      </section>

      {history.length > 0 && (
        <section className="card">
          <h2>Completed Songs History ({history.length})</h2>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
            {history.map((item) => (
              <div
                key={item.job_id}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: "0.5rem",
                  padding: "0.55rem 0.75rem",
                  background: job?.job_id === item.job_id ? "#0c4a6e44" : "#0f172a",
                  border: job?.job_id === item.job_id ? "1px solid #38bdf8" : "1px solid #334155",
                  borderRadius: 8,
                }}
              >
                <div>
                  <strong>{item.filename}</strong>{" "}
                  <span className="badge">{item.mode.toUpperCase()}</span>{" "}
                  {item.capo > 0 && <span className="badge">Capo {item.capo}</span>}{" "}
                  <span className="muted" style={{ fontSize: "0.8rem" }}>
                    {new Date(item.created_at).toLocaleString()}
                  </span>
                </div>
                <div style={{ display: "flex", gap: "0.4rem" }}>
                  <button
                    type="button"
                    className="badge"
                    style={{ border: "1px solid #38bdf8", color: "#38bdf8", cursor: "pointer" }}
                    onClick={() => handleLoadFromHistory(item)}
                  >
                    Load &amp; Play
                  </button>
                  <button
                    type="button"
                    className="badge"
                    style={{ border: "1px solid #ef4444", color: "#f87171", cursor: "pointer" }}
                    onClick={() => handleDeleteJob(item.job_id)}
                  >
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {job && (
        <section className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h2 style={{ margin: 0 }}>Job Status</h2>
            <button
              type="button"
              className="badge"
              onClick={() => handleDeleteJob()}
              style={{ border: "1px solid #ef4444", color: "#f87171", cursor: "pointer" }}
            >
              Delete Job &amp; Audio
            </button>
          </div>
          <p>
            <strong>{job.filename}</strong> · <span className="badge">{job.status}</span> · Phase:{" "}
            <code>{job.phase}</code> ({job.progress}%)
          </p>
          {job.phase === "htdemucs_separating" && (
            <p className="muted">
              Running HTDemucs 4-stem neural separation on CPU (typically 45–90 seconds for a full song)...
            </p>
          )}
          {job.error && <p style={{ color: "#f87171" }}>{job.error.message}</p>}
          {job.status === "completed" && (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                <span className="muted">Original audio playback (click chord/note to seek):</span>
                <div style={{ display: "flex", gap: "0.35rem", alignItems: "center" }}>
                  <span className="muted">Speed:</span>
                  {[0.5, 0.75, 1.0, 1.25].map((r) => (
                    <button
                      key={r}
                      type="button"
                      className="badge"
                      onClick={() => setPlaybackRate(r)}
                      style={{
                        cursor: "pointer",
                        border: playbackRate === r ? "1px solid #38bdf8" : "none",
                        color: playbackRate === r ? "#38bdf8" : "#cbd5e1",
                      }}
                    >
                      {r}x
                    </button>
                  ))}
                </div>
              </div>
              <audio
                ref={audioRef}
                controls
                src={`/api/v1/jobs/${job.job_id}/audio`}
                onTimeUpdate={(e) => handleTimeUpdate(e.currentTarget.currentTime)}
                style={{ width: "100%" }}
              />
              {result && (
                <div style={{ marginTop: "0.65rem", display: "flex", alignItems: "center", gap: "0.75rem" }}>
                  <button
                    type="button"
                    className="primary-btn"
                    style={{ padding: "0.45rem 1rem", background: isPlayingCover ? "#dc2626" : "#059669" }}
                    onClick={handleToggleGuitarCover}
                  >
                    {isPlayingCover ? "Stop Guitar Cover" : "Play Generated Guitar Cover"}
                  </button>
                  <span className="muted">
                    Synthesizes the generated {result.mode === "tab" ? "TAB melody notes" : "chord voicings"} as plucked acoustic guitar.
                  </span>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {result && (result.available_stems.length > 0 || result.processing_summary.length > 0) && (
        <section className="card">
          <h2>Audio Processing Stages &amp; Separated Views</h2>
          {result.processing_summary.length > 0 && (
            <ul style={{ marginTop: 0 }}>
              {result.processing_summary.map((step, idx) => (
                <li key={idx} className="muted">
                  {step}
                </li>
              ))}
            </ul>
          )}
          {result.available_stems.length > 0 && (
            <div style={{ display: "grid", gap: "0.75rem", marginTop: "0.75rem" }}>
              {result.available_stems.map((stem) => (
                <div
                  key={stem.name}
                  style={{
                    padding: "0.65rem",
                    background: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: 8,
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.25rem" }}>
                    <strong>{stem.label}</strong>
                    <span className="muted" style={{ fontSize: "0.8rem" }}>
                      {stem.description}
                    </span>
                  </div>
                  <audio controls src={stem.url} style={{ width: "100%", marginTop: "0.45rem" }} />
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {result && result.mode === "chords" && (
        <ChordSheet
          result={result}
          currentTimeS={currentTimeS}
          onSeek={handleSeek}
          onApplyCorrection={handleApplyCorrection}
        />
      )}

      {result && result.mode === "tab" && (
        <TabSheet
          result={result}
          currentTimeS={currentTimeS}
          loopRange={loopRange}
          onSetLoopRange={setLoopRange}
          onSeek={handleSeek}
          onApplyTabCorrection={handleApplyTabCorrection}
        />
      )}

      {result && (
        <section className="card">
          <h2>Analysis Details &amp; Limitations</h2>
          <p className="muted">
            Duration: {result.metadata.asset.duration_s.toFixed(2)}s · Sample rate:{" "}
            {result.metadata.asset.original_sample_rate} Hz · Channels: {result.metadata.asset.channels} · Codec:{" "}
            {result.metadata.asset.codec}
          </p>
          {result.limitations.length > 0 && (
            <ul>
              {result.limitations.map((item, idx) => (
                <li key={idx} className="muted">
                  {item}
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </main>
  );
}
