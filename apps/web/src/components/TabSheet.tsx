import { useState } from "react";
import type { AnalysisResult, ArrangementEvent } from "../types/contracts";
import { AlphaTabViewer } from "./AlphaTabViewer";

interface Props {
  result: AnalysisResult;
  currentTimeS: number;
  loopRange: [number, number] | null;
  onSetLoopRange: (range: [number, number] | null) => void;
  onSeek: (timeS: number) => void;
  onApplyTabCorrection: (sourceNoteId: string, stringNum: number, fretRel: number) => Promise<void>;
}

const STRING_LABELS = ["E", "B", "G", "D", "A", "E"];

type TabViewMode = "both" | "numbers" | "notation";

export function TabSheet({
  result,
  currentTimeS,
  loopRange,
  onSetLoopRange,
  onSeek,
  onApplyTabCorrection,
}: Props) {
  const [viewMode, setViewMode] = useState<TabViewMode>("both");
  const [editingNote, setEditingNote] = useState<ArrangementEvent | null>(null);
  const [editString, setEditString] = useState<number>(1);
  const [editFret, setEditFret] = useState<number>(0);

  // Group notes into 8-note measures for clean classic TAB wrapping
  const measures: ArrangementEvent[][] = [];
  for (let i = 0; i < result.tab_arrangement.length; i += 8) {
    measures.push(result.tab_arrangement.slice(i, i + 8));
  }

  const { timeline } = result.metadata;
  const topTempo = timeline.tempo_hypotheses[0];
  const topMeter = timeline.meter_hypotheses[0];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <section className="card">
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.75rem" }}>
          <h2 style={{ margin: 0 }}>Adaptive Lead-Melody TAB</h2>
          <div style={{ display: "flex", gap: "0.5rem" }}>
            <a className="badge" href={`/api/v1/jobs/${result.job_id}/export?format=alphatex`} download="tab.alphatex.txt">
              Export alphaTex
            </a>
            <a className="badge" href={`/api/v1/jobs/${result.job_id}/export?format=musicxml`} download="tab.musicxml">
              Export MusicXML
            </a>
            <a className="badge" href={`/api/v1/jobs/${result.job_id}/export?format=ascii`} download="tab.ascii.txt">
              Export ASCII
            </a>
            <a className="badge" href={`/api/v1/jobs/${result.job_id}/export?format=midi`} download="tab.mid">
              Export MIDI
            </a>
          </div>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", margin: "0.75rem 0" }}>
          <span className="badge">Tuning: Standard E-A-D-G-B-E</span>
          <span className="badge">
            Tempo: {topTempo?.value ? `${String(topTempo.value)} BPM` : "uncertain"}
          </span>
          <span className="badge">Meter: {topMeter ? String(topMeter.value) : "uncertain"}</span>
          {loopRange && (
            <button
              type="button"
              className="badge"
              style={{ border: "1px solid #38bdf8", cursor: "pointer", color: "#38bdf8" }}
              onClick={() => onSetLoopRange(null)}
            >
              Looping {loopRange[0].toFixed(1)}s–{loopRange[1].toFixed(1)}s (Clear)
            </button>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", marginBottom: "0.65rem", flexWrap: "wrap" }}>
          <span className="muted">TAB Display:</span>
          {(
            [
              ["both", "Both Views"],
              ["numbers", "Numbers TAB Only"],
              ["notation", "Notation Symbols Only"],
            ] as const
          ).map(([modeKey, label]) => (
            <button
              key={modeKey}
              type="button"
              className="badge"
              onClick={() => setViewMode(modeKey)}
              style={{
                cursor: "pointer",
                border: viewMode === modeKey ? "1px solid #38bdf8" : "1px solid #475569",
                color: viewMode === modeKey ? "#38bdf8" : "#cbd5e1",
              }}
            >
              {label}
            </button>
          ))}
        </div>
        <p className="muted" style={{ margin: 0 }}>
          Generated playable foreground-melody arrangement (not guaranteed recovery of original guitar fingering).
        </p>
      </section>

      <section className="card">
        <h3>Vocal / Instrumental Segment Timeline (Click to Seek or Loop)</h3>
        {result.vocal_activity.length === 0 ? (
          <p className="muted">No vocal activity segments detected.</p>
        ) : (
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
            {result.vocal_activity.map((seg) => (
              <div key={seg.id} style={{ display: "inline-flex", gap: "0.25rem", alignItems: "center" }}>
                <button
                  type="button"
                  className="badge"
                  onClick={() => onSeek(seg.start_s)}
                  style={{
                    border: "1px solid #475569",
                    cursor: "pointer",
                    color: "#f8fafc",
                    background:
                      seg.label === "singing_lead"
                        ? "#0369a1"
                        : seg.label === "spoken_or_rap"
                        ? "#7c2d12"
                        : seg.label === "uncertain"
                        ? "#854d0e"
                        : "#334155",
                  }}
                >
                  {seg.label} ({seg.start_s.toFixed(1)}s–{seg.end_s.toFixed(1)}s)
                </button>
                <button
                  type="button"
                  className="badge"
                  title="Loop this segment"
                  style={{ border: "1px solid #475569", cursor: "pointer", color: "#cbd5e1" }}
                  onClick={() => {
                    onSetLoopRange([seg.start_s, seg.end_s]);
                    onSeek(seg.start_s);
                  }}
                >
                  Loop
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {result.alphatex && (
        <section
          className="card"
          style={{ display: viewMode === "both" || viewMode === "notation" ? "block" : "none" }}
        >
          <h3>Notation + TAB (alphaTab Symbols)</h3>
          <AlphaTabViewer alphatex={result.alphatex} />
        </section>
      )}

      {(viewMode === "both" || viewMode === "numbers") && (
        <section className="card">
          <h3 style={{ margin: 0 }}>Classic Numbers TAB ({result.tab_arrangement.length} notes — click note to seek or edit)</h3>

          {result.tab_arrangement.length === 0 ? (
            <p className="muted">No confident lead-melody notes detected.</p>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "1rem", marginTop: "0.75rem" }}>
              {measures.map((bar, barIdx) => (
                <div
                  key={`bar-${barIdx}`}
                  style={{
                    background: "#0f172a",
                    border: "1px solid #334155",
                    borderRadius: 8,
                    padding: "0.75rem",
                    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                    fontSize: "0.95rem",
                    overflowX: "auto",
                  }}
                >
                  <div style={{ display: "flex", marginBottom: "0.25rem", fontSize: "0.7rem", color: "#94a3b8" }}>
                    <span style={{ width: 24 }} />
                    {bar.map((ev) => (
                      <span key={`r-${ev.source_note_id}`} style={{ minWidth: 28, textAlign: "center" }}>
                        {ev.role === "vocal_melody" ? "VOC" : ev.role === "instrumental_fill" ? "FIL" : "INS"}
                      </span>
                    ))}
                  </div>
                  {[1, 2, 3, 4, 5, 6].map((strNum, idx) => (
                    <div key={strNum} style={{ display: "flex", alignItems: "center", lineHeight: 1.35 }}>
                      <span style={{ width: 24, color: "#94a3b8", fontWeight: 600 }}>{STRING_LABELS[idx]}|</span>
                      {bar.map((ev, evIdx) => {
                        const active = currentTimeS >= ev.onset_s && currentTimeS < ev.offset_s;
                        const isNoteHere = ev.string === strNum;
                        const prevEv = evIdx > 0 ? bar[evIdx - 1] : null;
                        const isSlide =
                          isNoteHere &&
                          prevEv &&
                          prevEv.string === strNum &&
                          (ev.technique === "slide_up" || ev.technique === "slide_down");
                        const slidePrefix =
                          ev.technique === "slide_up" ? "/" : ev.technique === "slide_down" ? "\\" : "";
                        const cutPrefix = ev.technique === "cut" ? "|" : "";

                        let token = "---";
                        if (isNoteHere) {
                          if (isSlide) {
                            token = `${slidePrefix}${ev.fret_relative_to_capo}-`;
                          } else {
                            token = `${cutPrefix}-${ev.fret_relative_to_capo}-`;
                          }
                        } else if (cutPrefix) {
                          token = "|--";
                        }

                        return (
                          <span
                            key={`${strNum}-${ev.source_note_id}`}
                            onClick={() => {
                              onSeek(ev.onset_s);
                              setEditingNote(ev);
                              setEditString(ev.string);
                              setEditFret(ev.fret_relative_to_capo);
                            }}
                            title={`${ev.onset_s.toFixed(2)}s | MIDI ${ev.pitch_midi}${
                              ev.technique ? ` | ${ev.technique}` : ""
                            }`}
                            style={{
                              minWidth: 28,
                              textAlign: "center",
                              cursor: "pointer",
                              color: isNoteHere ? (active ? "#22c55e" : "#f8fafc") : "#475569",
                              fontWeight: isNoteHere ? 700 : 400,
                              background: active && isNoteHere ? "#14532d66" : "transparent",
                              borderRadius: 4,
                            }}
                          >
                            {token}
                          </span>
                        );
                      })}
                      <span style={{ color: "#64748b", marginLeft: 4 }}>|</span>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          )}
          <p className="muted" style={{ marginTop: "0.65rem", marginBottom: 0, fontSize: "0.8rem" }}>
            Notation legend: <code>/</code> = slide up (e.g. <code>3/5</code>), <code>\</code> = slide down (e.g.{" "}
            <code>5\3</code>), <code>|</code> = phrase cut/rest (conservative articulation suggestions).
          </p>

          {editingNote && (
          <div style={{ marginTop: "0.75rem", padding: "0.75rem", background: "#0f172a", borderRadius: 8 }}>
            <strong>Edit Note {editingNote.source_note_id}</strong> ({editingNote.onset_s.toFixed(2)}s):{" "}
            <label style={{ marginLeft: 8 }}>
              String (1–6):{" "}
              <input
                type="number"
                min={1}
                max={6}
                value={editString}
                onChange={(e) => setEditString(Number(e.target.value) || 1)}
                style={{ width: 48 }}
              />
            </label>
            <label style={{ marginLeft: 12 }}>
              Fret:{" "}
              <input
                type="number"
                min={0}
                max={24}
                value={editFret}
                onChange={(e) => setEditFret(Number(e.target.value) || 0)}
                style={{ width: 48 }}
              />
            </label>
            <button
              type="button"
              className="primary-btn"
              style={{ marginLeft: 12, padding: "0.35rem 0.75rem" }}
              onClick={async () => {
                await onApplyTabCorrection(editingNote.source_note_id, editString, editFret);
                setEditingNote(null);
              }}
            >
              Save Position
            </button>
            <button
              type="button"
              className="badge"
              style={{ marginLeft: 8, border: "none", cursor: "pointer", color: "#cbd5e1" }}
              onClick={() => setEditingNote(null)}
            >
              Cancel
            </button>
          </div>
        )}
      </section>
      )}
    </div>
  );
}
