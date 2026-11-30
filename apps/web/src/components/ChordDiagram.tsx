import type { ChordVoicing } from "../types/contracts";

interface Props {
  label: string;
  voicing?: ChordVoicing;
}

export function ChordDiagram({ label, voicing }: Props) {
  const frets = voicing?.frets ?? [-1, -1, -1, -1, -1, -1];
  const fretted = frets.filter((f) => f > 0);
  const minFret = fretted.length > 0 ? Math.min(...fretted) : 1;
  const maxFret = fretted.length > 0 ? Math.max(...fretted) : 4;
  const baseFret = maxFret > 4 ? minFret : 1;

  return (
    <div style={{ display: "inline-flex", flexDirection: "column", alignItems: "center", width: 92 }}>
      <strong style={{ fontSize: "0.95rem", marginBottom: 4 }}>{label}</strong>
      <svg width="84" height="92" viewBox="0 0 84 92" aria-label={`Chord diagram for ${label}`}>
        {/* Nut or base fret indicator */}
        {baseFret === 1 ? (
          <line x1="14" y1="18" x2="70" y2="18" stroke="#e2e8f0" strokeWidth="3" />
        ) : (
          <text x="2" y="30" fill="#94a3b8" fontSize="10">
            {baseFret}fr
          </text>
        )}

        {/* 4 fret lines */}
        {[0, 1, 2, 3, 4].map((row) => (
          <line
            key={row}
            x1="14"
            y1={18 + row * 16}
            x2="70"
            y2={18 + row * 16}
            stroke="#475569"
            strokeWidth="1"
          />
        ))}

        {/* 6 string lines */}
        {[0, 1, 2, 3, 4, 5].map((s) => (
          <line
            key={s}
            x1={14 + s * 11.2}
            y1="18"
            x2={14 + s * 11.2}
            y2="82"
            stroke="#64748b"
            strokeWidth="1.2"
          />
        ))}

        {/* Finger/open/mute markers */}
        {frets.map((fret, s) => {
          const x = 14 + s * 11.2;
          if (fret === -1) {
            return (
              <text key={s} x={x - 3} y="12" fill="#f87171" fontSize="10">
                x
              </text>
            );
          }
          if (fret === 0) {
            return <circle key={s} cx={x} cy="9" r="3.5" fill="none" stroke="#38bdf8" strokeWidth="1.4" />;
          }
          const rel = fret - baseFret + 1;
          if (rel < 1 || rel > 4) return null;
          const y = 18 + (rel - 0.5) * 16;
          return <circle key={s} cx={x} cy={y} r="4.5" fill="#38bdf8" />;
        })}
      </svg>
      {voicing && <span className="muted" style={{ fontSize: "0.7rem" }}>{voicing.position_name}</span>}
    </div>
  );
}
