import { useEffect, useRef, useState } from "react";
import * as alphaTab from "@coderline/alphatab";

interface Props {
  alphatex: string;
}

export function AlphaTabViewer({ alphatex }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [renderError, setRenderError] = useState<string | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !alphatex) return;
    setRenderError(null);

    let api: alphaTab.AlphaTabApi | null = null;
    try {
      const settings = new alphaTab.Settings();
      settings.core.useWorkers = false;
      settings.core.fontDirectory = "/font/";
      api = new alphaTab.AlphaTabApi(el, settings);
      api.error.on((err) => {
        setRenderError(err?.message ?? "alphaTab failed to render score");
      });
      api.tex(alphatex);
    } catch (err) {
      setRenderError(err instanceof Error ? err.message : "alphaTab render unavailable");
    }

    return () => {
      try {
        api?.destroy();
      } catch {
        // ignore cleanup error
      }
    };
  }, [alphatex]);

  if (renderError) {
    return (
      <p className="muted">
        alphaTab SVG renderer notice: {renderError}. Using built-in interactive 6-string TAB grid below.
      </p>
    );
  }

  return (
    <div
      ref={containerRef}
      style={{
        background: "#ffffff",
        color: "#0f172a",
        borderRadius: 8,
        padding: "0.75rem",
        overflowX: "auto",
      }}
    />
  );
}
