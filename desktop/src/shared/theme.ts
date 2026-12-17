export interface AccentPreset {
  id: string;
  label: string;
  swatch: string;
  shades: {
    100: string;
    200: string;
    300: string;
    400: string;
    500: string;
  };
}

export const ACCENT_PRESETS: AccentPreset[] = [
  {
    id: "mint",
    label: "Mint Green",
    swatch: "#10b981",
    shades: {
      100: "#d1fae5",
      200: "#a7f3d0",
      300: "#6ee7b7",
      400: "#34d399",
      500: "#10b981",
    },
  },
  {
    id: "neon_green",
    label: "Neon Green",
    swatch: "#39ff14",
    shades: {
      100: "#e4ffdb",
      200: "#c4ffad",
      300: "#8eff63",
      400: "#57ff24",
      500: "#2ee60a",
    },
  },
  {
    id: "aqua",
    label: "Aqua",
    swatch: "#06b6d4",
    shades: {
      100: "#cffafe",
      200: "#a5f3fc",
      300: "#67e8f9",
      400: "#22d3ee",
      500: "#06b6d4",
    },
  },
  {
    id: "deep_sea_blue",
    label: "Deep Sea Blue",
    swatch: "#2563eb",
    shades: {
      100: "#dbeafe",
      200: "#bfdbfe",
      300: "#93c5fd",
      400: "#60a5fa",
      500: "#2563eb",
    },
  },
  {
    id: "purple_violet",
    label: "Purple Violet",
    swatch: "#8b5cf6",
    shades: {
      100: "#ede9fe",
      200: "#ddd6fe",
      300: "#c4b5fd",
      400: "#a78bfa",
      500: "#8b5cf6",
    },
  },
  {
    id: "hot_pink",
    label: "Hot Pink",
    swatch: "#ff2e93",
    shades: {
      100: "#fce7f3",
      200: "#fbcfe8",
      300: "#f9a8d4",
      400: "#ff5cb0",
      500: "#ff2e93",
    },
  },
  {
    id: "golden_yellow",
    label: "Golden Yellow",
    swatch: "#eab308",
    shades: {
      100: "#fef9c3",
      200: "#fef08a",
      300: "#fde047",
      400: "#facc15",
      500: "#eab308",
    },
  },
  {
    id: "blood_red",
    label: "Blood Red",
    swatch: "#dc2626",
    shades: {
      100: "#fee2e2",
      200: "#fecaca",
      300: "#fca5a5",
      400: "#f87171",
      500: "#dc2626",
    },
  },
];

export function applyAccentColor(accentId?: string | null): void {
  const preset =
    ACCENT_PRESETS.find((p) => p.id === accentId) ?? ACCENT_PRESETS[0];
  const root = document.documentElement;
  root.style.setProperty("--color-emerald-100", preset.shades[100]);
  root.style.setProperty("--color-emerald-200", preset.shades[200]);
  root.style.setProperty("--color-emerald-300", preset.shades[300]);
  root.style.setProperty("--color-emerald-400", preset.shades[400]);
  root.style.setProperty("--color-emerald-500", preset.shades[500]);
}
