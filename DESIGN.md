---
name: google-m3-expressive-agent-control-tower
version: 3.1.0
default_theme: light
date: 2026-12-27
design_system: Material 3 Expressive (Compose M3 1.5.0+ / Material Web)
typography:
  brand: "Google Sans Flex"
  mono: "Google Sans Mono, ui-monospace, SFMono-Regular, monospace"
  scale:
    display_large: { size: "36px", weight: 500, tracking: "-0.02em", line_height: "44px" }
    headline_medium: { size: "22px", weight: 500, tracking: "-0.01em", line_height: "28px" }
    title_medium: { size: "15px", weight: 600, tracking: "0em", line_height: "22px" }
    body_medium: { size: "13px", weight: 400, tracking: "0.01em", line_height: "20px" }
    label_small: { size: "11px", weight: 600, tracking: "0.04em", line_height: "16px" }
color_tokens:
  seed: "#1A73E8"
  dark:
    surface: "#0E1117"
    surface_container_low: "#151922"
    surface_container: "#1B212E"
    surface_container_high: "#232B3B"
    primary: "#A8C7FA"
    on_primary: "#062E6F"
    primary_container: "#0842A0"
    secondary: "#C2E7FF"
    tertiary: "#D3E3FD"
    error: "#F2B8B5"
    error_container: "#8C1D18"
    success: "#81C995"
    warning: "#FDD663"
    outline_variant: "#374151"
  light:
    surface: "#F8FAFD"
    surface_container_low: "#F0F4F9"
    surface_container: "#E9EEF6"
    surface_container_high: "#DDE3EA"
    primary: "#0B57D0"
    on_primary: "#FFFFFF"
    primary_container: "#D3E3FD"
    error: "#B3261E"
    success: "#146C2E"
    warning: "#9A6700"
    outline_variant: "#C4C7C5"
shape_tokens:
  corner_extra_small: "6px"
  corner_small: "10px"
  corner_medium: "16px"
  corner_large: "24px"
  corner_full: "9999px"
motion_tokens:
  spring_expressive_spatial: "cubic-bezier(0.38, 1.21, 0.22, 1.00)"
  spring_expressive_effects: "cubic-bezier(0.20, 0.00, 0.00, 1.00)"
  duration_short: "160ms"
  duration_medium: "320ms"
  reduced_motion: "respect prefers-reduced-motion & explicit UI toggle"
accessibility:
  wcag_target: "WCAG 2.2 AA"
  min_contrast_normal: "4.5:1"
  focus_ring: "2px solid var(--md-sys-color-primary) with 2px offset"
---

# DESIGN.md — Material 3 Expressive Agentic Control Tower

## Design Rationale
1. **Tonal Surface Hierarchy over Heavy Borders**: Uses Material 3 Expressive `surface-container-low` → `surface-container` → `surface-container-high` steps rather than harsh 1px gridlines, reducing visual fatigue for operators monitoring dense telemetry.
2. **Expressive Shape Morphing & Floating Toolbars**: Action pills and floating toolbars morph corner radii (`24px` → `12px`) on active/selected states to communicate agent state without noisy badges.
3. **Wavy Progress & Luminous AI-Era Accents**: Reserved strictly for active AI inference, Model Armor scanning, and real-time streaming (never decorative).
4. **Role-Adaptive Progressive Disclosure**: `Operator`, `Auditor`, `Analyst`, `Executive`, and `Admin` roles dynamically surface the highest-signal panels while keeping raw cryptographic traces and `skills.md` diffs one click away.
