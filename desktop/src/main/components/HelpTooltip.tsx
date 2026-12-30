import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { createPortal } from "react-dom";
import { HelpCircle } from "lucide-react";

interface HelpTooltipProps {
  title?: string;
  content: ReactNode;
  ariaLabel?: string;
  side?: "top" | "bottom" | "left" | "right";
  className?: string;
  maxWidth?: number;
}

/**
 * Compact `?` help badge with a portal-rendered, viewport-clamped hover/focus popover.
 * Never gets clipped by parent overflow:hidden or scroll containers.
 */
export default function HelpTooltip({
  title,
  content,
  ariaLabel,
  side = "top",
  className = "",
  maxWidth = 270,
}: HelpTooltipProps) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; placement: "top" | "bottom" | "left" | "right" } | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const show = useCallback(() => {
    clearCloseTimer();
    setOpen(true);
  }, [clearCloseTimer]);

  const scheduleHide = useCallback(() => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => setOpen(false), 120);
  }, [clearCloseTimer]);

  useEffect(() => () => clearCloseTimer(), [clearCloseTimer]);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    const pop = popoverRef.current;
    if (!trigger || !pop) return;

    const rect = trigger.getBoundingClientRect();
    const popRect = pop.getBoundingClientRect();
    const gap = 8;
    const margin = 10;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    let placement: "top" | "bottom" | "left" | "right" = side;

    if (placement === "top" && rect.top - popRect.height - gap < margin) {
      placement = "bottom";
    } else if (placement === "bottom" && rect.bottom + popRect.height + gap > vh - margin) {
      placement = "top";
    } else if (placement === "left" && rect.left - popRect.width - gap < margin) {
      placement = "right";
    } else if (placement === "right" && rect.right + popRect.width + gap > vw - margin) {
      placement = "left";
    }

    let top = 0;
    let left = 0;

    if (placement === "top") {
      top = rect.top - popRect.height - gap;
      left = rect.left + rect.width / 2 - popRect.width / 2;
    } else if (placement === "bottom") {
      top = rect.bottom + gap;
      left = rect.left + rect.width / 2 - popRect.width / 2;
    } else if (placement === "left") {
      top = rect.top + rect.height / 2 - popRect.height / 2;
      left = rect.left - popRect.width - gap;
    } else {
      top = rect.top + rect.height / 2 - popRect.height / 2;
      left = rect.right + gap;
    }

    // Clamp cleanly inside viewport
    top = Math.max(margin, Math.min(vh - popRect.height - margin, top));
    left = Math.max(margin, Math.min(vw - popRect.width - margin, left));

    setCoords({ top, left, placement });
  }, [side]);

  useLayoutEffect(() => {
    if (!open) {
      setCoords(null);
      return;
    }
    updatePosition();
    const onScrollOrResize = () => updatePosition();
    window.addEventListener("scroll", onScrollOrResize, true);
    window.addEventListener("resize", onScrollOrResize);
    return () => {
      window.removeEventListener("scroll", onScrollOrResize, true);
      window.removeEventListener("resize", onScrollOrResize);
    };
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        triggerRef.current &&
        !triggerRef.current.contains(target) &&
        popoverRef.current &&
        !popoverRef.current.contains(target)
      ) {
        setOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousedown", onPointerDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousedown", onPointerDown);
    };
  }, [open]);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        aria-label={ariaLabel || title || "Help"}
        onMouseEnter={show}
        onMouseLeave={scheduleHide}
        onFocus={show}
        onBlur={scheduleHide}
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        className={`inline-flex items-center justify-center align-middle rounded-full text-zinc-500 hover:text-zinc-200 focus:text-zinc-200 focus:outline-none transition-colors shrink-0 cursor-help ${className}`}
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>

      {open &&
        createPortal(
          <div
            ref={popoverRef}
            role="tooltip"
            onMouseEnter={show}
            onMouseLeave={scheduleHide}
            style={{
              top: coords ? `${coords.top}px` : "-9999px",
              left: coords ? `${coords.left}px` : "-9999px",
              maxWidth: `min(${maxWidth}px, calc(100vw - 20px))`,
              opacity: coords ? 1 : 0,
            }}
            className="fixed z-[100] rounded-xl bg-[#151a26]/98 border border-white/15 shadow-2xl px-3 py-2.5 text-[11px] leading-relaxed text-zinc-200 backdrop-blur-md transition-opacity duration-100 pointer-events-auto"
          >
            {title && (
              <div className="font-semibold text-zinc-100 mb-1 tracking-tight">
                {title}
              </div>
            )}
            <div className="text-zinc-300 space-y-1">{content}</div>
          </div>,
          document.body
        )}
    </>
  );
}
