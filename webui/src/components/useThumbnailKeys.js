import { useCallback, useLayoutEffect, useRef } from "react";

// Keep the intended absolute position while a frame or page is still pending.
// Only the final target for a paint should cause a React render and focus move.
export function useThumbnailKeys({ grid, position, total, pageSize, loading, disabled, readError, seek, side, mode }) {
  const target = useRef(null);
  const frame = useRef(null);
  const latest = useRef(null);
  const cancel = useCallback(() => {
    if (frame.current != null) cancelAnimationFrame(frame.current);
    frame.current = null;
    target.current = null;
  }, []);
  const schedule = useCallback(() => {
    if (frame.current != null || latest.current.loading) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = null;
      const current = latest.current;
      if (current.loading) return;
      if (!grid.current?.contains(document.activeElement) || current.disabled
          || target.current === current.position || !target.current) {
        target.current = null;
        return;
      }
      void current.seek(target.current, true);
    });
  }, [grid]);
  useLayoutEffect(() => cancel, [cancel, side, mode]);
  useLayoutEffect(() => {
    latest.current = { position, loading, disabled, seek };
    if (disabled || !position || target.current > total) cancel();
  });
  useLayoutEffect(() => {
    if (readError) { cancel(); return; }
    if (!loading && target.current != null) {
      if (position === target.current) cancel();
      else schedule();
    }
  }, [position, loading, readError, schedule, cancel]);

  const onKeyDown = event => {
    if (disabled || event.altKey || event.metaKey || event.ctrlKey || event.shiftKey || !position) return;
    const from = target.current ?? position;
    const step = { ArrowLeft:-1, ArrowRight:1, Home:1 - from, End:total - from,
      PageUp:-pageSize, PageDown:pageSize }[event.key];
    const vertical = event.key === "ArrowUp" || event.key === "ArrowDown";
    if (step == null && !vertical) return;
    event.preventDefault();
    if (loading && target.current == null) return;
    const delta = vertical ? getComputedStyle(event.currentTarget).gridTemplateColumns.split(" ").length
      * (event.key === "ArrowUp" ? -1 : 1) : step;
    const next = Math.min(total, Math.max(1, from + delta));
    if (next === from) return;
    const direct = target.current == null && !event.key.startsWith("Arrow");
    target.current = next;
    // Start a deliberate page jump now. Repeats while loading still accumulate.
    if (direct) void seek(next, true);
    else schedule();
  };
  return { onKeyDown, onPointerDownCapture:cancel };
}
