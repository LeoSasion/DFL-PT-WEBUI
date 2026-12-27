// A directory watch can expire while the worker is reading a page. Retry a
// complete read once, with a fresh generation. Never retry a write or a tail.
export async function loadWholePage(read, side, options) {
  try {
    return await read(side, options);
  } catch (error) {
    if (error.code !== "PAGE_CHANGED" || options.generation || options.first) throw error;
    options.signal.throwIfAborted();
    return read(side, options);
  }
}

// A partial page is display-only. Never append to a different directory version.
export async function loadFirstPage(read, side, limit, signal, show) {
  const page = { offset:0, limit, signal };
  try {
    const head = await read(side, { ...page, first:true });
    signal.throwIfAborted();
    const size = head.items.length;
    const expected = Math.min(head.total, limit);
    if (size === expected) return head;
    if (head.generation && size && size < expected) {
      show({ ...head, pending:true });
      signal.throwIfAborted();
      const tail = await read(side, { offset:size, limit:limit-size, generation:head.generation, signal });
      signal.throwIfAborted();
      if (tail.generation === head.generation && tail.side === side && tail.offset === size
          && tail.total === head.total && tail.items.length + size === expected) {
        return { ...head, limit, items:head.items.concat(tail.items) };
      }
    }
  } catch (error) {
    if (error.code !== "PAGE_CHANGED") throw error;
  }
  // One bounded fallback, including when a writer has suspended directory watches.
  signal.throwIfAborted();
  return read(side, page);
}
