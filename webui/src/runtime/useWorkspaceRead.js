import { useCallback, useEffect, useRef, useState } from "react";

// Keep the last good inventory visible, and ignore requests superseded by a
// refresh after a mutation or by a newer snapshot from another view.
export function useWorkspaceRead(load) {
  const [state, setState] = useState({ data: null, loading: false, error: null });
  const generation = useRef(0);
  const loader = useRef(load);
  loader.current = load;
  useEffect(() => () => { generation.current += 1; }, []);
  const accept = useCallback(data => {
    generation.current += 1;
    setState({ data, loading: false, error: null });
  }, []);
  const refresh = useCallback(async () => {
    const request = ++generation.current;
    setState(current => ({ ...current, loading: true, error: null }));
    try {
      const data = await loader.current();
      if (request !== generation.current) return false;
      setState({ data, loading: false, error: null });
      return true;
    } catch (error) {
      if (request === generation.current) setState(current => ({ ...current, loading: false, error }));
      return false;
    }
  }, []);
  return { ...state, refresh, accept };
}
