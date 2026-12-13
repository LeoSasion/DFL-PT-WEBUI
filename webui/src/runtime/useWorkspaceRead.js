import { useCallback, useEffect, useRef, useState } from "react";

// Keep the last good inventory visible, and ignore requests superseded by a
// refresh after a mutation or by a newer snapshot from another view.
export function useWorkspaceRead(load, revision) {
  const [state, setState] = useState({ data: null, loading: false, error: null });
  const generation = useRef(0);
  const loader = useRef(load);
  loader.current = load;
  const latest = useRef(revision);
  latest.current = revision;
  useEffect(() => () => { generation.current += 1; }, []);
  const accept = useCallback(data => {
    if (revision !== latest.current) return;
    generation.current += 1;
    setState({ data, revision, loading: false, error: null });
  }, [revision]);
  const refresh = useCallback(async () => {
    const requestedRevision = latest.current;
    const request = ++generation.current;
    setState(current => ({ ...current, loading: true, error: null }));
    try {
      const data = await loader.current();
      if (request !== generation.current) return false;
      setState({ data, revision: requestedRevision, loading: false, error: null });
      return true;
    } catch (error) {
      if (request === generation.current) setState(current => ({ ...current, loading: false, error }));
      return false;
    }
  }, []);
  // A job can finish one render before its refresh effect starts. The last
  // good snapshot remains visible but cannot decide creation vs resume.
  const current = state.revision === revision && !state.loading && !state.error;
  return { ...state, current, refresh, accept };
}
