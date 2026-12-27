import { useEffect, useRef, useState } from "react";
import { runtimeApi } from "./api.js";

// Read the server's authoritative revision before allowing each change.
// A failed write could have landed. Require a fresh read, never auto-toggle.
export function useReviewMarks(scope) {
  const key = scope ? JSON.stringify(scope) : null;
  const [state,setState] = useState(null);
  const sequence = useRef(0);
  const current = state?.key === key ? state : null;
  useEffect(() => {
    const id = ++sequence.current;
    if (!key) return;
    setState(null);
    void runtimeApi.reviewProgress(JSON.parse(key)).then(result => {
      if (sequence.current === id) setState({key,...result});
    }).catch(error => {
      if (sequence.current === id) setState({key,error});
    });
    return () => { sequence.current++; };
  },[key]);
  const disabled = !current || current.busy || !!current.error;
  const toggle = async mark => {
    if (disabled) return;
    const id = ++sequence.current;
    setState({...current,busy:true});
    try {
      const result = await runtimeApi.reviewProgress(scope,{
        revision:current.revision, mark, checked:!current.rows.includes(mark),
      });
      if (sequence.current === id) setState({key,...result});
    } catch (error) {
      if (sequence.current === id) setState({...current,error});
    }
  };
  return { marks:current?.rows ?? [], disabled, toggle, error:current?.error };
}
