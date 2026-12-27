import { useEffect, useRef, useState } from "react";
import { runtimeApi } from "./api.js";
import { cancelOperationAndCheck } from "./operation-cancellation.js";
import { withRequestDeadline } from "./request-deadline.js";
import { activeOperationStates, isOperationRecord } from "../../shared/task-states.mjs";

function isDelivery(row, root) {
  return isOperationRecord(row) && ["delivery-check","delivery-preserve"].includes(row.kind)
    && row.resultTarget?.projectKey === root;
}

// Reconnection only observes the original operation. Never replay a POST in an effect.
export function useDeliveryOperation({ data, deliveryId, copyId, complete }) {
  const [operation,setOperation] = useState(null);
  const [watch,setWatch] = useState(null);
  const [error,setError] = useState("");
  const [cancelling,setCancelling] = useState(false);
  const [known,setKnown] = useState(false);
  const pending = useRef(null), controller = useRef(null), cancelRequest = useRef(null);
  const onComplete = useRef(complete);
  onComplete.current = complete;

  function observe(row) {
    setOperation(row);
    setError("");
    setWatch({ id:row.id, kind:row.kind, requestId:row.resultTarget?.requestId });
  }

  async function reconnect() {
    setKnown(false);
    const records = (await withRequestDeadline(signal => runtimeApi.operations({signal})))
      .filter(row => isDelivery(row,data.root));
    const active = records.find(row => activeOperationStates.has(row.status));
    const recent = pending.current && records.find(row => row.resultTarget.requestId === pending.current.requestId);
    const original=copyId && records.findLast(row=>{
      const target=row.resultTarget;
      return (target.resumeId ?? target.versionId ?? target.requestId)===copyId;
    });
    const row = recent ?? active ?? (deliveryId ? {id:deliveryId} : copyId ? original : records.at(-1));
    if (row) observe(row);
    else { setOperation(null); setError(""); }
    setKnown(true);
  }

  async function submit(route, fields) {
    const key = JSON.stringify({route,fields});
    const requestId = pending.current?.key === key ? pending.current.requestId : crypto.randomUUID();
    pending.current = { key,requestId };
    setKnown(false);
    setError("");
    setOperation(null);
    try {
      const matches = row => isDelivery(row,data.root) && row.resultTarget.requestId === requestId
        && row.kind === "delivery-" + route;
      let row;
      try {
        row = await withRequestDeadline(signal => runtimeApi.desk(route,
          { ...fields, requestId, projectId:data.projectId }, {signal}));
      } catch (err) {
        // The POST may have succeeded. Only read back this exact request,
        // never adopt another window's latest operation or repeat the write.
        if (!err.retryable && err.status !== 200) throw err;
        const records = await withRequestDeadline(signal => runtimeApi.operations({signal}), {timeoutMs:3000})
          .catch(() => null);
        row = Array.isArray(records) && records.find(matches);
        if (!row) throw err;
      }
      if (!matches(row))
        throw new Error("后台操作提交结果未确认，请先检查后台进度。");
      observe(row);
      setKnown(true);
    } catch (err) {
      if (err.status >= 400 && err.status < 500 && ![408,425].includes(err.status)) pending.current = null;
      throw err;
    }
  }

  useEffect(() => {
    if (!watch) return;
    const request = new AbortController();
    controller.current = request;
    const { signal } = request;
    setCancelling(false);
    const follow = async () => {
      let latest;
      try {
        const resume = () => runtimeApi.resumeOperation(watch.id, { signal, requestTimeoutMs:4000, maxConsecutiveErrors:1,
          waitForDelivery:watch.kind === "delivery-preserve",
          onProgress:row => {
            if (signal.aborted || !isDelivery(row,data.root) || row.id !== watch.id ||
                (watch.kind && row.kind !== watch.kind) ||
                (watch.requestId && row.resultTarget.requestId !== watch.requestId)) return;
            latest = row;
            setOperation(row);
          },
        });
        const result = await resume().catch(err => {
          // The initial GET precedes the regular polling retry loop.
          if (signal.aborted || latest || err.code !== "OPERATION_OBSERVATION_LOST" || !err.cause?.retryable) throw err;
          return resume();
        });
        if (signal.aborted) return;
        if (!latest || latest.status !== "succeeded" || !result) throw new Error("操作结果尚未确认，请检查后台进度后再重试。");
        const submitted = !!pending.current && pending.current.requestId === latest.resultTarget.requestId;
        await onComplete.current(latest,result,signal,submitted);
        if (signal.aborted) return;
        if (submitted) pending.current = null;
        setWatch(null);
      } catch (err) {
        if (signal.aborted) return;
        if (latest && ["cancelled","failed","interrupted"].includes(latest.status)) {
          setWatch(null);
          if (latest.status === "interrupted" && pending.current) setKnown(false);
          pending.current = null;
          if (latest.status === "cancelled") { setError(""); return; }
        }
        setError(err.message);
      }
    };
    void follow();
    return () => request.abort();
  }, [watch,data.root]);

  async function cancel() {
    if (cancelRequest.current || !controller.current || !operation?.cancellable) return;
    const {signal} = controller.current;
    cancelRequest.current = operation.id;
    setCancelling(true);
    try {
      await cancelOperationAndCheck(operation.id,{ cancel:runtimeApi.cancelOperation, read:runtimeApi.operation, signal });
      if (!signal.aborted) observe(operation);
    } catch (err) {
      if (!signal.aborted) setError(err.message);
    } finally {
      cancelRequest.current = null;
      if (!signal.aborted) setCancelling(false);
    }
  }
  return { operation, error, reconnect, submit, cancel, cancelling, watching:!!watch,
    retry:() => observe(operation), blocked:!known || Boolean(watch) };
}
