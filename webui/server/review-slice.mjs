import { createHash } from "node:crypto";

export const reviewPageSize=30;
const digest=value=>createHash("sha256").update(JSON.stringify(value)).digest("hex");

// Sealed blocks can have different sizes (especially after an upgrade).
// Cache only their ranges and digests plus the endpoints of the pending
// suffix. The journal watcher invalidates the complete index on replacement.
export async function reviewSlice({pages,rows,index,offset,origin,stamp,side,read,chain,blocks}) {
  const key=digest([pages,rows,origin,stamp[side+"Faces"],
    Object.keys(origin?.inputs ?? {}).map(k=>stamp[k])]);
  let summary=index?.review;
  if (!pages.length || !summary || summary.key!==key) {
    blocks ??= await Promise.all(pages.map(read));
    const all=blocks.map(block=>block.rows).flat().concat(rows);
    const pending=chain(all);
    let count=0;
    const ranges=blocks.map((block,i)=>{
      const start=count;
      count+=block.rows.length;
      return {id:pages[i],start,end:count,hash:block.hash};
    });
    summary={key,ranges,count,total:all.length,pendingCount:pending.length,
      pendingFirst:pending[0]?.before,pendingLast:pending.at(-1)};
    if (pages.length && index && index.reviewPages===pages) index.review=summary;
    return {history:all.slice(-20),pending:pending.slice(offset,offset+reviewPageSize),
      pendingCount:pending.length,pendingFirst:summary.pendingFirst,pendingLast:summary.pendingLast};
  }
  const {ranges,count,total,pendingCount,pendingFirst,pendingLast}=summary;
  const loaded=new Map();
  async function slice(start,end) {
    const result=[];
    for (const range of ranges) {
      if (range.end<=start) continue;
      if (range.start>=end) break;
      if (!loaded.has(range.id)) {
        const block=await read(range.id);
        if (block.hash!==range.hash) {
          index.review=null;
          throw new Error("编辑记录异常");
        }
        loaded.set(range.id,block.rows);
      }
      result.push(...loaded.get(range.id).slice(Math.max(0,start-range.start),end-range.start));
    }
    if (end>count) result.push(...rows.slice(Math.max(0,start-count),end-count));
    return result;
  }
  const start=total-pendingCount+offset;
  return {history:await slice(Math.max(0,total-20),total),
    pending:await slice(start,Math.min(start+reviewPageSize,total)),pendingCount,pendingFirst,pendingLast};
}
