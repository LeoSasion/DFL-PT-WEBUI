# 万条任务历史与成片留存实测

2026-12-27 · Windows · 生产版 WebUI · [逐轮数据](history-delivery-20261227.json)

使用临时项目、合成任务和生成的视频。没有启动训练，没有使用正式工作区或百万步母模型。旧版来自本次开发前封存的源码快照，保留了当时工作树中已有的改动。每轮独立构建、启动服务和浏览器，先旧后新、先新后旧交替各两轮。表内为四轮中位数。测试机器的后台负载有波动，单轮数据保存在附件里。

## 任务历史

载入 10,000 条成功任务，按完整编号查找最早的任务后清空搜索。每页 10 条，预热 12 页，连续翻 10 组各 12 页。每页验证首条编号和页脚范围，每组等两次动画帧。再在页面内每帧翻一页，测 120 次点击到首行完成布局的同步耗时。最后关闭队列。

| 指标 | 旧版 | 新版 |
| --- | ---: | ---: |
| 连翻 120 页，含逐页验证 | 1,407.28 ms | 825.23 ms |
| 同期浏览器主线程任务时间 | 854.24 ms | 453.19 ms |
| 单页布局耗时中位数 | 2.10 ms | 0.70 ms |
| 单页布局耗时 P95 | 3.20 ms | 1.15 ms |
| 组末采样 JS 堆峰值 | 19.88 MiB | 15.88 MiB |
| 组末采样 DOM 节点数峰值 | 20,606 | 1,312 |
| 翻过 132 页后强制回收 | 13.18 MiB | 11.33 MiB |
| 翻过 252 页后强制回收 | 13.19 MiB | 11.40 MiB |
| 关闭队列后强制回收 | 11.16 MiB | 11.25 MiB |

四组配对中连翻用时都下降了。浏览器内存是通过 CDP 采样的页面 JS 堆，采样间隙可能有更高的瞬时值。节点数包含等待回收的节点。关闭队列后的读数增加约 0.09 MiB，此项没有改善。布局耗时不含等待下一帧与屏幕绘制。

清空搜索后首次翻页会释放搜索索引。只有主动翻页时才复用已成功结束的任务行，展开参数仍绑定任务编号。行内有焦点或按住的按钮时不复用。运行中、失败和退出未确认的任务都按编号渲染。测试覆盖参数展开后前后翻页、键盘焦点、中文输入法、搜索最早任务、筛选后终止确认失效。

## 成片留存

[前次报告](WORKSTATION_FLUIDITY_20261227.md)曾记录一次 16 秒未见留存条目。原记录缺少请求轨迹，无法唯一确定那次事件的原因。本轮逐点注入一次故障，确认有五条路径会出现相同现象。旧版超时时，服务端均已生成一个完整副本。下表保留 16 秒原等待上限，每种故障各测一次，耗时包括浏览器自动化等待。

| 注入位置 | 旧版 | 新版 |
| --- | ---: | ---: |
| 服务端已受理，留存响应断开 | 超时 16035 ms | 850 ms |
| 首次进度读取断开 | 超时 16040 ms | 319 ms |
| 首次版本列表读取断开 | 超时 16031 ms | 835 ms |
| 首次列表返回旧数据 | 超时 16020 ms | 838 ms |
| 首次版本列表挂起 | 超时 16023 ms | 4383 ms |
| 服务端已受理，提交响应挂起 | 未做旧版对照 | 10062 ms |

每次均只提交一次检查、一次留存，新版逐一核对保存编号与请求编号相同，磁盘只有一套完整副本。正常样本和双音轨样本都通过，后者仍能识别第二条音轨过短。故障表采用浏览器自动化计时，不能直接与下表的页面显示耗时比较。附件中 events 的三列为相对毫秒、路径和动作或响应状态，编号已省略。

### 正常留存

合成短片经本机 FFmpeg 实际导出 NUT、MP4 和各自的遮罩，再连同四份导出记录整套保留。以下每一项都来自四轮配对，输入为无音轨的合成样片。

| 指标 | 旧版 | 新版 |
| --- | ---: | ---: |
| 原生点击到页面出现版本 | 383 ms | 315 ms |
| 后台操作创建到完成 | 294.5 ms | 298 ms |
| 自动化发起点击到定位器返回 | 837.5 ms | 832.5 ms |
| 页面 JS 堆采样峰值 | 6.555 MiB | 6.775 MiB |
| 完成后强制回收 | 6.035 MiB | 6.005 MiB |

首组测试中，自动化定位器的中位等待从 830.5 增至 846 ms。定位器按间隔检查结果，不能直接代表用户看见版本的时间。第二组补测保留了定位器，同时用 MutationObserver 记录按钮原生点击到版本摘要出现的时间，另读服务端操作时间戳。上表采用第二组结果，JS 堆每 50 ms 采样。四轮页面响应均提早，后台核对、写入与提交所需时间基本持平。留存期间堆峰值多了 0.22 MiB。该测试不代表长视频复制速度。

### 恢复机制

- 提交响应丢失或超时，按当前项目、操作类型和请求编号查一次后台记录。无匹配时保留待核对状态。不会自动再发留存请求。
- 留存专用的首次进度读取最多等待 750 ms，多个窗口共享一次等待。操作较长时继续正常查询进度，普通查询和取消不等待。首次进度读取发生可重试错误时补查一次。
- 提交成功后用预期副本编号核对版本列表。读取断开、挂起、缺失目标或目标仍待处理时补读一次，单次读取最多 4 秒。仍无法确认时提示人工检查，保留「检查进度」入口。文件校验、断点计划、原子提交和取消规则保持不变。

## 验收范围

生产构建、国际化检查和构建来源校验通过。58 项定向测试、13 项媒体界面测试通过。另有 11 次隔离浏览器运行，覆盖万条历史、终端、交付恢复、普通和双音轨留存、六次注入故障。恢复用例验证同编号续办、重复提交拦截、旧批次 8 件逐字节一致且当前输出不变，并拒绝跨项目和混合批次。

## 复测方法

在仓库根目录用 PowerShell 运行。基线名指向本机已有的开发前快照。另做新对照时，在改动前先用新的基线名执行一次 `--capture`，之后针对同一名称运行对照。不要用改动后的源码替换原基线。

```powershell
$node = ".\_internal\node\bin\node.exe"
$env:DFLSN_TEST_PYTHON = (Resolve-Path .venv\Scripts\python.exe).Path
& $env:DFLSN_TEST_PYTHON -B tools/benchmark-recovery.py --baseline history27-before --cases history retention --rounds 4 --sample-memory
& $node tools/dist-provenance.mjs ensure
& $node webui/tests/run-isolated.mjs --only desk-review runtime-operation-client runtime-observation operation-manager delivery-center
& $node --test webui/tests/media-review.browser.mjs
foreach ($test in "workstation-next","terminal","delivery-recovery","video-guards") {
  & $node webui/tests/run-isolated.mjs "--$test" --no-guide
  if ($LASTEXITCODE) { throw $test }
}
$prior = $env:DFL_TEST_DELIVERY_FAULT
$audio = $env:DFL_TEST_DUAL_AUDIO
try {
  foreach ($fault in "lost","progress","versions","stale","stall","stuckpost","dual") {
    $env:DFL_TEST_DELIVERY_FAULT = if ($fault -ne "dual") { $fault } else { "" }
    $env:DFL_TEST_DUAL_AUDIO = if ($fault -eq "dual") { "1" } else { "0" }
    & $node webui/tests/run-isolated.mjs --video-guards --no-guide
    if ($LASTEXITCODE) { throw $fault }
  }
} finally {
  $env:DFL_TEST_DELIVERY_FAULT = $prior
  $env:DFL_TEST_DUAL_AUDIO = $audio
}
```

数据附件中 `history` 记录翻页各组，`retention` 记录增加页面计时后的留存对照，`retentionPilot` 保留第一组使用定位器计时的对照，`faults` 记录故障及常规路径的独立验证。各项 `processPeaks` 为整个隔离用例中 Python 与 FFmpeg/FFprobe 子进程的 RSS 采样峰值，包含样本准备和编码，不能单独代表翻页或留存操作的内存占用。
