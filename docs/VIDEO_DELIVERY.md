# 视频、遮罩和媒体回执的成组导出

在工作台打开当前项目的「视频导出」。需要保存母版并在浏览器检查成片时，选择「导出母版与播放版」。只需要播放文件时，选择 MP4。导出会更新当前项目根目录下对应格式的固定文件名，保留上一批文件的副本。

## 格式与空间

每种扩展名对应 `result.<扩展名>` 和 `result_mask.<扩展名>`。每个视频都有同名追加 `.media.json` 的回执。遮罩始终无音频。原视频没有音轨时，成片也不添加音轨。

| 命令行模式 | 文件 | 编码与用途 |
| --- | --- | --- |
| `quality` | NUT 和 MP4，共 4 个视频、4 份回执 | 同批生成 RGB 母版和播放版。播放版默认 25 Mbps。 |
| `standard` | MP4，共 2 个视频、2 份回执 | H.264 播放版，成片默认 16 Mbps，音轨转为 AAC。 |
| `lossless` | MP4，共 2 个视频、2 份回执 | H.264 CRF 0，音轨转为 AAC。 |
| `mov-lossless` | MOV，共 2 个视频、2 份回执 | H.264 CRF 0，音轨转为 AAC。 |
| `master` | NUT，共 2 个视频、2 份回执 | FFV1 RGB。完整且时间原点允许的音轨直接复制，需要裁切或处理负起始时间时改用 PCM。 |
| `avi` | AVI，共 2 个视频、2 份回执 | FFV1 RGB，音轨转为 PCM。适合支持 FFV1 的播放器或后期工具。 |

MP4 和 MOV 遮罩使用 CRF 0。CRF 0 保证 YUV 编码域无损，RGB 转 YUV420p 时仍可能发生变化。FFV1 母版和 AVI 逐帧回读比对输入图像解码后的 RGB24，无法据此证明原视频色彩还原准确或人脸视觉质量。浏览器预览优先用标准 MP4。

**AVI 和 NUT 往往比 H.264 更占空间。** 工作区同一磁盘需容纳新文件、编码临时文件和旧文件副本。每次提交都会保留独立的回滚目录。AVI 没有目标码率设置。AVI 使用固定时基表示原始时间戳之间的间隔。原时间戳或末帧时长无法精确表示、音频样本时序不符时，导出会停止。建议改用 NUT 或 MP4。缺少末帧时长时，回执的 `finalDurationPolicy` 标明推断方法，包括 AVI 的最短帧间隔推断。

## 导出前检查

- 项目根目录中应有与提帧时一致的 `data_dst.*` 参考视频，避免放入多个同名不同扩展名的候选文件。原帧在 `data_dst/`，合成帧和遮罩分别在 `data_dst/merged/`、`data_dst/merged_mask/`。
- 三路帧按文件名中的数字自然排序，以不含扩展名的标识配对。原帧可以是 JPG，正式合成输出为 PNG。分段前缀参与配对。缺帧、标识错位、重复编号及倒序会被拒绝。
- 保留原帧目录的 `frames.timeline.json`。有清单时核对原视频和原帧散列、源帧索引、整数 PTS 和时间基，保留合法时间间隔。无时间清单的旧项目需要连续从 1 编号，且帧数等于参考视频解码帧数。
- 正式合成会写入 `merged/merge.audit.json`。若已有回执，必须完整、状态为 `complete`，三路帧散列及时间记录都要匹配。旧项目缺失回执时，仍逐帧检查配对并标记 `sequenceVerification.provenance = unverified`。损坏或失败的回执会阻止发布。不要靠删除回执绕过错误。

## 命令行

在仓库根目录的 PowerShell 执行。输入当前项目根目录的完整路径，确认对应项目后再导出。不要与同一项目的 WebUI 导出、角色分配或其他写入操作同时执行。

```powershell
$project = Read-Host '项目根目录完整路径'
$python = '.\.venv\Scripts\python.exe'
$main = '.\_internal\DeepFaceLab\main.py'
& $python -B $main videoed deliver --workspace $project --mode quality
```

将 `quality` 换成上表的模式即可切换格式。`standard` 和 `quality` 可追加 `--bitrate 20` 等 1–200 Mbps 整数，仅影响播放版。成组 AVI 会拒绝目标码率。旧命令 `videoed video-from-sequence` 仍可指定单个输出路径，输出 AVI 时用 `--lossless` 选择 FFV1 RGB 和 PCM。单文件命令只更新一个视频及其回执。需要成片和遮罩同步更新时请用 `deliver`。

## 校验与恢复

导出先在项目目录同卷暂存，核对每个视频的帧数、PTS、音轨及回执。FFV1 还核对 RGB、音频散列和解码时序。发布前再次核对三路图片及参考视频。每份回执的 `delivery.id` 标识该批次，`delivery.videos` 列出成员，`delivery.referenceSha256` 标识参考视频。复制整组时请核对这些字段、`sequenceVerification.sequenceSha256` 和每个文件的 `verification.outputSha256`。单独重导 MP4 后，既有 NUT 可属于更早批次。

1. **编码或校验失败。** 尚未开始替换时旧成片保持原样。检查合成回执、源视频、空间和文件占用，修正后重新导出。
2. **替换失败或进程退出。** 提交前会写入 `.video-export-backup-<批次 ID>/delivery.json` 和旧文件副本。根目录的 `.video-delivery-pending.json` 表示整批提交尚未完成。普通替换错误会立即尝试回滚。中断后 WebUI 暂停提供成片和媒体回执，并阻止会迁移这些文件的目标角色分配和恢复。原输入可用时，在「视频导出」重新执行同一模式，程序先恢复原文件再重新编码。
3. **只恢复旧批次。** 即使原素材缺失，也可在确认没有导出进程后直接使用下列命令。它只处理待完成的日志，可重复执行。提交前存在的文件按备份散列还原，原先不存在的文件仅在内容仍等于本次新文件时移除。没有待处理日志时保持现状。

   ```powershell
   $project = Read-Host '待恢复的项目根目录完整路径'
   & .\.venv\Scripts\python.exe -B .\_internal\DeepFaceLab\main.py videoed recover-delivery --workspace $project
   ```

4. **外部修改、备份缺失或磁盘故障。** 若现有内容既不匹配旧散列也不匹配新散列，或回滚副本损坏，程序保留日志并停止。先保全项目、日志和回滚副本，关闭占用文件的程序或释放足够空间。对照 `delivery.json` 里的 `old` 和 `new` 分别核对 SHA-256。存在其他来源的改动时，先单独保存并确认应保留哪一版。不要直接删除日志或用单个同名文件覆盖。
5. **已完成导出后取回历史文件。** `recover-delivery` 不会撤销已成功提交的导出。可将对应回滚目录中 `old` 列出的全部成员复制到单独目录，核对散列后使用。此前只有部分文件时，副本也只含当时存在的文件。

操作系统在进程退出后释放文件锁。`.video-delivery.lock` 留在磁盘属于正常情况。多文件通过逐个替换和日志实现可恢复提交，磁盘浏览器和第三方程序不会自动遵守日志。等待任务完成且待处理日志消失后再从目录复制成片。硬中断可能留下隐藏暂存目录。未验证磁盘物理损坏、突然断电后的文件系统持久性或外部进程并发改写。

## 隔离验证记录

2026-12-12 使用项目内 Python、Node、FFmpeg 和临时生成的测试图案与音频，未读取实际项目素材或运行训练。

- Python 三组测试合计 98 项通过，覆盖三路序列、时间与音频校验、六种模式的 Node 到 Python 调用和完整解码。在 4 文件和 8 文件两种提交中，对日志及每个目标的替换分别注入失败，并在真实替换后令子进程直接退出。下一进程恢复原文件及原本缺失的状态。包括回滚再次中断、日志篡改、外部修改和旧单文件入口保护。
- Node 两组测试合计 19 项通过，覆盖页面读取、预检、待恢复时禁止下载，以及目标角色分配和恢复时保留视频与回执。Windows 下曾出现 libuv 时钟断言，复测将临时测试进程限制在一个逻辑处理器。
- 浏览器短片为 320 × 180、24 fps、48 帧。修正 MP4 末帧时长后，成片和遮罩均在 2 秒播放结束。浏览器报告成片丢弃 1 个渲染帧、遮罩 0 个。项目 FFmpeg 完整解码两份 NUT 和两份 MP4，每份 48 帧，最大帧时间误差约 0.333 微秒，两个 MP4 的结尾误差均为零。该样例未覆盖所有浏览器、长片或真实项目画质。

在仓库根目录另开一个临时 PowerShell 窗口复测。测试夹具自行创建独立临时目录。结束后关闭该窗口，以免测试环境变量影响后续 GPU 任务。

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONPATH = (Resolve-Path .\_internal\DeepFaceLab).Path
& .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider `
  _internal/DeepFaceLab/tests/test_video_delivery.py `
  _internal/DeepFaceLab/tests/test_merge_sequence.py `
  _internal/DeepFaceLab/tests/test_media_timeline.py
& .\_internal\node\bin\node.exe --test --test-concurrency=1 `
  webui/tests/role-assignment-recovery.test.mjs webui/tests/workspace-image-stats.test.mjs
```
