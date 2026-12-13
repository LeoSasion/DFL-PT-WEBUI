# 训练历史检查与恢复

以下命令从项目根目录执行。演练时使用独立的测试模型目录。示例变量 `$model` 指向一个已停止的独立副本，包含 `me.pt` 或 `tae.pt` 其中之一。恢复操作只在明确选定的副本中进行，先保留可独立恢复的原件和所需基础权重。

## 只读核查

```powershell
$model = '.runtime\recovery-drill\model'
.\.venv\Scripts\python.exe -B tools\training-history-audit.py --model $model
```

默认仅输出 JSON。以检查点的 `checkpoint_iteration` 为准。`records` 是完整记录条数，`last_iteration` 是最后一条已解析记录的步数。检查只核对历史的结构、顺序、覆盖和元数据匹配。损失数值和预测需单独验收。

| 结果 | 处理 |
|---|---|
| `aligned` | 日志覆盖已保存步。只有 `metadata_matches=true` 才以退出码 0 结束。 |
| `tail` | 已保存步之后存在额外完整记录或半行。正常续训先封存原始日志，再提交与已保存步一致的连续部分。 |
| `review` | 存在回退。检查 `rewinds` 中每一处的行号和前后步数，再逐段核对 `retained_lines`。行号从 1 开始，两端都保留。建议方案在每次回退时优先使用后写入的分支，只有最新分支已到达检查点才提供。 |
| `conflict` | 记录有缺口、类型不符、历史落后、分支未追平或文件发生变化。保留文件，检查 `issue` 和 `issue_line`，从一致的检查点和对应历史恢复。 |
| `absent` | 没有日志。老档允许从已保存步的下一步开始记录。已声明历史起点且应有记录的新档若缺文件，会停止续训。 |

退出码 2 表示需核查，1 表示读取或执行失败。检查点与元数据不一致时，先查明保存是否被中断。禁止仅修改步数、补造记录或用日志行数推算优化器进度。只读检查不会替代模型载入和采样状态检查。

## 已审阅分支的显式恢复

只在核对分支和独立副本之后执行。使用刚才逐段审阅的报告中记录的 `sha256` 和 `checkpoint_iteration`，不要用脚本自动批准新报告。工具获取模型写锁，重新核对检查点步数、元数据和日志摘要。输入发生变化或为 `conflict` 时拒绝执行。

```powershell
$reviewedHash = Read-Host '已审阅的日志 SHA-256'
$reviewedStep = Read-Host '已核对的检查点步数'
.\.venv\Scripts\python.exe -B tools\training-history-audit.py --model $model --apply-reviewed-sha256 $reviewedHash --saved-iteration $reviewedStep
```

该操作改写活动日志。原始记录保存在同目录的 `loss-history-before-*.jsonl`，输出中的 `original_history` 给出具体文件名。需要可容纳一份完整原日志和一份暂存日志的空闲空间。发布前会校验暂存内容和原文件。恢复后核对只读报告与已归档文件，切勿把旧分支追加回活动日志。

## TAEQI2.1 保存与恢复点

在训练配置的“数据与运行计划”选择按分钟或按迭代定期保存，两项都留空时仍每小时保存。默认每次周期保存均生成自动恢复点。可以单独指定自动备份的迭代间隔，届时会先保存主检查点。保留代数为 2–32，默认 3，手动备份单独保留。检查点保存成功后，自动备份失败会在状态面板告警，主检查点仍有效。只有收到与本次关闭请求和检查点相符的成功确认、进程正常退出后，才能确认安全停止。

训练停止后，在工作区的模型列表进入“查看模型恢复点”。选择要恢复的步数，核对模型族、名称和时间。命令行也支持列出和恢复明确选择的一代。

```powershell
.\.venv\Scripts\python.exe -B _internal\DeepFaceLab\tae.py list-backups --model $model
$backupId = Read-Host '已核对的完整恢复点 ID'
.\.venv\Scripts\python.exe -B _internal\DeepFaceLab\tae.py restore-backup --model $model --backup-id $backupId
```

ME 使用 `me.py` 的同名子命令。两族的检查点和恢复点不能混用。TAE 预训练恢复点包含数据清单和回执，原始素材和冻结编码器权重仍需另存，恢复时按指纹校验。当前状态会先备份，主文件损坏时尽可能原样保存在 `backups/unsafe`。保存这些字节并不保证损坏的模型可继续训练。

若存在 `.me-restore.json` 或 `.tae-restore.json`，保留恢复日志与备份目录，重新执行同一恢复命令。程序会先检查并回滚未完成的替换，再重试。若目标文件被外部改动，停止写入并保留现场。主检查点和元数据同时缺失时，普通模型列表可能不显示该模型，可按已知模型目录使用命令行。失联任务须确认原进程已退出，切勿凭单个 PID 强制结束进程或删除写锁。
