# TAEQI2.1 停训评测

用同一批对齐样本检查两个检查点的重建、换脸输出和遮罩。评测使用推理模式，持有模型目录外的写保护锁，不恢复优化器或采样器，不写入模型。预训练按来源分组留出，无法据此断言身份独立或泛化质量。

## 留存已评测版本

「标为本组最佳」只在本机浏览器记住比较偏好。要保留可恢复的权重，请在停止任务后进入「质量诊断」，检查模型名、步数、固定清单和 SHA-256，选择「保留此评测版本」并确认。该操作占用额外空间，手动恢复点独立于自动轮换。底模始终只读。

服务从项目内已校验的快照和评测回执取得权重摘要，在写锁内寻找完全匹配的当前检查点或现存备份，连同对应历史和附属文件一同校验。步数相同但摘要不同的权重无法替代。只剩评测图片或评分时无法重新生成原权重。同一快照重复请求会核对已保存的手动恢复点并返回原编号。

在「素材管理 → 模型 → 查看模型恢复点」找到标注为「评测留存」的快照编号，核对步数后选择「恢复」。恢复前会先保留现有检查点。若上次保存尚未完成，先按[中断恢复说明](TRAINING_RECOVERY.md)处理。

## 固定样本

在仓库根目录执行 PowerShell 命令。将占位符替换为已停止的 TAE 模型目录、两套独立对齐集和单个模型专用输出目录。输出目录与各输入目录必须分开。输入支持散图、PAK、ZIP，要求人脸类型一致、原生分辨率足够，固定 SRC 与 DST 不得包含相同文件内容。

~~~powershell
$py = '.venv/Scripts/python.exe'
$entry = '_internal/DeepFaceLab/tae.py'
$model = '<包含 tae.pt 和 metadata.json 的模型目录>'
$root = '<独立评测目录>/<模型评测键>'
$fixed = @('evaluate', '--model', $model, '--evaluation-root', $root,
    '--src', '<评测 SRC>', '--dst', '<评测 DST>', '--device', 'cpu')
$receipt = & $py $entry @fixed --create-manifest | ConvertFrom-Json
$manifest = Join-Path $root "manifests/$($receipt.manifestId).json"
& $py $entry @fixed --manifest $manifest --checkpoint-sha256 $receipt.checkpointSha256
~~~

第二条评测命令重放原检查点。评测后续迭代时保留同一清单，改传新检查点的已知 SHA-256 或省略该选项。基础权重移动后可显式指定 --vae-weights，加载仍校验固定权重和实现摘要。--timeout-seconds 默认 120、范围 1–3600，限制逐样本推理与写图阶段。数据清点与哈希复核另计，打包素材按完整归档计算指纹。

## 预训练留出

选择预训练模型，使用新的输出目录。评测只从记录为 validation 的样本中按姿态选取固定成员。它会检查两个采样器与预训练回执的指纹、分组规则、重复记录、数量及留出图像摘要。旧回执缺少清单摘要时，评测会把本次读取到的清单摘要固定在新评测清单中。

~~~powershell
& $py $entry evaluate --model '<预训练模型目录>' --evaluation-root '<该模型的评测目录>' --pretraining-holdout --create-manifest
~~~

默认使用检查点记录的预训练池，迁移后可加 --pool 指定新位置。复评时改传 --manifest。两侧复用相同留出面孔，分别检查 SRC 和 DST 分支，覆盖度应按单侧理解。换脸分支的清晰度和遮罩只说明这一组输入上的数值表现，不能代替身份相似度或真人观感审核。

## 回执与比较

命令输出一行 JSON，包含 modelKey、manifestId、snapshotId、iteration、checkpointSha256。Web 任务还可用 --result-file 指定任务目录内未占用的 JSON 文件。模型键按 Web 的 createTrainingModelKey(name, 'TAE') 生成，传 --model-key 时要求完全相符。索引由 Web 端登记。

- manifests 下的清单按内容生成 24 位十六进制 ID。每侧最多 180 张，沿用姿态分箱、来源去重及清晰度排序。换图、改变分组清单或替换打包元数据后须重新核对。
- snapshots 下的每个完整快照包含 summary.json、逐样本 WebP 及 attestation.json。发布前重新核对模型、素材和清单。推理失败时可保留已创建的固定清单以便重试，未完成的快照不发布。
- summary.evaluation 分列重建误差及清晰度、换脸清晰度、三路遮罩 Dice、各姿态格样本数和覆盖度。maskedMse 与 eyesMouthMse 越低表示对应区域重建误差越小。清晰度比值通过拉普拉斯方差估计，过锐与噪声也会提高比值。遮罩 Dice 衡量与对齐样本参考遮罩的重叠。
- 仅在同一 TAE 模型、清单、推理签名及指标版本下比较。核对 comparisonKey 一致，排除双方 nonComparableMetrics 列出的项目。缺失值保留为空。身份独立性字段始终为 false。旧 ME 快照不得混入。
- 为兼容现有协议，快照和网络权重摘要沿用历史 ME 哈希前缀。模型族由清单与 modelSignature.modelClass 绑定。摘要验证证明内容一致性，不能代替外部可信检查点 SHA-256。

隔离回归见 tools/tests/test_tae_evaluation.py，使用 TinyFrozenVAE 和合成 DFL 对齐样本，不提供真实人脸质量、原生硬件或训练效果结论。
