# ME 实测记录 · 2026-12-12

[返回图文教程](README.md) · [输入及输出视频](media/) · [本次修复的源码](https://github.com/LeoSasion/DFL-PT-WEBUI/commit/e535bb7ec5e4ab731c1dd48ae7b09b7f41f2d77b)

在 Windows 上使用独立项目、Chrome、项目内的 PyTorch 和 FFmpeg。基于公开仓库的 [a569168](https://github.com/LeoSasion/DFL-PT-WEBUI/commit/a569168b4dde2c47a86eecae68f5ae0a5e13eb10) 边录制边修复。这里记录的是开发版实测，未更新安装器、固定来源、版本号或正式发行包。版本页按原发行清单校验时会提示源码已变化。

## 实际跑了哪些步骤

| 步骤 | 观察与复核 |
| --- | --- |
| 导入与提取 | 两段 2 秒视频，各 12 帧。用 S3FD 和 FAN 各得到 12 张 256 px 的 `whole_face`。空项目重新导入时，两段视频都能解码首帧，未请求缺失的人脸封面。 |
| 人物与遮罩 | 逐侧分组并确认去向，每侧保留 12 张，隔离 0 张。两侧均应用内置 XSeg，在数据页打开图层查看。 |
| 初训 | CPU、FP32、64 px、Batch size 2，模型结构见[训练设置](README.md#5-新建一个小模型)。0 → 128，39.778 秒，完成保存后正常退出。 |
| 续训 | 从 128 恢复，累计上限设为 512。167 步手动保存，365 步完成保存式停止，44.208 秒。任务记录为 `cancelled`，停止原因 `safe-stop`，退出码 0，收到 `close` 完成确认。 |
| 检查点 | 第 365 步的检查点可以重新载入。独立 CPU 推理产出换脸结果、两侧遮罩和对齐合成图。 |
| 合成 | 小样选第 2–4 帧，图像和遮罩与全片同编号 PNG 均逐文件一致。全片 12 张合成帧和 12 张非空遮罩。 |
| 导出 | 实际执行两次导出。第一次查到视频尾帧时长异常，修复后重导。教程只提供第二次输出的两份 MP4。 |

两段训练耗时包含启动和退出。共记录 365 个连续步骤，损失均为有限值。下表分别取 32 步的算术平均值。单人静态肖像的轻微推近只适合检查流程，不能据此判断泛化能力。

| 步数 | SRC 损失 | DST 损失 |
| --- | ---: | ---: |
| 1–32 | 2.9836 | 3.0260 |
| 97–128 | 1.4562 | 1.4492 |
| 129–160 | 1.2299 | 1.3116 |
| 334–365 | 0.8206 | 0.9451 |

## 为什么帧数对了，还要检查视频轨

第一次导出时，主片的音轨长达 2 秒，两份 MP4 也各有 12 帧，但视频轨均只有 **1.833334 秒**。最后一帧仅持续 1 微秒。直接看播放器总时长很容易漏掉这个问题。

重新导出后，两个视频轨均为 **2.000000 秒**，末帧时长 166667 微秒。Chrome 分别播放到结束，各显示 12 帧、0 丢帧。依照 DST 时间轴比较各帧展示时间，最大误差约 0.33 微秒。这里验证的是本例固定帧率素材。对于缺少末帧时长信息的源文件，仍需核对推算的结束时间。

本次两份 NUT 母版各解码 12 帧，按 RGB24 与对应 PNG 逐帧比对一致。主母版的单声道 PCM 与 DST 解码出的 96000 个采样值完全一致。遮罩无音轨。NUT 容器显示的时长可能停在最后一个时间戳，验收时同时看帧间隔和随附的媒体校验记录。

### 下载后自己复核

在仓库根目录打开 PowerShell。已安装项目 FFmpeg 后，执行下列只读命令，分别看视频轨的 `nb_read_frames`、`duration` 和 `time_base`。

```powershell
$media = 'docs/tutorials/me-e2e-20261212/media'
foreach ($name in 'dst-demo.mp4', 'result.mp4', 'result_mask.mp4') {
    Write-Output $name
    & .\_internal\ffmpeg\ffprobe.exe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames,duration,time_base -of default=nw=1 "$media/$name"
}
Get-ChildItem -LiteralPath $media -Filter *.mp4 | Get-FileHash -Algorithm SHA256
```

| 文件 | 本次公开文件的 SHA-256 |
| --- | --- |
| [src-demo.mp4](media/src-demo.mp4) | `632833ed690f5be9f98fea76f27a06ae21bea348960e5866d29d4752cb2f4c10` |
| [dst-demo.mp4](media/dst-demo.mp4) | `ec124eb73de8d6680292a6db0f0c78c8d43cd2d0a5be3909f5b0caa4d22573e1` |
| [result.mp4](media/result.mp4) | `b1299f6c8d6c38f93fba795be9a14c38103f16326c9021a0997cbec05dcc53f4` |
| [result_mask.mp4](media/result_mask.mp4) | `45ef5cb7cc38707dd478433c37a1dec174bd9c35c9cf2f0a2f50478e838e8d26` |

这些摘要用于核对下载文件。初始化、随机采样和停止步数会影响重新训练后的输出。

## 修复后的复测范围

- 在新的空项目复核导入，在真实 WebUI 复核提取向导、工作区、断线重连、姿态对比和未保存的 XSeg 标注。断线场景由浏览器测试模拟一次服务不可用响应。
- 实际短训在录制时完成。随后用隔离测试覆盖目标步保存判断、退出时读取最后一次心跳、旧轮询返回、进程身份不匹配和缺少停止确认。这组修复后没有追加训练。
- 用本次全片结果重新导出并完整解码，另用 FFmpeg 覆盖单帧 MOV、常规及无损 MP4。MP4/MOV 写入显式末帧时长，为保持编码包顺序关闭 B 帧，压缩效率可能变化。
- 本记录不覆盖长训画质、真实多人视频、双卡、Pascal 实机、TAEQI2.1 全流程或安装升级。
