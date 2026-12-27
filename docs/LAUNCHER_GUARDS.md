# 启动器的打开、停止与升级保护

## 操作结果

| 操作 | 可观察结果 |
| --- | --- |
| 离线时选「启动 WebUI」 | 校验运行环境后启动本地服务，打开浏览器 |
| 在线时选「打开 WebUI」 | 仅请求 `openWebUi`。宿主重新核对项目和在线服务后打开浏览器，已有进程继续运行。若服务已离线，返回检查提示 |
| 选「停止 WebUI」 | 仅对当前项目和界面显示的管理器 PID 请求安全停止。管理器归属无法核实时不可用 |
| 关闭启动器窗口 | 对话框默认选「否」，保留后台。选「是」时按确认时的项目和 PID 请求同一套安全停止，失败时窗口保持打开 |
| BAT 或管理器命令行选择停止、重启 | 同步检查身份、任务和写入。重启须等原服务退出且端口可用。结果不确定时先查状态 |

运行中、等待输入、正在停止或退出未确认的任务都会阻止管理器停止服务，独立进程训练同样受保护。请在 WebUI 内核对任务，保存并安全停止，等待后台操作和写入完成后再试。拒绝或超时不代表任务已保存，勿按 PID 强行终止进程。

### 如何防止检查后又开始写入

1. 管理器核对当前项目、有效状态记录、管理器 PID 和运行时健康响应。每次启动生成独立的本地控制通道，Windows 使用命名管道。停止请求带运行实例标识和到期时间。
2. 监督进程只通过子进程 IPC 请求运行时自行退出。运行时核对任务、未释放的路径与资源锁、工作区变更、质量处理、图像服务、恢复、流程、操作队列和未结束的写请求。最后一次检查与禁止新写入之间没有异步等待。
3. 运行时完成刷新和关闭后以专用退出码 76 确认。监督进程才结束自己的 Vite 预览子进程。普通项目切换的计划重启保留原有退出码 75。仅恢复页在线时，管理器还会核对恢复表单是否正在写入。
4. 新版宿主只调用 `stop-guarded`。旧管理器缺少该协议时不会回退为旧命令。新版管理器不写旧版停止文件，也不调用 `taskkill`。旧版 EXE 搭配旧项目仍保留旧行为，工作树改动不会替换根目录的发行 EXE。

## 升级方向

安装包带来的目标版本与当前安装回执分别显示。升级需用户确认，Git 工作副本、活动项目和未恢复事务沿用原有保护。

| 比较结果 | 处理 |
| --- | --- |
| 目标三段数字版本较高 | 允许继续常规备份和升级检查 |
| 目标三段数字版本较低、版本无法解析 | 拒绝覆盖 |
| 数字相同且提交相同 | 无需升级，不建立新事务 |
| 数字相同且提交不同 | 仅当当前回执绑定本地清单、清单文件内容均匹配，且目标固定来源的 `upgradeFrom` 数组明确列出当前提交时允许继续 |
| 同号反向、前序关系未知、回执缺失或清单变化 | 拒绝覆盖，不下载目标包 |

同号前序关系必须由目标包明确提供。提交字符串的字典序和构建时间均不用于判定。当前固定来源保持原值，未声明任何同号前序关系。脚本在取得安装锁后、创建新事务前核对方向，并在备份后写入事务日志前复核。失败回退仍使用当前事务的已验证本地备份。离线验收程序只在临时目录的合成候选描述中指定前序提交。

## 隔离验收

在仓库根目录运行。构建需项目本地 Node、启动器依赖、缓存的 WebView2 SDK 和验证器。浏览器使用 WebUI 已安装的 Playwright 和 Chromium。若只验证 Node 和 React，最后一条命令可省略 `--built-host`。

```powershell
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File tools/run-launcher-tests.ps1 -InstallationOnly
_internal/node/bin/node.exe --test launcher/tests/runtime-stop.test.mjs launcher/server/tests/local-manager-identity.test.mjs launcher/ui/tests/maintenance.test.mjs launcher/ui/tests/cuda-runtime.test.mjs launcher/tests/project-recovery.test.mjs tools/tests/dist-provenance.test.mjs
powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File launcher/build-host.ps1 -OutputDirectory launcher/bin/workstation-upgrade -NoDownload
.venv/Scripts/python.exe -I -B launcher/tests/inspect-built-launcher.py
_internal/node/bin/node.exe launcher/ui/tests/launcher-guards.browser.mjs --built-host
```

- 修复前，在线主按钮悬停显示「结束 WebUI」，点击记录为 `stopWebUi`。旧管理器在隔离服务报告合成运行任务时仍退出并返回「已停止」。
- 本轮 Windows 候选载荷 `074b8c95130ff4698d628b55` 通过宿主检查。项目 Pester 4.10.1 的安装与升级套件通过 71 项，CUDA 宿主和运行时身份套件通过 35 项。上述 Node 命令通过 27 项，包含迁移后 BAT 启动、状态和停止。启动器原有浏览器套件的 32 个场景和隔离构建也已通过。合成升级覆盖同号正向、反向、已是目标、未知来源、清单变化、摘要失败和回退。
- Chromium 实测使用临时项目、隔离设置和空闲端口。生产 React 经测试桥触发打开，检查真实服务状态并在测试浏览器新增标签页。停止通过候选 EXE 的 `RpcBridge` 和 `StopWebUiAsync`，到达真实 Node 监督进程、运行时和 Vite。模拟活动任务、未知状态、过期 PID 以及真实未传完的 HTTP 写请求均未中断服务。重开和拒绝停止期间三个 PID 依次维持 53084、43992、10912，空闲重启后变为 54968、43972、37020，随后独立停止成功。损坏项目清单的恢复页也可正常退出，原清单保持原样。
- 浏览器验收替换了端口、环境安装和前端构建校验，用合成任务代替真实训练。未操作原生 WPF 对话框、默认浏览器、已运行的工作站服务、用户项目、模型或发行渠道。原生关闭默认选项来自源码与编译核对。完整源码包的离线验收另见 [启动器测试说明](../launcher/tests/README.md)。
