# DFL-PT-WEBUI 传统工具菜单

根 `传统命令菜单.bat` 打开固定路由菜单，8 个分类保留视频/SRC/DST/XSeg/ME训练/合成导出/封装/辅助工具。注册表是 commands.json，添加任意 BAT 不会成为执行入口。

传统菜单的换脸训练入口限于 PyTorch ME，XSeg 保留为辅助遮罩工具。TAEQI2.1 使用独立检查点，请从 [WebUI 或 TAE 专用命令行](../docs/TAE.md)进入。ME 训练、merge、DFM 使用新后端 main.py 的兼容命令入口；Ctrl+C 保存并停止。所有工具使用本项目 setenv.bat 与 .venv，不调用旧项目、旧 TensorFlow 解释器或 RG 切换。旧模型训练、格式转换及 Explorer 隐藏菜单已移除。

直接使用某些配套工具时，可通过工具 BAT 提供相应输入参数。每次调用 setenv 都读取 WebUI 同一 activeId：default 位于 workspace，其余位于 workspaces/<id>；菜单与命令显示绝对工作区。失效选择会停止，不回退到另一个项目。WebUI 工具面板提供更完整的参数与可恢复操作。

传统菜单的 SRC/DST aligned 预览直接打开当前项目的原生人脸浏览器，无需安装 XnViewMP。相似图审查入口打开“工具 → 数据审计 → 相似组清洗”，无需另装 VisiPics；可选择每批最多 500 张，或比较两批各最多 250 张，需人工复核并保留代表图。界面持续显示所选范围，不表示整库已检查。

EbSynth 的关键帧结果传播尚未实现，列为后续 WebUI 功能候选；现有场景检测和分段提帧不包含这项能力。仅 EbSynth 保留已有外部程序的可选适配入口，缺失程序不会被报告为已安装，也不属于 WebUI 安装要求。需要使用已有 EbSynth 时，可通过 external-tools.ps1 的 Tool、ExecutablePath、ConfigureOnly 参数保存实际程序位置，配置保存在项目 .launcher-install/external-tools.json。
