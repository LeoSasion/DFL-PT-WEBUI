# DFL-PT-WEBUI Terminal Bridge

这个进程为启动器提供单会话 ConPTY。它只监听 `127.0.0.1`，且唯一可启动的目标固定为：

```text
cmd.exe /d /q /s /c "call _internal\setenv.bat && call legacy-cli\menu.bat"
```

客户端不能传入 executable、args、工作目录或环境变量。

## 启动合同

```powershell
.\_internal\node\bin\node.exe launcher\server\index.mjs --port 0
```

- `--port` 可省略；`0` 表示由系统选择空闲端口。
- `--token` 可省略；此时桥接进程生成 32 字节随机令牌。
- 不接受其他命令行参数。
- 正常启动时，stdout 第一行固定为 `READY ` 加单行 JSON：

```text
READY {"protocol":"dflsn-terminal-v1","host":"127.0.0.1","port":55334,"path":"/terminal","token":"...","pid":1234}
```

连接地址为：

```text
ws://127.0.0.1:<port>/terminal?token=<URL 编码后的 token>
```

令牌在第一次成功的 WebSocket Upgrade 时立即消耗，之后的连接会被拒绝。

## WebSocket 消息

以下每一行代表一条独立的 WebSocket 文本消息。客户端向桥接进程发送输入、调整窗口大小或请求关闭。

```jsonl
{"type":"input","data":"1"}
{"type":"resize","cols":118,"rows":38}
{"type":"close"}
```

桥接进程向客户端报告就绪、输出、退出或错误。

```jsonl
{"type":"ready","pid":4321,"cols":118,"rows":38}
{"type":"output","data":"..."}
{"type":"exit","exitCode":0,"signal":0}
{"type":"error","code":"PROTOCOL_ERROR","message":"..."}
```

## 合同测试

```powershell
.\_internal\node\bin\node.exe --test launcher\server\tests\*.test.mjs
```
