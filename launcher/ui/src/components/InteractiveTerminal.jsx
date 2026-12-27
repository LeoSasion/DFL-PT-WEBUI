import { useEffect, useRef, useState } from "react";
import { Terminal } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";
import "@xterm/xterm/css/xterm.css";

export function InteractiveTerminal({ url }) {
  const host = useRef(null);
  const [connection, setConnection] = useState("connecting");

  useEffect(() => {
    if (!url || !host.current) return undefined;

    const terminal = new Terminal({
      convertEol: true,
      cursorBlink: true,
      cursorStyle: "bar",
      fontFamily: '"Cascadia Code", Consolas, monospace',
      fontSize: 12,
      lineHeight: 1.42,
      scrollback: 4000,
      theme: {
        background: "#020705",
        foreground: "#c9d7cf",
        cursor: "#54f4bb",
        selectionBackground: "#164c39",
        black: "#020705",
        green: "#54f4bb",
        brightGreen: "#79f7c8",
        yellow: "#f3b83f",
        red: "#ff5a46",
      },
    });
    const fit = new FitAddon();
    terminal.loadAddon(fit);
    terminal.open(host.current);
    fit.fit();

    setConnection("connecting");
    const socket = new WebSocket(url);
    // A previous connection can close after React has attached the next one.
    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    let sentSize;
    const sendSize = () => {
      if (socket.readyState !== WebSocket.OPEN) return;
      const size = JSON.stringify({ type: "resize", cols: Math.min(500, terminal.cols), rows: Math.min(300, terminal.rows) });
      if (size !== sentSize) {
        socket.send(size);
        sentSize = size;
      }
    };
    socket.addEventListener("open", () => {
      setConnection("connected");
      fit.fit();
      // A fit before the socket opened may have already consumed onResize.
      sendSize();
    }, options);
    socket.addEventListener("message", (event) => {
      try {
        const message = JSON.parse(event.data);
        if (message.type === "exit") setConnection("exited");
        if (message.type === "output") terminal.write(message.data || "");
        if (message.type === "error") terminal.writeln("\r\n\u001b[31m" + (message.message || "终端连接出错") + "\u001b[0m");
      } catch {
        terminal.write(String(event.data));
      }
    }, options);
    const disconnect = () => setConnection(previous => previous === "exited" ? previous : "disconnected");
    socket.addEventListener("close", disconnect, options);
    socket.addEventListener("error", disconnect, options);

    const input = terminal.onData((data) => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "input", data }));
    });
    const resize = terminal.onResize(sendSize);
    const observer = new ResizeObserver(() => fit.fit());
    observer.observe(host.current);

    return () => {
      listeners.abort();
      observer.disconnect();
      input.dispose();
      resize.dispose();
      if (socket.readyState < WebSocket.CLOSING) socket.close();
      terminal.dispose();
    };
  }, [url]);

  return (
    <>
      <div className="xterm-host" ref={host} />
      <span role="status" className={"terminal-connection" + (connection === "connected" ? " is-connected" : "")}>
        {connection === "connected" ? "终端已连接" : connection === "connecting" ? "正在连接终端"
          : connection === "exited" ? "终端会话已结束，请刷新终端状态" : "终端连接已断开，请刷新终端状态"}
      </span>
    </>
  );
}
