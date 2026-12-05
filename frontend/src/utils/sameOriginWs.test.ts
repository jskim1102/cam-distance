import { describe, expect, it } from "vitest";
import { sameOriginWsUrl } from "./sameOriginWs";

describe("sameOriginWsUrl", () => {
  it("https 화면이면 wss 로, 화면과 같은 host:port 를 쓴다", () => {
    expect(sameOriginWsUrl("/api/ipcams/ipcam-a/ws", { protocol: "https:", host: "cam.local:8443" }))
      .toBe("wss://cam.local:8443/api/ipcams/ipcam-a/ws");
  });

  it("http 개발 서버면 ws 로 붙는다", () => {
    expect(sameOriginWsUrl("/api/ipcams/ipcam-a/ws", { protocol: "http:", host: "localhost:5173" }))
      .toBe("ws://localhost:5173/api/ipcams/ipcam-a/ws");
  });
});
