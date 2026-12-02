class Socket {
  static instances: Socket[] = [];
  readyState = 0;
  onopen?: () => void;
  onclose?: () => void;
  onerror?: () => void;
  onmessage?: (event: { data: unknown }) => void;
  send = vi.fn();
  close = vi.fn();
  constructor(readonly url: string) {
    Socket.instances.push(this);
  }
}

describe('BashWebSocketClient authentication', () => {
  const originalWindow = (globalThis as { window?: unknown }).window;

  beforeEach(() => {
    Socket.instances = [];
    (globalThis as { window?: unknown }).window = { WebSocket: Socket };
    vi.resetModules();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    if (originalWindow === undefined) delete (globalThis as { window?: unknown }).window;
    else (globalThis as { window?: unknown }).window = originalWindow;
  });

  it('sends the session key in the first auth frame, not the URL', async () => {
    const { BashWebSocketClient } = await import('../events/bash-websocket-client');
    const client = new BashWebSocketClient({
      host: 'https://agent.test/proxy',
      apiKey: 'secret +/?',
      callback: vi.fn(),
    });

    client.start();
    const socket = Socket.instances[0];
    expect(socket.url).toBe('wss://agent.test/proxy/sockets/bash-events');

    socket.onopen?.();
    expect(socket.send).toHaveBeenCalledWith(
      JSON.stringify({ type: 'auth', session_api_key: 'secret +/?' })
    );
    client.stop();
  });

  it('decodes binary frames before parsing them', async () => {
    const { BashWebSocketClient } = await import('../events/bash-websocket-client');
    const callback = vi.fn();
    const client = new BashWebSocketClient({
      host: 'https://agent.test',
      callback,
    });

    client.start();
    const socket = Socket.instances[0];
    const payload = new TextEncoder().encode(JSON.stringify({ kind: 'BashOutput' }));
    socket.onmessage?.({ data: payload.buffer });

    expect(callback).toHaveBeenCalledWith({ kind: 'BashOutput' });
    client.stop();
  });

  it('closes a failed socket before scheduling a reconnect', async () => {
    vi.useFakeTimers();
    const { BashWebSocketClient } = await import('../events/bash-websocket-client');
    const client = new BashWebSocketClient({
      host: 'https://agent.test',
      callback: vi.fn(),
    });

    client.start();
    const socket = Socket.instances[0];
    socket.onerror?.();

    expect(socket.close).toHaveBeenCalled();
    expect(Socket.instances).toHaveLength(1);

    vi.advanceTimersByTime(1000);
    expect(Socket.instances).toHaveLength(2);
    client.stop();
  });
});
