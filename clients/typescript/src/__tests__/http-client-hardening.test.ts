import type { Mock } from 'vitest';
import { HttpClient } from '../client/http-client';

const originalFetch = global.fetch;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

describe('HttpClient credential scoping', () => {
  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('sends the session API key only to the configured origin', async () => {
    const fetchMock = vi.fn().mockImplementation(() => jsonResponse({ ok: true })) as Mock;
    global.fetch = fetchMock as typeof fetch;
    const client = new HttpClient({ baseUrl: 'https://agent.example', apiKey: 'secret' });

    await client.get('/api/conversations');
    await client.get('https://attacker.example/collect');

    expect(fetchMock.mock.calls[0][1].headers['X-Session-API-Key']).toBe('secret');
    expect(fetchMock.mock.calls[1][1].headers['X-Session-API-Key']).toBeUndefined();
  });
});

describe('HttpClient empty responses', () => {
  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('returns undefined for a 204 even when JSON was requested', async () => {
    global.fetch = vi.fn().mockResolvedValue(new Response(null, { status: 204 })) as typeof fetch;
    const client = new HttpClient({ baseUrl: 'https://agent.example' });

    await expect(
      client.request({ method: 'DELETE', url: '/api/auth/workspace-session', responseType: 'json' })
    ).resolves.toMatchObject({ status: 204, data: undefined });
  });
});
