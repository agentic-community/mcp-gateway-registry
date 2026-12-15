import { renderHook, waitFor } from '@testing-library/react';
import * as React from 'react';

const mockGet = jest.fn();

/**
 * The hook keeps a module-level cache, so each test loads a fresh copy of the
 * module. It shares this file's React instance, which the hook needs.
 */
const loadHook = (): (() => string) => {
  let hook: () => string = () => '';
  jest.isolateModules(() => {
    jest.doMock('react', () => React);
    jest.doMock('axios', () => ({ __esModule: true, default: { get: mockGet } }));
    hook = require('../useUiTitle').useUiTitle;
  });
  return hook;
};

const setMeta = (content: string | null) => {
  document.head.querySelectorAll('meta[name="ui-title"]').forEach((el) => el.remove());
  if (content === null) return;
  const meta = document.createElement('meta');
  meta.name = 'ui-title';
  meta.content = content;
  document.head.appendChild(meta);
};

describe('useUiTitle', () => {
  beforeEach(() => {
    mockGet.mockReset();
    setMeta(null);
  });

  it('shows the title the registry wrote into the page on the first render, with no request', () => {
    setMeta('Internal MCP Gateway');
    const { result } = renderHook(loadHook());
    expect(result.current).toBe('Internal MCP Gateway');
    expect(mockGet).not.toHaveBeenCalled();
  });

  it('falls back to /api/version when the page carries no title', async () => {
    mockGet.mockResolvedValue({ data: { version: '1', ui_title: 'From API' } });
    const { result } = renderHook(loadHook());
    expect(result.current).toBe('AI Gateway & Registry');
    await waitFor(() => expect(result.current).toBe('From API'));
  });

  it('ignores a blank title tag', async () => {
    setMeta('   ');
    mockGet.mockResolvedValue({ data: { version: '1' } });
    const { result } = renderHook(loadHook());
    expect(result.current).toBe('AI Gateway & Registry');
    await waitFor(() => expect(mockGet).toHaveBeenCalledWith('/api/version'));
  });
});
