/**
 * The skill card's details modal shows whether the registry serves the skill
 * over MCP (GET /api/skills{path}/mcp-status), and shows nothing when that
 * status cannot be read.
 */
import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import axios from 'axios';

// react-markdown / remark-gfm are ESM-only; mock them (matches SkillCardSkillMd.test).
jest.mock('react-markdown', () => {
  const MockMarkdown = (props: { children: string }) => <div data-testid="markdown">{props.children}</div>;
  MockMarkdown.displayName = 'ReactMarkdown';
  return { __esModule: true, default: MockMarkdown };
});
jest.mock('remark-gfm', () => ({ __esModule: true, default: () => {} }));

jest.mock('axios');
jest.mock('../SecurityScanModal', () => () => null);
jest.mock('../ResourceBoundTokenButton', () => () => null);
jest.mock('../StarRatingWidget', () => () => null);
jest.mock('../SkillResources', () => () => null);

import SkillCard from '../SkillCard';
import type { Skill } from '../../types/skill';

const mockedAxios = axios as jest.Mocked<typeof axios>;

const CONTENT_URL = '/api/skills/pdf-tools/content';
const STATUS_URL = '/api/skills/pdf-tools/mcp-status';

const skill = {
  name: 'pdf-tools',
  path: '/skills/pdf-tools',
  description: 'Works with PDF files.',
  skill_md_url: 'https://github.com/example/skills/blob/main/SKILL.md',
  visibility: 'public',
  is_enabled: true,
  tags: [],
  num_stars: 0,
  rating_details: [],
} as unknown as Skill;


function mockStatusResponse(status: Promise<unknown>): void {
  mockedAxios.get.mockImplementation((url: string) => {
    if (url === CONTENT_URL) {
      return Promise.resolve({ data: { content: '# PDF Tools\n' } });
    }
    if (url === STATUS_URL) {
      return status;
    }
    return Promise.reject(new Error(`unexpected url ${url}`));
  });
}


async function openDetails(): Promise<void> {
  render(<SkillCard skill={skill} onToggle={() => {}} />);
  fireEvent.click(screen.getByTitle('View SKILL.md content'));
  await screen.findByTestId('markdown');
}


describe('SkillCard MCP status badge', () => {
  afterEach(() => {
    mockedAxios.get.mockReset();
  });

  it('shows "Served over MCP" when the skill is served', async () => {
    mockStatusResponse(
      Promise.resolve({ data: { path: '/skills/pdf-tools', served: true, reason: null } }),
    );

    await openDetails();

    expect(await screen.findByText('Served over MCP')).toBeInTheDocument();
  });

  it('shows "Not served over MCP" with the reason as tooltip and screen-reader text', async () => {
    const reason = 'Skill is disabled <b>now</b>';
    mockStatusResponse(
      Promise.resolve({ data: { path: '/skills/pdf-tools', served: false, reason } }),
    );

    await openDetails();

    const badge = await screen.findByText('Not served over MCP', { exact: false });
    expect(badge).toHaveAttribute('title', reason);
    // The reason is plain text, so markup in it stays literal.
    expect(badge.textContent).toBe(`Not served over MCP: ${reason}`);
    expect(badge.querySelector('b')).toBeNull();
  });

  it('shows no badge when the status request fails', async () => {
    const consoleError = jest.spyOn(console, 'error');
    mockStatusResponse(Promise.reject({ response: { status: 404 } }));

    await openDetails();
    // Let the rejected status request settle before asserting.
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(screen.queryByText(/served over MCP/i)).not.toBeInTheDocument();
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it('fetches the status once per open', async () => {
    mockStatusResponse(
      Promise.resolve({ data: { path: '/skills/pdf-tools', served: true, reason: null } }),
    );

    await openDetails();
    await screen.findByText('Served over MCP');

    const statusCalls = mockedAxios.get.mock.calls.filter(([url]) => url === STATUS_URL);
    expect(statusCalls).toHaveLength(1);
  });
});
