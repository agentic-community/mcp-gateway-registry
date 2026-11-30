/**
 * The skill card's "View SKILL.md content" modal renders the frontmatter the
 * registry parsed, and keeps the raw document for copy and zip.
 */
import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import axios from 'axios';

// react-markdown / remark-gfm are ESM-only; mock them (matches SkillResources.test).
jest.mock('react-markdown', () => {
  const MockMarkdown = (props: { children: string }) => <div data-testid="markdown">{props.children}</div>;
  MockMarkdown.displayName = 'ReactMarkdown';
  return { __esModule: true, default: MockMarkdown };
});
jest.mock('remark-gfm', () => ({ __esModule: true, default: () => {} }));

// Stub the heavy children the card renders (matches cardSnapshots.test). The
// SkillResources stub exposes the raw document it receives for the zip.
jest.mock('axios');
jest.mock('../SecurityScanModal', () => () => null);
jest.mock('../ResourceBoundTokenButton', () => () => null);
jest.mock('../StarRatingWidget', () => () => null);
jest.mock('../SkillResources', () => (props: { skillMdContent: string }) => (
  <div data-testid="resources">{props.skillMdContent}</div>
));

import SkillCard from '../SkillCard';
import type { Skill } from '../../types/skill';

const mockedAxios = axios as jest.Mocked<typeof axios>;

const FRONTMATTER_BLOCK =
  '---\nname: example-skill\ndescription: >\n  Summarizes a document.\n  Use when asked.\n---\n';
const SKILL_MD = `${FRONTMATTER_BLOCK}# Example Skill\n`;

const skill = {
  name: 'example-skill',
  path: '/skills/example-skill',
  description: 'Summarizes a document. Use when asked.',
  skill_md_url: 'https://github.com/example/skills/blob/main/SKILL.md',
  visibility: 'public',
  is_enabled: true,
  tags: [],
  num_stars: 0,
  rating_details: [],
} as unknown as Skill;


async function openSkillMdModal(): Promise<void> {
  render(<SkillCard skill={skill} onToggle={() => {}} />);
  fireEvent.click(screen.getByTitle('View SKILL.md content'));
  await screen.findByTestId('markdown');
}


describe('SkillCard SKILL.md modal', () => {
  beforeEach(() => {
    mockedAxios.get.mockResolvedValue({
      data: {
        content: SKILL_MD,
        url: 'https://raw.githubusercontent.com/example/skills/main/SKILL.md',
        frontmatter: {
          name: 'example-skill',
          description: 'Summarizes a document. Use when asked.\n',
        },
        frontmatter_block: FRONTMATTER_BLOCK,
      },
    });
  });

  afterEach(() => {
    mockedAxios.get.mockReset();
  });

  it('asks the registry for the parsed frontmatter', async () => {
    await openSkillMdModal();

    expect(mockedAxios.get).toHaveBeenCalledWith('/api/skills/example-skill/content', {
      params: { include_frontmatter: true },
    });
  });

  it('shows the parsed description instead of the block indicator', async () => {
    await openSkillMdModal();

    const keyCell = screen.getByText('description', { selector: 'td' });
    expect(keyCell.nextElementSibling?.textContent).toBe(
      'Summarizes a document. Use when asked.\n',
    );
  });

  it('renders only the body as markdown', async () => {
    await openSkillMdModal();

    expect(screen.getByTestId('markdown').textContent).toBe('# Example Skill\n');
  });

  it('hands the unchanged document to the resources zip', async () => {
    await openSkillMdModal();

    expect(screen.getByTestId('resources').textContent).toBe(SKILL_MD);
  });
});
