/**
 * Tests for SkillMdView, the shared SKILL.md renderer.
 *
 * The registry parses the frontmatter; these tests feed the component the
 * parsed shapes it returns and check what reaches the DOM.
 */
import React from 'react';
import { render, screen } from '@testing-library/react';

// react-markdown / remark-gfm are ESM-only; a passthrough proves the body
// reaches the DOM (matches SkillResources.test).
jest.mock('react-markdown', () => {
  const MockMarkdown = (props: { children: string }) => <div data-testid="markdown">{props.children}</div>;
  MockMarkdown.displayName = 'ReactMarkdown';
  return { __esModule: true, default: MockMarkdown };
});
jest.mock('remark-gfm', () => ({ __esModule: true, default: () => {} }));

import SkillMdView from '../SkillMdView';
import type { SkillMdDocument } from '../../utils/skillMdDocument';

const FOLDED_DESCRIPTION = 'Summarizes a document. Use when: the user asks for "a summary".\n';


function makeDocument(overrides: Partial<SkillMdDocument> = {}): SkillMdDocument {
  return {
    content: '---\nname: x\n---\n# Body',
    frontmatter: { name: 'example-skill', description: FOLDED_DESCRIPTION },
    frontmatterRaw: 'name: x\n',
    body: '# Body heading',
    ...overrides,
  };
}


function valueCellFor(key: string): HTMLElement {
  const keyCell = screen.getByText(key, { selector: 'td' });
  return keyCell.nextElementSibling as HTMLElement;
}


describe('SkillMdView', () => {
  it('shows a folded description as text, not the block indicator', () => {
    render(<SkillMdView skillMd={makeDocument()} />);

    expect(valueCellFor('description').textContent).toBe(FOLDED_DESCRIPTION);
  });

  it('keeps the whitespace of a literal description exactly', () => {
    render(<SkillMdView skillMd={makeDocument({ frontmatter: { description: 'first\nsecond\n\n' } })} />);

    expect(valueCellFor('description').textContent).toBe('first\nsecond\n\n');
  });

  it('renders a list value as list items', () => {
    render(<SkillMdView skillMd={makeDocument({ frontmatter: { 'allowed-tools': ['Read', 'Grep'] } })} />);

    const items = valueCellFor('allowed-tools').querySelectorAll('li');
    expect(Array.from(items, (item) => item.textContent)).toEqual(['Read', 'Grep']);
  });

  it('nests a mapping value under its own key', () => {
    render(
      <SkillMdView skillMd={makeDocument({ frontmatter: { metadata: { author: 'example-team', version: '1.0' } } })} />,
    );

    const nestedKey = screen.getByText('author', { selector: 'td' });
    expect(valueCellFor('metadata').contains(nestedKey)).toBe(true);
  });

  it('renders the body after the frontmatter', () => {
    render(<SkillMdView skillMd={makeDocument()} />);

    expect(screen.getByTestId('markdown').textContent).toBe('# Body heading');
  });

  it('renders children between the frontmatter and the body', () => {
    const { container } = render(
      <SkillMdView skillMd={makeDocument()}>
        <div data-testid="slot" />
      </SkillMdView>,
    );

    const order = Array.from(container.querySelectorAll('table, [data-testid]'), (el) =>
      el.getAttribute('data-testid') ?? el.tagName.toLowerCase(),
    );
    expect(order).toEqual(['table', 'slot', 'markdown']);
  });

  it('shows a block the registry could not parse as written', () => {
    const block = '---\ndescription: Use when: asked\n---\n';
    const { container } = render(
      <SkillMdView skillMd={makeDocument({ frontmatter: null, frontmatterRaw: block })} />,
    );

    expect(container.querySelector('pre')?.textContent).toBe(block);
  });

  it('renders no table when the document has no frontmatter', () => {
    const { container } = render(
      <SkillMdView skillMd={makeDocument({ frontmatter: null, frontmatterRaw: null })} />,
    );

    expect(container.querySelector('table, pre')).toBeNull();
  });
});
