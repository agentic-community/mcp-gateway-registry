import { toSkillMdDocument } from '../skillMdDocument';

describe('toSkillMdDocument', () => {
  it('uses the parsed frontmatter and body the registry returned', () => {
    const doc = toSkillMdDocument({
      content: '---\ndescription: >\n  text\n---\nBody',
      frontmatter: { description: 'text\n' },
      frontmatter_raw: 'description: >\n  text\n',
      body: 'Body',
    });

    expect(doc).toEqual({
      content: '---\ndescription: >\n  text\n---\nBody',
      frontmatter: { description: 'text\n' },
      frontmatterRaw: 'description: >\n  text\n',
      body: 'Body',
    });
  });

  it('renders the whole document when the response has no body', () => {
    const doc = toSkillMdDocument({ content: '---\nname: x\n---\nBody' });

    expect(doc).toEqual({
      content: '---\nname: x\n---\nBody',
      frontmatter: null,
      frontmatterRaw: null,
      body: '---\nname: x\n---\nBody',
    });
  });

  it.each([
    ['a list', ['a']],
    ['a string', 'name: x'],
    ['null', null],
  ])('ignores frontmatter that is %s', (_label, frontmatter) => {
    const doc = toSkillMdDocument({ content: 'c', body: 'b', frontmatter: frontmatter as never });

    expect(doc.frontmatter).toBeNull();
  });
});
