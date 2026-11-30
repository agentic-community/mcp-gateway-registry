import { toSkillMdDocument } from '../skillMdDocument';

const BLOCK = '---\ndescription: >\n  text\n---\n';
const CONTENT = `${BLOCK}# Body\n`;

describe('toSkillMdDocument', () => {
  it('uses the parsed frontmatter and takes the body from content', () => {
    const doc = toSkillMdDocument({
      content: CONTENT,
      frontmatter: { description: 'text\n' },
      frontmatter_block: BLOCK,
    });

    expect(doc).toEqual({
      content: CONTENT,
      frontmatter: { description: 'text\n' },
      frontmatterRaw: null,
      body: '# Body\n',
    });
  });

  it('keeps the block as written when the registry could not parse it', () => {
    const doc = toSkillMdDocument({ content: CONTENT, frontmatter: null, frontmatter_block: BLOCK });

    expect([doc.frontmatter, doc.frontmatterRaw, doc.body]).toEqual([null, BLOCK, '# Body\n']);
  });

  it('slices by UTF-16 length, so astral characters in the block do not shift the body', () => {
    const block = '---\nname: \u{1F600}\n---\n';

    const doc = toSkillMdDocument({ content: `${block}Body`, frontmatter: { name: '\u{1F600}' }, frontmatter_block: block });

    expect(doc.body).toBe('Body');
  });

  it.each([
    ['is absent', {}],
    ['is null', { frontmatter_block: null }],
    ['does not start content', { frontmatter_block: '---\nother: x\n---\n' }],
  ])('renders the whole document when the block %s', (_label, fields) => {
    const doc = toSkillMdDocument({ content: CONTENT, frontmatter: { description: 'text\n' }, ...fields });

    expect(doc).toEqual({ content: CONTENT, frontmatter: null, frontmatterRaw: null, body: CONTENT });
  });

  it('ignores frontmatter that is not a mapping', () => {
    const doc = toSkillMdDocument({ content: CONTENT, frontmatter: ['a'] as never, frontmatter_block: BLOCK });

    expect(doc.frontmatter).toBeNull();
  });
});
