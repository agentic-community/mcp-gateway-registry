import type { SkillFrontmatter, SkillMdContentResponse } from '../types/skill';

/**
 * What the SKILL.md viewers render.
 *
 * The registry splits and parses the frontmatter
 * (registry/services/skill_frontmatter.py, the same parser registration uses),
 * so the browser never parses YAML and the viewer cannot disagree with the
 * stored name and description.
 */
export interface SkillMdDocument {
  /** The whole document, unchanged. Used for copy, download and zip. */
  content: string;
  /** Parsed frontmatter, or null when there is none or the registry rejected it. */
  frontmatter: SkillFrontmatter | null;
  /** The frontmatter block as written, set only when the registry could not parse it. */
  frontmatterRaw: string | null;
  /** Markdown to render below the frontmatter. */
  body: string;
}


const isMapping = (value: unknown): value is SkillFrontmatter =>
  value !== null && typeof value === 'object' && !Array.isArray(value);


/**
 * Build the viewer document from a GET /api/skills/{path}/content response.
 *
 * The body is `content` after `frontmatter_block`. The registry returns the
 * block rather than a second copy of the body, so the response grows by the
 * block alone. A response without a block that starts `content` (no
 * frontmatter, a note the UI wrote itself, or a document too large to parse)
 * renders `content` whole, so nothing is silently dropped.
 */
export function toSkillMdDocument(data: Partial<SkillMdContentResponse>): SkillMdDocument {
  const content = typeof data.content === 'string' ? data.content : '';
  const block = data.frontmatter_block;
  if (typeof block !== 'string' || block === '' || !content.startsWith(block)) {
    return { content, frontmatter: null, frontmatterRaw: null, body: content };
  }
  const frontmatter = isMapping(data.frontmatter) ? data.frontmatter : null;
  return {
    content,
    frontmatter,
    frontmatterRaw: frontmatter ? null : block,
    body: content.slice(block.length),
  };
}
