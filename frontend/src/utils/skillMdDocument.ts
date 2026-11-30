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
  /** The frontmatter block as written, shown when it could not be parsed. */
  frontmatterRaw: string | null;
  /** Markdown to render below the frontmatter. */
  body: string;
}


const isMapping = (value: unknown): value is SkillFrontmatter =>
  value !== null && typeof value === 'object' && !Array.isArray(value);


/**
 * Build the viewer document from a GET /api/skills/{path}/content response.
 *
 * A response without `body` (a note the UI wrote itself, or a registry that
 * predates the parsed fields) renders `content` whole as markdown, so the
 * frontmatter is never silently dropped.
 */
export function toSkillMdDocument(data: Partial<SkillMdContentResponse>): SkillMdDocument {
  const content = typeof data.content === 'string' ? data.content : '';
  if (typeof data.body !== 'string') {
    return { content, frontmatter: null, frontmatterRaw: null, body: content };
  }
  return {
    content,
    frontmatter: isMapping(data.frontmatter) ? data.frontmatter : null,
    frontmatterRaw: typeof data.frontmatter_raw === 'string' ? data.frontmatter_raw : null,
    body: data.body,
  };
}
