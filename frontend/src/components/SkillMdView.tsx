import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { safeMarkdownAnchor } from './SafeLink';
import type { SkillFrontmatter, SkillFrontmatterValue } from '../types/skill';
import type { SkillMdDocument } from '../utils/skillMdDocument';

const ROW = 'border-b border-gray-200 dark:border-gray-700 last:border-b-0';
const KEY_CELL = 'bg-gray-50 dark:bg-gray-900/50 font-medium text-gray-700 dark:text-gray-300 w-1/4 align-top';
const VALUE_CELL = 'text-gray-900 dark:text-white align-top';
const PROSE =
  'prose prose-sm dark:prose-invert max-w-none prose-headings:text-skill-800 dark:prose-headings:text-skill-200 prose-a:text-skill-600 dark:prose-a:text-skill-400 prose-code:bg-gray-100 dark:prose-code:bg-gray-900 prose-code:px-1 prose-code:py-0.5 prose-code:rounded prose-pre:bg-gray-100 dark:prose-pre:bg-gray-900';


interface FrontmatterTableProps {
  frontmatter: SkillFrontmatter;
  nested?: boolean;
}


const FrontmatterValue: React.FC<{ value: SkillFrontmatterValue }> = ({ value }) => {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return null;
    }
    return (
      <ul className="list-disc pl-5 space-y-1">
        {/* List items have no identity beyond their position and never reorder. */}
        {value.map((item, index) => (
          <li key={index}>
            <FrontmatterValue value={item} />
          </li>
        ))}
      </ul>
    );
  }
  if (value !== null && typeof value === 'object') {
    return <FrontmatterTable frontmatter={value} nested />;
  }
  // pre-wrap keeps the line breaks of a literal (|) block; trimEnd drops the
  // final newline YAML keeps on block scalars.
  return <span className="whitespace-pre-wrap break-words">{String(value ?? '').trimEnd()}</span>;
};


const FrontmatterTable: React.FC<FrontmatterTableProps> = ({ frontmatter, nested = false }) => {
  const entries = Object.entries(frontmatter);
  if (entries.length === 0) {
    return null;
  }
  const padding = nested ? 'px-2 py-1' : 'px-4 py-2';
  return (
    <div
      className={
        nested
          ? 'rounded border border-gray-200 dark:border-gray-700 overflow-hidden'
          : 'mb-6 rounded-lg border border-gray-200 dark:border-gray-700 overflow-hidden'
      }
    >
      <table className="w-full text-sm">
        <tbody>
          {entries.map(([key, value]) => (
            <tr key={key} className={ROW}>
              <td className={`${padding} ${KEY_CELL}`}>{key}</td>
              <td className={`${padding} ${VALUE_CELL}`}>
                <FrontmatterValue value={value} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};


interface SkillMdViewProps {
  skillMd: SkillMdDocument;
  /** Rendered between the frontmatter and the markdown body. */
  children?: React.ReactNode;
}


/**
 * Renders a SKILL.md document: the frontmatter as a table, then the markdown
 * body. Shared by the skill card and the semantic-search skill modals.
 *
 * Nothing here parses YAML. The registry returns the parsed frontmatter, so
 * folded and literal descriptions, lists and nested maps show as the registry
 * read them. Every value is rendered as React text, never as HTML.
 */
const SkillMdView: React.FC<SkillMdViewProps> = ({ skillMd, children }) => {
  const showRawFrontmatter =
    skillMd.frontmatter === null && !!skillMd.frontmatterRaw && skillMd.frontmatterRaw.trim() !== '';
  return (
    <>
      {skillMd.frontmatter && <FrontmatterTable frontmatter={skillMd.frontmatter} />}
      {showRawFrontmatter && (
        <div className="mb-6">
          <p className="mb-1 text-xs text-fg-muted">
            The registry could not parse this frontmatter. It is shown as written.
          </p>
          <pre className="whitespace-pre-wrap break-words rounded-lg bg-gray-100 dark:bg-gray-900 p-3 text-xs text-gray-900 dark:text-gray-100">
            {skillMd.frontmatterRaw}
          </pre>
        </div>
      )}
      {children}
      <div className={PROSE}>
        <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: safeMarkdownAnchor }}>
          {skillMd.body}
        </ReactMarkdown>
      </div>
    </>
  );
};

export default SkillMdView;
