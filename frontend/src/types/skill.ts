/**
 * Shared Skill type definitions for the MCP Gateway Registry frontend.
 */

/**
 * Represents a tool allowed by a skill.
 */
export interface AllowedTool {
  tool_name: string;
  server_path?: string;
  capabilities?: string[];
}


/**
 * Represents a requirement for a skill.
 */
export interface SkillRequirement {
  type: string;
  target: string;
  min_version?: string;
  required?: boolean;
}


/**
 * A single classified file inside a skill's resource manifest.
 * Mirrors registry/schemas/skill_models.py::SkillResource.
 */
export interface SkillResource {
  path: string;
  type: 'script' | 'reference' | 'asset' | 'agent';
  size_bytes: number;
  description?: string | null;
  language?: string | null;
}


/**
 * Per-skill manifest of companion resources discovered alongside SKILL.md.
 * Mirrors registry/schemas/skill_models.py::SkillResourceManifest.
 */
export interface SkillResourceManifest {
  scripts: SkillResource[];
  references: SkillResource[];
  assets: SkillResource[];
  agents: SkillResource[];
}


/**
 * Skill interface representing an Agent Skill.
 */
/**
 * Skill metadata with author, version, and custom key-value pairs.
 */
export interface SkillMetadata {
  author?: string | null;
  version?: string | null;
  extra?: Record<string, any>;
}


export interface Skill {
  name: string;
  path: string;
  description?: string;
  skill_md_url: string;
  skill_md_raw_url?: string;
  version?: string;
  author?: string;
  visibility: 'public' | 'private' | 'group';
  is_enabled: boolean;
  tags?: string[];
  owner?: string;
  registry_name?: string;
  target_agents?: string[];
  allowed_tools?: AllowedTool[];
  requirements?: SkillRequirement[];
  metadata?: SkillMetadata | null;
  repository_url?: string;
  auth_scheme?: 'none' | 'global_credentials' | 'bearer' | 'api_key';
  auth_header_name?: string;
  // Gateway-proxy opt-in (registry extension).
  is_proxied?: boolean;
  proxy_target_url?: string;
  // Read-only, auto-derived client path ({prefix}/{type}/{name}).
  proxy_client_url?: string;
  // Upstream custom-header NAMES (values are encrypted and never returned).
  // custom_header_overridable_names is the subset the caller may override/supply.
  custom_header_names?: string[];
  custom_header_overridable_names?: string[];
  num_stars?: number;
  rating_details?: Array<{ user: string; owner_id?: string | null; rating: number }>;
  // Lightweight scan summary from the list payload, used to colour the shield
  // icon without a per-card /security-scan fetch. Undefined if not yet scanned.
  security_scan?: {
    scan_failed?: boolean;
    critical_issues?: number;
    high_severity?: number;
    medium_severity?: number;
    low_severity?: number;
  } | null;
  status?: 'active' | 'draft' | 'deprecated' | 'beta';
  health_status?: string;
  last_checked_time?: string;
  created_at?: string;
  updated_at?: string;
  resource_manifest?: SkillResourceManifest | null;
  // ARD discovery imports: read-only marker from the federation sync layer and
  // the URL to the source registry's descriptor for the "View at source" link.
  is_read_only?: boolean;
  ard_source_url?: string;
}


/**
 * A value in a SKILL.md frontmatter mapping as the registry parses it. The
 * registry's data-only YAML loader keeps every scalar a string, so these are
 * the only shapes it returns.
 */
export type SkillFrontmatterValue =
  | string
  | SkillFrontmatterValue[]
  | { [key: string]: SkillFrontmatterValue };


export type SkillFrontmatter = { [key: string]: SkillFrontmatterValue };


/**
 * Response of GET /api/skills/{path}/content?include_frontmatter=true for
 * SKILL.md itself. Mirrors registry/api/skill_routes.py::get_skill_content.
 */
export interface SkillMdContentResponse {
  /** The whole document, unchanged. Used for copy, download and zip. */
  content: string;
  /** Leading frontmatter parsed by the registry, or null if absent or invalid. */
  frontmatter?: SkillFrontmatter | null;
  /**
   * The leading block exactly as `content` starts with it, marker lines
   * included, or null when there is no block. The body is the rest of
   * `content`. Both fields are absent when not requested or for a very large
   * document.
   */
  frontmatter_block?: string | null;
  url?: string;
  source?: string;
  path?: string;
  resource_manifest?: SkillResourceManifest | null;
  drift_detected?: boolean;
}
