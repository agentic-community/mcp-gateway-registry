import { agentGrantsCoverPath, canAccessSettings } from '../permissions';

describe('canAccessSettings', () => {
  it('allows only admins', () => {
    expect(canAccessSettings({ is_admin: true })).toBe(true);
    expect(canAccessSettings({ is_admin: false })).toBe(false);
    expect(canAccessSettings(null)).toBe(false);
  });
});

describe('agentGrantsCoverPath', () => {
  it('matches a grant with the leading slash', () => {
    expect(agentGrantsCoverPath(['/team/my-agent'], '/team/my-agent')).toBe(true);
  });

  it('matches a grant without the leading slash', () => {
    expect(agentGrantsCoverPath(['team/my-agent'], '/team/my-agent')).toBe(true);
  });

  it('matches the all wildcard', () => {
    expect(agentGrantsCoverPath(['all'], '/team/my-agent')).toBe(true);
  });

  it('does not match the agent display name', () => {
    expect(agentGrantsCoverPath(['My Agent'], '/team/my-agent')).toBe(false);
  });

  it('does not match a path prefix or suffix', () => {
    expect(agentGrantsCoverPath(['/team'], '/team/my-agent')).toBe(false);
    expect(agentGrantsCoverPath(['my-agent'], '/team/my-agent')).toBe(false);
  });

  it('denies a missing or non-array grant', () => {
    expect(agentGrantsCoverPath(undefined, '/team/my-agent')).toBe(false);
    expect(agentGrantsCoverPath('/team/my-agent', '/team/my-agent')).toBe(false);
  });

  it('denies an empty path', () => {
    expect(agentGrantsCoverPath(['', '/'], '')).toBe(false);
  });
});
